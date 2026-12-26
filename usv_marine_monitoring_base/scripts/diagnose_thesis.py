"""Paired, development-only physical replay. No eval, no checkpoint selection."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.records import atomic_json, canonical_json, file_sha256, implementation_fingerprint
from data.thesis_protocol import BATCH, LEGACY, collision_context, task_followup, with_batch_deadline
from env.scenarios import benchmark_scenes, canonical_bytes
from scripts.collect_ch5_efficacy_data import observation_features
from scheduling import Fixed3Parallel, NearestDistance, run_mission

DEV = ROOT / "data/benchmarks_v12/dev"
# The three raw policies from run 51966596785, NOT the archived actor_mean5.
WEIGHTS = {
    41: "d658153815dcce2c5aedca1c86f8597cfcd8514a22ea8c69bc7c88e790b8ce09",
    73: "97a553cc0cb98a9921e89c8989a775be1d82cf78d651ef0183bced79d33517ee",
    109: "d2d7a8676cfa42b0c5ca389d95777f55863199d84f10ff4a2d9deb68831ab4f7",
}
METHODS = {s.__name__: s for s in (Fixed3Parallel, NearestDistance)}


def weights(root, seed):
    file = (Path(root) / "usv_foundation_v12/results/v12/main_training_attempt003"
            / f"fusion_seed_{seed}/checkpoints/validation_000700000.pt")
    if file_sha256(file) != WEIGHTS[seed]:
        raise ValueError("Expected the fixed attempt003 raw 700k diagnostic checkpoint")
    return file


def protocol_audit():
    """Compare initial feature support, before any physical simulation."""
    from statistics import median
    import numpy as np
    from env.world import World
    result = {}
    for scale in ("6_1", "6_3", "9_4"):
        distances, deadlines, spans, starts = [], [], [], []
        for _, scene in benchmark_scenes(DEV, [scale]):
            world = World(scene)
            limits = [target["deadline"] for target in scene["targets"]]
            spans.append(max(limits) - min(limits))
            if scale == "6_1":
                crews = [{"target_id": 0, "members": range(6)}]
            else:
                state = world.global_state()
                crews = Fixed3Parallel().schedule(state).new_coalitions
                starts.append(len(NearestDistance().schedule(state).new_coalitions))
            for c in crews:
                j = c["target_id"]
                distances.append(sorted(float(np.linalg.norm(world.state[i, :2] - world.target_pos[j]))
                                        for i in c["members"])[2])
                deadlines.append(limits[j])
        result[scale] = dict(scenes=len(spans), initial_tasks=len(distances),
                             unequal_deadline_scenes=sum(d > 0 for d in spans),
                             median_deadline_spread_s=median(spans),
                             third_distance_m=[min(distances), median(distances), max(distances)],
                             initial_task_budget_s=[min(deadlines), median(deadlines), max(deadlines)],
                             nearest_start_counts=dict(Counter(starts)))
    return result


def run_case(job):
    from control.controller import FusionController
    from env.world import World
    seed, method, source, protocol, root, out = job
    scene = source if protocol == LEGACY else with_batch_deadline(source)
    world = World(scene)
    actor = FusionController(weights(root, seed), baseline="ARBoids", seed=seed)
    key = f'{source["id"]}-{seed}-{method}-{protocol}'
    samples = []

    def observe(event):
        # engine emits schedule after apply_decision, before world.step.
        if event["kind"] != "schedule":
            return
        decision = event["decision"]
        new = {c["target_id"] for c in decision["new_coalitions"]}
        added = {c["target_id"] for c in decision["reinforcements"]}
        for j, crew in enumerate(world._crews):
            if not len(crew):
                continue
            members, task = observation_features(world, j)
            if protocol == BATCH and task["remaining_deadline_s"] != task["remaining_episode_s"]:
                raise AssertionError("Collector and physical budget disagree")
            samples.append(dict(target_id=j, time_s=world.time, deadline_s=scene["targets"][j]["deadline"],
                                action="start" if j in new else "reinforce" if j in added else "maintain",
                                triggers=event["triggers"], member_features=members, task_features=task))

    result = run_mission(world, actor, METHODS[method](), event_callback=observe)
    if result.constraint_violations or (world.reason == "safe_success") != bool(world.confirmed.all()):
        raise AssertionError("Invalid terminal or resource conflict")
    if protocol == BATCH and world.reason == "timeout" and not math.isclose(world.time, world.horizon, abs_tol=1e-8):
        raise AssertionError("Early batch timeout")
    times = [float(t) if math.isfinite(t) else None for t in world.completion_times]
    for sample in samples:
        sample.update(task_followup(sample, world.dispatch_log, times[sample["target_id"]],
                                    world.last_collision, world.assignments, world.time))
    record = dict(key=key, scene=source["id"], scale=f'{world.n_usv}_{world.n_targets}',
                  source_sha256=sha256(canonical_bytes(source)).hexdigest(),
                  scene_sha256=sha256(canonical_bytes(scene)).hexdigest(),
                  protocol=protocol, seed=seed, checkpoint_sha256=WEIGHTS[seed], method=method,
                  reason=world.reason, elapsed_s=world.time, horizon_s=world.horizon,
                  task_completion_s=times, confirmed=sum(t is not None for t in times),
                  collision=world.last_collision, collision_context=collision_context(world.last_collision, world.assignments),
                  hold_resets=world.hold_resets.tolist(), schedule_calls=result.schedule_calls,
                  reinforcements=sum(s["action"] == "reinforce" for s in samples),
                  constraint_violations=len(result.constraint_violations),
                  followup=dict(Counter(s["observation"] for s in samples)))
    details = Path(out) / "episodes" / (key + ".json")
    atomic_json(details, dict(episode=record, samples=samples, dispatches=world.dispatch_log,
                              releases=[e for e in result.events if e["kind"] == "usvs_released"],
                              calibration_eligible=False, formal_evaluation=False))
    return record


def summarize(records):
    pairs = {}
    for r in records:
        k = (r["source_sha256"], r["checkpoint_sha256"], r["method"])
        if r["protocol"] in pairs.setdefault(k, {}):
            raise ValueError("Duplicate replay arm")
        pairs[k][r["protocol"]] = r
    if not pairs or any(set(pair) != {LEGACY, BATCH} for pair in pairs.values()):
        raise ValueError("Incomplete replay pair")
    report = dict(pairs=len(pairs), unique_dev_scenes=len({k[0] for k in pairs}),
                  transitions=dict(Counter(p[LEGACY]["reason"] + " -> " + p[BATCH]["reason"]
                                           for p in pairs.values())))
    for protocol in (LEGACY, BATCH):
        rows = [p[protocol] for p in pairs.values()]
        observed = Counter()
        for r in rows:
            observed.update(r["followup"])
        report[protocol] = dict(
            terminals=dict(Counter(r["reason"] for r in rows)),
            collision_context=dict(Counter(r["collision_context"] for r in rows if r["collision_context"])),
            tasks_confirmed=sum(r["confirmed"] for r in rows),
            tasks_total=sum(len(r["task_completion_s"]) for r in rows),
            constraint_violations=sum(r["constraint_violations"] for r in rows),
            reinforcements=sum(r["reinforcements"] for r in rows),
            event_observations=dict(observed))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, help="Unpacked common-step-diagnostic-checkpoints")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--audit-only", action="store_true", help="Compare dev covariates without Torch weights")
    args = parser.parse_args()
    if not args.audit_only and not args.assets:
        parser.error("--assets required for replay")
    if args.workers < 1:
        parser.error("workers must be positive")
    args.out.mkdir(parents=True, exist_ok=False)
    atomic_json(args.out / "support.json", protocol_audit())
    if args.audit_only:
        return
    # Same eight independent cases as the archived dev panel. Pair only
    # within this experiment, never against the historical averaged policy.
    sources = [scene for group in ("6_3", "9_4")
               for _, scene in list(benchmark_scenes(DEV, [group]))[:4]]
    if len({s["id"] for s in sources}) != 8 or any(s["split"] != "dev" for s in sources):
        raise ValueError("Missing or non-development scenes")
    for seed in WEIGHTS:
        weights(args.assets, seed)
    jobs = [(*items, args.assets, args.out) for items in product(WEIGHTS, METHODS, sources, (LEGACY, BATCH))]
    plan = dict(schema="thesis-paired-dev-v1", formal_evaluation=False, calibration_eligible=False,
                weights=WEIGHTS, policy="attempt003-raw_actor-700k", methods=list(METHODS),
                sources=[s["id"] for s in sources], protocols=[LEGACY, BATCH], episodes=len(jobs),
                script=file_sha256(__file__), implementation=implementation_fingerprint(ROOT))
    atomic_json(args.out / "plan.json", plan)
    from evaluate_foundation import _worker_init
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as pool:
        records = list(pool.map(run_case, jobs))
    summary = summarize(records)
    atomic_json(args.out / "records.json", records)
    atomic_json(args.out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
