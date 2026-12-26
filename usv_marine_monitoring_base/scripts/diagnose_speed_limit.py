"""Isolate the active feedback speed setting on two paired development cohorts.

Run from the project directory:
    python scripts/diagnose_speed_limit.py --out speed-summary.json --workers 4

The 3.1 m/s arm is a diagnostic intervention. Neither the default controller nor
the physical actuator limits, standby policy or safety projection are changed.
Only compare caps *within* a cohort. A second integration grid checks numerical
sensitivity on the very same scenes, not additional independent trials.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines.continuous_feedback import ContinuousFeedback
from data.records import canonical_json, file_sha256
from data.thesis_protocol import with_batch_deadline
from env.scenarios import benchmark_scenes, canonical_bytes
from env.thesis import generate_batch
from env.world import World
from scheduling import EXECUTION_POLICY_VERSION, Fixed3Parallel, run_mission
from scheduling.thesis_scheduler import ThesisScheduler
from scripts.check_batch_execution import BUDGET, DESIGN
from scripts.diagnose_execution import execution_files

CAPS = (2.2, 3.1)
STEPS = (.05, .025)
SOURCES = {"fixed": "scripts/check_feedback.py", "batch": "scripts/check_batch_execution.py"}


class ActiveSpeedProbe(ContinuousFeedback):
    """Use a detached config for this call; the outer IDLE adapter sees the original."""
    def act(self, world):
        view = copy(world)
        view.config = dict(world.config, boids_max_speed=CAPS[1])
        return super().act(view)


def design():
    root = ROOT / "data/benchmarks_v12/dev"
    for scale in ("6_3", "9_4"):
        for _, source in list(benchmark_scenes(root, [scale]))[:4]:
            yield "fixed", with_batch_deadline(source)
    for case in DESIGN:
        yield "batch", generate_batch(*case, split="dev", deadline=BUDGET)


def plan():
    scenes = list(design())
    if (Counter(group for group, _ in scenes) != {"fixed": 8, "batch": 8}
            or len({s["id"] for _, s in scenes}) != 16 or any(s["split"] != "dev" for _, s in scenes)):
        raise ValueError("Expected two disjoint eight-case dev cohorts")
    files = execution_files()
    for path in (*SOURCES.values(), "scripts/diagnose_speed_limit.py", "baselines/continuous_feedback.py",
                 "scheduling/thesis_scheduler.py", "scheduling/thesis_selection.py"):
        files[path] = file_sha256(ROOT / path)
    return dict(schema="active-speed-diagnostic-v1", formal_evaluation=False, calibration_eligible=False,
                caps_mps=CAPS, integration_steps_s=STEPS, control_step_s=.2,
                controller=ContinuousFeedback.version, standby=EXECUTION_POLICY_VERSION,
                baseline_sources=SOURCES, schedulers={"fixed": "Fixed3Parallel",
                    "batch": "ThesisScheduler(seed=41, epsilon=.01, draws=3)"},
                scenes={s["id"]: dict(cohort=g, sha256=sha256(canonical_bytes(s)).hexdigest(),
                                     targets=s["n_targets"], deadline_s=s["config"]["horizon"])
                        for g, s in scenes}, files=files)


def observation(scene, dt, cap, reason, elapsed, completions, dispatches):
    return dict(scene=scene["id"], dt_s=dt, cap_mps=cap, terminal=reason, elapsed_s=round(elapsed, 6),
                confirmed_s=[round(completions[j], 6) if j in completions else None
                             for j in range(scene["n_targets"])],
                dispatches=[dict(time_s=round(d["time"], 6), kind=d["kind"], target_id=d["target_id"],
                                 members=d["members"]) for d in dispatches])


def run(job):
    cohort, scene, dt, cap = job
    if cohort not in SOURCES or scene["split"] != "dev" or dt not in STEPS or cap not in CAPS:
        raise ValueError("Outside the development design")
    scheduler = (Fixed3Parallel() if cohort == "fixed" else ThesisScheduler(seed=41, epsilon=.01, draws=3))
    world = World(scene, config={"dt_sim": dt})
    if (world.config.get("boids_max_speed", 2.2) != CAPS[0] or world.dt_control != .2
            or "role_frame" in world.config or not world.config["safety_enabled"]):
        raise ValueError("Changed controller, clock or safety settings")
    controller = ContinuousFeedback() if cap == CAPS[0] else ActiveSpeedProbe()
    result = run_mission(world, controller, scheduler)
    if result.constraint_violations or not world.done:
        raise AssertionError("Invalid mission or truncated trial")
    return observation(scene, dt, cap, world.reason, world.time, result.completion_times, world.dispatch_log)


def report(protocol, rows):
    keys = list(product(protocol["scenes"], STEPS, CAPS))
    table = {(r["scene"], r["dt_s"], r["cap_mps"]): r for r in rows}
    if len(rows) != len(keys) or set(table) != set(keys):
        raise ValueError("Missing, duplicate or unpaired run")
    for r in rows:
        source = protocol["scenes"][r["scene"]]
        times = r["confirmed_s"]
        if (len(times) != source["targets"] or (None not in times) != (r["terminal"] == "safe_success")
                or any(t is not None and not 0 < t <= r["elapsed_s"] for t in times)
                or not 0 < r["elapsed_s"] <= source["deadline_s"] + 1e-6
                or (r["terminal"] == "timeout" and
                    not math.isclose(r["elapsed_s"], source["deadline_s"], abs_tol=1e-6))):
            raise ValueError("Inconsistent physical outcome")
    totals = {}
    for group in SOURCES:
        names = [k for k, v in protocol["scenes"].items() if v["cohort"] == group]
        stats = {}
        for dt in STEPS:
            for cap in CAPS:
                arm = [table[name, dt, cap] for name in names]
                stats[f"{dt}s-{cap}mps"] = dict(
                    scenes=len(arm), terminals=dict(Counter(r["terminal"] for r in arm)),
                    confirmations=sum(t is not None for r in arm for t in r["confirmed_s"]),
                    targets=sum(len(r["confirmed_s"]) for r in arm))
        changes = {str(cap): [name for name in names
                              if table[name, STEPS[0], cap]["terminal"] != table[name, STEPS[1], cap]["terminal"]]
                   for cap in CAPS}
        totals[group] = dict(arms=stats, terminal_changes_by_step=changes)
    return dict(plan=protocol, totals=totals, cases=[table[k] for k in keys])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1 or args.out.exists():
        parser.error("Use a positive worker count and a new output file")
    protocol = plan()
    jobs = [(group, scene, dt, cap) for group, scene in design() for dt, cap in product(STEPS, CAPS)]
    with ProcessPoolExecutor(args.workers) as pool:
        summary = report(protocol, list(pool.map(run, jobs)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as stream:
        stream.write(canonical_json(summary))
    print(json.dumps(summary["totals"], indent=2))


if __name__ == "__main__":
    main()
