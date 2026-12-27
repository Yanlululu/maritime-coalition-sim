"""Post-hoc rule-only control for the frozen rolling-configuration study.

Use every original scene, in a separate directory. The sole intervention
relative to feedback is a zero actor fraction, including reinforced crews.
World's original member-to-role mapping is retained. Shared-success timing
differences are descriptive. This is not an independent confirmation set,
and residual differences include interactions with feedback and scheduling.
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control.trained_course import TrainedCourseController
from data.collecting import worker_init
from data.records import atomic_json, atomic_npz, file_sha256, snapshot_hash
from env.scenarios import canonical_bytes
from env.world import World
from scheduling.dispatch_baseline import DispatchBaseline
from scheduling.engine import mission_boundaries
from scheduling.execution import ensure_fleet_execution_controller
from scripts.check_rolling_config import ARMS, SETTINGS, SCHEDULER, load, require, sources

THREE = ("feedback", "zero", "rolling")


def protocol(actor, paired, scenes):
    plan = load(paired/"plan.json")
    require(plan["split"] == "dev" and not plan["formal"] and plan["actor_sha256"] == file_sha256(actor)
            and plan["arms"] == list(ARMS) and plan["scheduler"] == SCHEDULER and plan["settings"] == SETTINGS,
            "Different paired study")
    require(load(paired/"summary.json")["plan_sha256"] == file_sha256(paired/"plan.json")
            and all(file_sha256(ROOT/name) == digest for name, digest in plan["files"].items()),
            "Original protocol or source changed")
    require([sha256(canonical_bytes(s)).hexdigest() for s in scenes]
            == [s["sha256"] for s in plan["scenes"]], "Changed or missing scenes")
    return dict(post_hoc=True, formal=False, split="dev", script_sha256=file_sha256(__file__),
                paired_plan_sha256=file_sha256(paired/"plan.json"),
                paired_summary_sha256=file_sha256(paired/"summary.json"),
                actor_sha256=plan["actor_sha256"], scenes=plan["scenes"],
                scheduler=SCHEDULER, settings=SETTINGS, actor_fraction=0.,
                role_assignment="World initial mapping for each crew, including reinforcements",
                outcomes="all terminals, elapsed differences restricted to the same joint successes",
                records={str(i): {arm: file_sha256(paired/str(i)/(arm+".json")) for arm in ARMS}
                         for i in range(len(scenes))})


def run_zero(scene, actor, out):
    world = World(scene, config=SETTINGS)
    start = snapshot_hash(world.save_state())
    fleet = ensure_fleet_execution_controller(TrainedCourseController(actor, weight=0.))
    driver = mission_boundaries(world, DispatchBaseline(**SCHEDULER))
    boundary = next(driver)
    frames = {k: [] for k in ("time", "end_time", "state", "target_pos", "assignments", "hold",
                               "hold_resets", "role", "theta", "raw", "applied")}
    original = {}
    while not boundary.done:
        details = fleet.action_details(world)
        active = world.assignments >= 0
        require(not np.any(details["theta"]) and
                np.array_equal(details["action"][active], details["boids"][active]),
                "Actor contribution in rule-only arm")
        roles = np.full(world.n_usv, -1, dtype=int)
        for j, crew in enumerate(world._crews):
            if len(crew):
                roles[crew] = details["role_maps"][j]["pi"]
                key = (j, tuple(crew))
                require(original.setdefault(key, tuple(roles[crew])) == tuple(roles[crew]),
                        "Role mapping changed within a crew")
        for field in ("time", "state", "target_pos", "assignments", "hold", "hold_resets"):
            frames[field].append(np.copy(getattr(world, field)))
        frames["role"].append(roles)
        frames["theta"].append(details["theta"][:, 0].copy())
        frames["raw"].append(details["action"].copy())
        boundary = driver.send(details["action"])
        frames["end_time"].append(world.time)
        frames["applied"].append(world.last_action.copy())
    result = boundary.result
    require(boundary.world_done and not result.constraint_violations and
            world.safety_filter.calls == result.steps, "Incomplete physical mission")
    atomic_npz(out/"zero.npz", **frames)
    atomic_json(out/"zero.json", dict(arm="zero", start=start, terminal=snapshot_hash(world.save_state()),
                reason=result.reason, elapsed=result.makespan, confirmed=result.confirmed,
                completion=result.completion_times, collision=world.last_collision, resets=world.hold_resets,
                dispatches=world.dispatch_log, trace_sha256=file_sha256(out/"zero.npz"),
                min_separation=world.minimum_separation, steps=result.steps,
                guard_interventions=world.safety_filter.interventions))


def extract(folder, arm):
    rec = load(folder/(arm+".json"))
    trace = folder/(arm+".npz")
    require(rec["trace_sha256"] == file_sha256(trace), "Trace digest mismatch")
    with np.load(trace, allow_pickle=False) as z:
        active = (z["assignments"] >= 0) * (z["end_time"]-z["time"])[:, None]
        require(len(active) == rec["steps"] and z["end_time"][-1] == rec["elapsed"], "Missing step")
        exposure = float(active.sum())
        zero = float(active[z["theta"] == 0.].sum())
        initial = z["assignments"][0].tolist()
    return dict(start=rec["start"], assignments=initial, reason=rec["reason"], elapsed=rec["elapsed"],
                confirmed=len(rec["confirmed"]), active_vessel_s=exposure, zero_vessel_s=zero,
                resets=sum(rec["resets"]), trace_sha256=rec["trace_sha256"])


def case(job, actor, paired, out):
    i, scene = job
    run_zero(scene, actor, out/str(i))
    data = {arm: extract((out if arm == "zero" else paired)/str(i), arm) for arm in THREE}
    require(all((x["start"], x["assignments"]) ==
                (data["zero"]["start"], data["zero"]["assignments"]) for x in data.values()),
            "Unpaired initial state or crew")
    print(i, *(x["reason"] for x in data.values()), flush=True)
    return dict(index=i, scene=scene["id"], n=scene["n_usv"], m=scene["n_targets"], runs=data)


def summarize(rows):
    runs = [row["runs"] for row in rows]
    joint = [r for r in runs if all(r[a]["reason"] == "safe_success" for a in THREE)]
    totals = {}
    for a in THREE:
        active = sum(r[a]["active_vessel_s"] for r in runs)
        totals[a] = dict(outcomes=Counter(r[a]["reason"] for r in runs),
                         confirmed=sum(r[a]["confirmed"] for r in runs),
                         hold_resets=sum(r[a]["resets"] for r in runs),
                         zero_fraction=sum(r[a]["zero_vessel_s"] for r in runs)/active)
    contrasts = {}
    for a, b in (("zero", "feedback"), ("rolling", "zero"), ("rolling", "feedback")):
        delta = [r[a]["elapsed"]-r[b]["elapsed"] for r in joint]
        contrasts[a+"_minus_"+b] = dict(
            mean_s=float(np.mean(delta)) if delta else None,
            median_s=float(np.median(delta)) if delta else None,
            faster=sum(t < -1e-9 for t in delta), slower=sum(t > 1e-9 for t in delta),
            gained=sum(r[a]["reason"] == "safe_success" != r[b]["reason"] for r in runs),
            lost=sum(r[b]["reason"] == "safe_success" != r[a]["reason"] for r in runs))
    return dict(scenes=len(runs), totals=totals, all_three_success=len(joint),
                paired_outcomes_and_joint_success_times=contrasts)


def switches(rows, paired):
    counts, weights = Counter(), Counter()
    rejected = 0
    for row in rows:
        record = load(paired/str(row["index"])/"rolling.json")
        for event in record["choices"]:
            rejected += sum(not t["feasible"] or t["penalty"] != 0. for t in event["trials"])
            if not event["changed"]:
                continue
            best = event["trials"][event["selected"]]
            old = event["trials"][0]
            pi_changed = best["pi"] != old["pi"]
            weights_changed = best["lambdas"] != old["lambdas"]
            require(pi_changed or weights_changed, "No effect from claimed switch")
            counts["joint" if pi_changed and weights_changed else
                   "role_only" if pi_changed else "weight_only"] += 1
            weights["adaptive" if best["lambdas"] is None else str(best["lambdas"])] += 1
    return dict(override_changes=counts, selected_weights=weights, rejected_forecasts=rejected)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("actor", "paired", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    a = parser.parse_args()
    scenes = sources()
    plan = protocol(a.actor, a.paired, scenes)
    a.out.mkdir(parents=True, exist_ok=False)
    atomic_json(a.out/"plan.json", plan)
    jobs = sorted(enumerate(scenes), key=lambda job: job[1]["n_targets"] == 1)
    with ProcessPoolExecutor(2, initializer=worker_init) as pool:
        rows = list(pool.map(partial(case, actor=a.actor, paired=a.paired, out=a.out), jobs))
    require(load(a.out/"plan.json") == protocol(a.actor, a.paired, scenes), "Post-hoc protocol changed")
    single = [r for r in rows if r["m"] == 1]
    multi = [r for r in rows if r["m"] > 1]
    atomic_json(a.out/"summary.json", dict(
        post_hoc=True, formal=False, plan_sha256=file_sha256(a.out/"plan.json"), rows=rows,
        single=dict(summarize(single), switches=switches(single, a.paired)),
        multi=dict(summarize(multi), switches=switches(multi, a.paired))))


if __name__ == "__main__":
    main()
