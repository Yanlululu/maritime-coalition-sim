"""Paired dev runs and independent full decoding of every logged candidate.

Collect with --assets ROOT or --trained-course ACTOR --efficacy MODEL.
Replay with --verify-only DIR and the corresponding --efficacy if fitted.
Replay uses the recorded pre-safety actions, re-running scheduling, dynamics,
safety projection, risk triggers and releases without loading a neural policy.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from math import isclose
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control.course_controller import CourseController
from data.records import atomic_json, atomic_npz, canonical_json, file_sha256, implementation_fingerprint
from env.thesis import generate_batch
from env.world import COURSE_FRAME, World
from scheduling.base import ScheduleDecision
from scheduling.dispatch_alns import DispatchALNS
from scheduling.dispatch_baseline import DispatchBaseline, MotionProxy
from scheduling.engine import mission_boundaries, run_mission
from scheduling.model_core import decode_plan
from scripts.diagnose_thesis import WEIGHTS, weights

# Two ordinary batches and one paired time-budget stress case. No eval split.
CASES = ((6, 3, 0, 210.), (9, 4, 100, 210.), (6, 3, 0, 75.))
METHODS = (DispatchALNS, DispatchBaseline)
FIELDS = ("time", "state", "hold", "hold_resets", "release_time", "assignments", "status",
          "confirmed", "target_pos", "target_vel", "last_action", "last_raw_action")
SETTINGS = dict(role_frame=COURSE_FRAME, integrator="midpoint", dt_sim=.05,
                dt_control=.2, safety_enabled=True)
SEED, ITERATIONS, WEIGHT = 41, 4, .1


def require(condition, message):
    if not condition:
        raise ValueError(message)


def protocol():
    return dict(cases=CASES, controller=CourseController.version, checkpoint=WEIGHTS[SEED],
                weight=WEIGHT, settings=SETTINGS, alns_iterations=ITERATIONS, seed=SEED,
                methods=[cls.__name__ for cls in METHODS], formal=False)


def jobs():
    for n, m, index, deadline in CASES:
        for method in METHODS:
            scene = generate_batch(n, m, index, split="dev", deadline=deadline)
            name = f"{scene['seed']}-{int(deadline)}-{method.__name__}"
            yield scene, method, name


def new_scheduler(method, estimator=None):
    return method(seed=SEED, estimator=estimator, **dict(iterations=ITERATIONS) if method is DispatchALNS else {})


def metrics(scene, method, world, result):
    require(world.done and not result.constraint_violations, "Incomplete run or constraint violation")
    records = [e["decision"]["metadata"] for e in result.events if e["kind"] == "schedule"]
    return dict(scene=scene["id"], method=method.__name__, terminal=world.reason,
                collision=world.last_collision, completion_s=result.completion_times,
                simulated_s=world.time, min_distance=world.minimum_separation,
                calls=result.schedule_calls, local_fallbacks=sum(m["local_fallback"] for m in records),
                proposals=sum(m["proposals"] for m in records), supported=sum(m["valid"] for m in records),
                iterations=sum(m.get("iterations", 0) for m in records),
                dispatches=[(m["kind"], m["target_id"], m["members"], m["time"])
                            for m in world.dispatch_log])


def calibrated_protocol(checkpoint_sha256, model):
    from scheduling.course_estimator import CourseEstimator
    from control.trained_course import TrainedCourseController
    est = CourseEstimator.load(model,controller_hash=checkpoint_sha256,
                               controller=TrainedCourseController.version,actor_weight=None)
    for scene, _, _ in jobs():
        require(scene["design"]["source_group"] not in est.source_groups, "Training group reused")
    return dict(protocol(), controller=TrainedCourseController.version, checkpoint=checkpoint_sha256,
                weight=None, efficacy_sha256=est.digest), est


def collect(root, assets, trained=None, model=None):
    if trained is None:
        require(model is None and assets is not None, "Expected transfer assets")
        checkpoint = weights(assets, SEED)
        plan, estimator = protocol(), None
    else:
        from control.trained_course import TrainedCourseController
        require(assets is None and model is not None, "Expected dedicated model and actor")
        plan, estimator = calibrated_protocol(file_sha256(trained),model)

    root.mkdir(parents=True, exist_ok=False)
    atomic_json(root/"plan.json", dict(**plan, sources=implementation_fingerprint(ROOT)))
    summary = []
    for scene, method, name in jobs():
        world = World(scene, config=SETTINGS)
        controller = (TrainedCourseController(trained) if trained else
                      CourseController(checkpoint, weight=WEIGHT))
        require(file_sha256(controller.checkpoint)==plan["checkpoint"], "Actor changed")
        scheduler = new_scheduler(method, estimator)
        trace = {k: [] for k in FIELDS}

        def record(*args):
            # Initial frame, then immediately after each physical step and
            # before the next decision. Record both sides of the safety layer.
            for k in FIELDS:
                trace[k].append(np.copy(getattr(world, k)))

        record()
        start = perf_counter()
        result = run_mission(world, controller, scheduler, step_callback=record)
        row = metrics(scene, method, world, result)
        row.update(schedules_total_s=sum(result.schedule_latencies),
                   schedules_max_s=max(result.schedule_latencies), wall_s=perf_counter()-start)
        path = root/(name+".json")
        atomic_npz(path.with_suffix(".npz"), **{k: np.asarray(v) for k, v in trace.items()})
        atomic_json(path, dict(scene=scene, run=row, events=result.events, dispatches=world.dispatch_log,
                               trace_sha256=file_sha256(path.with_suffix(".npz"))))
        summary.append(dict(**row, record=path.name, sha256=file_sha256(path)))
        print("Collected", name, world.reason, world.time, flush=True)
    atomic_json(root/"summary.json", summary)


def audit_history(meta, supported):
    """Reconstruct the strict incumbent and record before final tolerance."""
    history = meta["alns_operator_history"]
    require(len(history) == meta["iterations"], "Incomplete ALNS history")
    best = current = min((v for v, _, origin in supported if origin == "seed"), default=None)
    for index, step in enumerate(history):
        require((index, current, best) == (step["iteration"], step["current_before"], step["best_before"]),
                "Incorrect ALNS starting point")
        candidate = step["candidate"]
        accepted = candidate is not None and (current is None or candidate < current)
        if accepted:
            current = candidate
        best = min((v for v, _, origin in supported if origin == "seed" or origin <= index), default=None)
        require((accepted, current, best) == (step["accepted"], step["current_after"], step["best_after"]),
                "ALNS acceptance or history drift")
    require(best == meta.get("strict_best"), "Strict archive drift")


def audit_decision(state, decision, counts, estimator=None):
    """Check against every proposal without prefix reuse or Pareto pruning."""
    meta = decision.metadata
    supported = []
    estimator = estimator or MotionProxy()
    for row in meta["candidate_log"]:
        additions, pending = row["key"]
        plan = ScheduleDecision(reinforcements=[dict(target_id=j, members=list(m)) for j, m in additions],
                                pending_order=[j for j, _ in pending],
                                pending_coalitions={j: list(m) for j, m in pending})
        full = decode_plan(state, plan, estimator)
        value = full.objective.as_tuple() if full.valid_for_selection else None
        require((full.valid_for_selection, value, full.invalid_reasons)
                == (row["valid"], row["objective"], row["invalid_reasons"]),
                "Incremental and full decoding disagree")
        if value is not None:
            supported.append((value, row["key"], row.get("origin")))
        counts["full_recomputations"] += 1
        counts["prefix_hits"] += int(row.get("reused_prefix", 0) > 0)
    counts["supported"] += len(supported)
    require(len(supported) == meta["valid"] and len(meta["candidate_log"]) == meta["proposals"],
            "Incomplete candidate log")
    if "alns_operator_history" in meta:
        audit_history(meta, supported)
    require(meta["local_fallback"] == (not supported), "Incorrect fallback")
    if not supported:
        require("selected" not in meta and "strict_best" not in meta, "Fabricated fallback score")
        counts["unsupported_events"] += 1
        return
    best, best_key, _ = min(supported, key=lambda item: item[0])
    require((best, best_key) == (meta["strict_best"], meta["strict_best_key"]), "Wrong strict record")
    epsilon = state["config"].get("epsilon_p", .01)
    limit = best[0] + epsilon if best[0] > 0 else 0.
    eligible = [(v[1], v[0], k) for v, k, _ in supported if v[0] <= limit or
                (best[0] > 0 and epsilon > 0 and isclose(v[0], limit, rel_tol=0., abs_tol=1e-12))]
    duration, deficit, key = min(eligible)
    require((key, (deficit, duration)) == (meta["selected_key"], meta["selected"]), "Wrong final choice")
    dispatched = decode_plan(state, decision, estimator)
    require(dispatched.valid_for_selection and dispatched.objective.as_tuple() == meta["selected"],
            "Dispatched decision changed the planned objective")
    counts["selected_events"] += 1


def replay(scene, method, path, contents, model=None):
    world = World(scene, config=SETTINGS)
    scheduler = new_scheduler(method,model)
    counts = Counter()

    class CheckedScheduler:
        estimator = scheduler.estimator

        def schedule(self, state):
            result = scheduler.schedule(state)
            audit_decision(state, result, counts, scheduler.estimator)
            return result

    with np.load(path, allow_pickle=False) as saved:
        trace = {k: saved[k] for k in FIELDS}
    frames = len(trace["time"])
    require(all(len(array) == frames for array in trace.values()), "Inconsistent trace lengths")

    def check_frame(*args):
        index = counts["frames"]
        require(index < frames, "Trace ended early")
        for k, values in trace.items():
            require(np.array_equal(getattr(world, k), values[index], equal_nan=values.dtype.kind == "f"),
                    f"{path.name} frame {index} diverged for {k}")
        counts["frames"] += 1

    check_frame()
    driver = mission_boundaries(world, CheckedScheduler(), step_callback=check_frame)
    try:
        boundary = next(driver)
        for action in trace["last_raw_action"][1:]:
            require(not boundary.done, "Actions after terminal")
            boundary = driver.send(action)
        require(boundary.done and counts["frames"] == frames, "Incomplete trace")
        result = boundary.result
    finally:
        driver.close()
    require(canonical_json(result.events) == canonical_json(contents["events"]), "Event or decision drift")
    require(canonical_json(world.dispatch_log) == canonical_json(contents["dispatches"]), "Dispatch drift")
    observed = metrics(scene, method, world, result)
    recorded = {k: contents["run"][k] for k in observed}
    require(canonical_json(observed) == canonical_json(recorded), "Summary disagrees with replay")
    return dict(scene=scene["id"], method=method.__name__, terminal=world.reason, steps=result.steps, **counts)


def verify(root, model=None):
    saved = json.loads((root/"plan.json").read_text(encoding="utf-8"))
    require(("efficacy_sha256" in saved) == (model is not None), "Need the matching efficacy model")
    plan, estimator = calibrated_protocol(saved["checkpoint"],model) if model else (protocol(),None)
    require(canonical_json({k: saved[k] for k in plan}) == canonical_json(plan), "Wrong protocol")
    summary = json.loads((root/"summary.json").read_text(encoding="utf-8"))
    checks = []
    for (scene, method, name), row in zip(jobs(), summary, strict=True):
        path = root/(name+".json")
        require(row["record"] == path.name and row["sha256"] == file_sha256(path), "Wrong record or hash")
        contents = json.loads(path.read_text(encoding="utf-8"))
        require(row == dict(**contents["run"], record=path.name, sha256=row["sha256"]), "Summary mismatch")
        require(canonical_json(contents["scene"]) == canonical_json(scene), "Unexpected source scene")
        trace = path.with_suffix(".npz")
        require(file_sha256(trace) == contents["trace_sha256"], "Trace hash mismatch")
        check = replay(scene, method, trace, contents, estimator)
        checks.append(dict(sha256=row["sha256"], **check))
        print("Verified", name, check, flush=True)
    return dict(checks=checks, source_sha256=saved["sources"]["sha256"],
                verification_source_sha256=implementation_fingerprint(ROOT)["sha256"],
                script_sha256=file_sha256(__file__))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--assets", type=Path)
    source.add_argument("--trained-course", type=Path)
    parser.add_argument("--efficacy", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="Collect and verify in a new directory")
    mode.add_argument("--verify-only", type=Path, help="Read and check a completed directory without writing")
    args = parser.parse_args()
    if args.out is not None:
        if args.assets is None and (not args.trained_course or not args.efficacy):
            parser.error("--out requires --assets or --trained-course with --efficacy")
        collect(args.out, args.assets, args.trained_course, args.efficacy)
        atomic_json(args.out/"full_replay_audit.json", verify(args.out,args.efficacy))
    else:
        verify(args.verify_only,args.efficacy)


if __name__ == "__main__":
    main()
