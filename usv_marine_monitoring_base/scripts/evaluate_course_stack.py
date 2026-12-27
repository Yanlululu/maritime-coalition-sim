"""Run the same previously unused development geometries with different stacks."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.records import atomic_json, file_sha256
from env.scenarios import canonical_bytes
from env.thesis import generate_batch
from scheduling.dispatch_baseline import DispatchBaseline
from scripts.collect_calibration_cohort import collect
from scripts.diagnose_thesis import weights

BUDGETS = (65., 85., 120., 210.)


def design(start_index=8100, blocks=2):
    """Each block crosses all size, initial orientation and budget levels once."""
    if blocks < 1 or start_index % 4 or start_index < 8000 or start_index+32*blocks > 10000:
        raise ValueError("Expected complete groups of new dev scenes")
    for index in range(32*blocks):
        n,m = ((6,3), (9,4))[index//4 % 2]
        yield generate_batch(n, m, start_index+index, split="dev",
                             deadline=BUDGETS[(index//8+index)%4])


@lru_cache(maxsize=1)
def _model(path, digest, actor_hash, controller, actor_weight):
    from scheduling.conditional_estimator import load_estimator
    estimator = load_estimator(path, controller_hash=actor_hash,
                               controller=controller, actor_weight=actor_weight)
    if estimator.digest != digest:
        raise ValueError("Fit changed during evaluation")
    return estimator


def validate_projection(contract, guarded):
    from env.encounter_guard import VERSION
    expected = VERSION if guarded else "reactive"
    if contract.get("safety_projection", "reactive") != expected:
        raise ValueError("A different safety policy requires a separate cohort")


def run_one(job):
    scene, args, path = job
    if path is not None and file_sha256(path) != args.actor_hash:
        raise ValueError("Actor changed during evaluation")
    if args.actor:
        from control.trained_course import TrainedCourseController
        controller = TrainedCourseController(args.actor)
    else:
        from control.course_controller import CourseController
        controller = CourseController() if args.rule_only else CourseController(weights(args.assets, 41), weight=.1)
    estimator = None
    if args.fit:
        estimator = _model(args.fit, args.fit_hash, args.actor_hash, controller.version, controller.weight)
        if scene["design"]["source_group"] in estimator.source_groups:
            raise ValueError("Overlapping fit and evaluation source")
    if args.portfolio:
        from scheduling.dispatch_portfolio import DispatchPortfolio
        scheduler = DispatchPortfolio(estimator=estimator, seed=41, iterations=args.iterations)
    elif args.iterations:
        from scheduling.dispatch_alns import DispatchALNS
        scheduler = DispatchALNS(estimator=estimator, seed=41, iterations=args.iterations)
    else:
        scheduler = DispatchBaseline(estimator=estimator, seed=41)
    if args.encounter_guard:
        from env.encounter_guard import EncounterWorld
        record = collect(scene, controller, scheduler, dt=args.dt, world_class=EncounterWorld)
    else:
        record = collect(scene, controller, scheduler, dt=args.dt)
    dst = args.out/"sources"/f"{scene['seed']}.json"
    atomic_json(dst, record)
    return dst


def stats(records):
    return dict(n=len(records), outcomes=Counter(r["reason"] for r in records),
                targets=sum(len(r["hold_resets"]) for r in records),
                releases=sum(len(r["releases"]) for r in records),
                holds_reset=sum(sum(r["hold_resets"]) for r in records),
                no_dispatch=sum(len(r["unstarted"]) for r in records),
                reinforcements=sum(d["kind"]=="reinforcement" for r in records for d in r["dispatches"]),
                schedules=sum(r["schedule_calls"] for r in records),
                local_fallback=sum(e["decision"]["metadata"].get("local_fallback", False)
                                   for r in records for e in r["events"] if e["kind"]=="schedule"),
                collisions=Counter(r["contact"] for r in records if r["contact"]),
                min_separation_m=min(r["minimum_separation_m"] for r in records))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    policy = p.add_mutually_exclusive_group(required=True)
    policy.add_argument("--rule-only", action="store_true", help="Run observable feedback without a checkpoint")
    policy.add_argument("--actor", type=Path)
    policy.add_argument("--assets", type=Path)
    p.add_argument("--fit", type=Path)
    p.add_argument("--iterations", type=int, default=0, help="0 uses DispatchBaseline")
    p.add_argument("--portfolio", action="store_true", help="Score the full proposal pool including ALNS")
    p.add_argument("--encounter-guard", action="store_true", help="Isolate safety changes, without an old fit")
    p.add_argument("--blocks", type=int, default=2)
    p.add_argument("--start-index", type=int, default=8100)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--dt", type=float, default=.05)
    a = p.parse_args()
    if a.iterations < 0 or a.dt not in (.05, .025):
        p.error("Require nonnegative iteration count and .05 or .025 s integration")
    if a.portfolio and not a.iterations:
        p.error("Portfolio requires positive ALNS iterations")
    if a.rule_only and a.fit:
        p.error("The rule-only arm has no fitted controller checkpoint")
    cases = list(design(a.start_index, a.blocks))
    actor = None if a.rule_only else (a.actor or weights(a.assets, 41))
    files = ["env/world.py", "scheduling/dispatch_baseline.py", "scheduling/model_core.py",
             "scheduling/nominal_release.py", "scripts/collect_calibration_cohort.py",
             "scripts/evaluate_course_stack.py", "control/course_feedback.py",
             "control/trained_course.py" if a.actor else "control/course_controller.py"]
    if a.fit:
        files += ["scheduling/course_estimator.py","scheduling/conditional_estimator.py"]
    if a.iterations:
        files += ["scheduling/dispatch_alns.py"]
    if a.portfolio:
        files += ["scheduling/dispatch_portfolio.py"]
    if a.encounter_guard:
        files += ["env/encounter_guard.py", "env/course_guard.py"]
    a.actor_hash = file_sha256(actor) if actor else None
    a.fit_hash = file_sha256(a.fit) if a.fit else None
    if a.fit:
        validate_projection(json.loads(a.fit.read_bytes())["contract"], a.encounter_guard)
    plan = dict(portfolio=a.portfolio, encounter_guard=a.encounter_guard, split="dev", formal_evaluation=False, seed=41, integrator="midpoint", dt=a.dt,
                policy="course-rule" if a.rule_only else ("trained" if a.actor else "transfer-0.10"), checkpoint_sha256=a.actor_hash,
                fit_sha256=a.fit_hash, iterations=a.iterations,
                files={f:file_sha256(ROOT/f) for f in files},
                scenes={s["id"]:sha256(canonical_bytes(s)).hexdigest() for s in cases})
    a.out.mkdir(parents=True, exist_ok=False)
    atomic_json(a.out/"plan.json", plan)
    from evaluate_foundation import _worker_init
    with ProcessPoolExecutor(a.workers, initializer=_worker_init) as pool:
        paths = list(pool.map(run_one, [(s, a, actor) for s in cases]))
    if any(file_sha256(ROOT/f) != digest for f,digest in plan["files"].items()):
        raise ValueError("Code changed during evaluation")
    records = [json.loads(f.read_bytes()) for f in paths]
    if {r["scene_id"]:r["scene_sha256"] for r in records} != plan["scenes"]:
        raise ValueError("Scene mismatch")
    result = dict(overall=stats(records),
                  budgets={str(d):stats([r for r in records if r["deadline_s"]==d]) for d in BUDGETS},
                  plan_sha256=file_sha256(a.out/"plan.json"), source_files={f.name:file_sha256(f) for f in paths})
    atomic_json(a.out/"summary.json", result)
    print(json.dumps(result["overall"]))


if __name__ == "__main__":
    main()
