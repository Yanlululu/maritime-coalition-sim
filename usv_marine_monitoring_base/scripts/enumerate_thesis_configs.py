"""Finite three-member Chapter 4 development grid with exact repeated rollouts.

The grid oracle compares observed eight-second feedback costs. It is neither
the continuous optimum nor a deployable online policy. No eval data are read.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from itertools import permutations, product
import json
from math import isclose
from pathlib import Path
from statistics import median
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.acquisition import active_external_snapshot
from data.collecting import save_snapshot, worker_init
from data.records import atomic_json, canonical_json, file_sha256, implementation_fingerprint, snapshot_hash
from data.thesis_protocol import with_batch_deadline
from env.scenarios import benchmark_scenes
from env.world import COURSE_FRAME, World
from scheduling import Fixed3Parallel, ensure_fleet_execution_controller
from scripts.diagnose_thesis import DEV, WEIGHTS, weights


HORIZON = 8.
COURSE_WEIGHT = .1
MATCHINGS = tuple(permutations(range(3)))
REFERENCE = (.5, .5, .5)
VECTORS = ((0.,)*3, REFERENCE, (1.,)*3, *permutations((.2, .5, .8)))
GRID = tuple(product(MATCHINGS, VECTORS))
TERMS = ("approach", "coverage", "hold", "safety", "penalty")
ARMS = ("reference", "pi_only", "lambda_only", "joint")


def contrasts(rows, reference_pi):
    """Compare nested choice sets. A restricted optimum can retain the reference."""
    by_config = {(tuple(r["pi"]), tuple(r["lambdas"])): r for r in rows}
    if len(rows) != len(GRID) or set(by_config) != set(GRID):
        raise ValueError("Require the full grid with exactly one row per configuration")
    costs = {k: r["J"] for k, r in by_config.items()}
    p, w = tuple(reference_pi), REFERENCE
    base = by_config[p, w]
    choices = {
        "reference": [(p, w)],
        "pi_only": [(i, w) for i in MATCHINGS],
        "lambda_only": [(p, j) for j in VECTORS],
        "joint": GRID,
    }
    minimum = min(costs.values())
    report = {}
    for name, options in choices.items():
        key = min(options, key=lambda k: (costs[k], k != (p, w), k))
        selected = by_config[key]
        gains = {k: base["weighted"][k] - selected["weighted"][k] for k in TERMS}
        if not isclose(sum(gains.values()), base["J"] - selected["J"], abs_tol=1e-9):
            raise ValueError("Components do not explain measured cost difference")
        report[name] = dict(
            pi=key[0], lambdas=key[1], J=selected["J"], gain=base["J"] - selected["J"],
            rank=1 + sum(cost < selected["J"] for cost in costs.values()),
            gap_to_grid_min=selected["J"] - minimum, weighted_gain=gains,
            changed_pi=key[0] != p, changed_lambda=key[1] != w,
            crossings=selected["hypothetical_chord_crossings"], guard_interventions=selected["guard_interventions"],
            hold_resets=selected["hold_resets"], recovered=selected["recovered"],
            confirmed=selected["target_confirmed"], reason=selected["reason"])
    # Paired change-in-change, restricted to rectangles with no terminal
    # penalty. A nonzero contrast need not imply a better joint minimizer.
    contrasts = [abs(costs[i, j] - costs[p, j] - costs[i, w] + costs[p, w])
                 for i, j in GRID if i != p and j != w
                 and all(by_config[k]["penalty"] == 0 for k in ((i, j), (p, j), (i, w), (p, w)))]
    return dict(arms=report, strict_joint_gain=min(report[k]["J"] for k in ("pi_only", "lambda_only")) - minimum,
                unpenalized_rectangles=len(contrasts), max_abs_interaction=max(contrasts, default=None))


def _warmup(world, controller, phase, tid):
    if phase == "approach":
        return True
    while not world.done and not world.confirmed[tid]:
        if phase == "mid_hold" and world.hold[tid] >= world.T_hold / 2:
            return True
        if phase == "nearby" and world.time >= 5. - 1e-9:
            return active_external_snapshot(world, tid)["nearby_active_external_coalition"]
        world.step(controller.act(world))
    return False


def _check_course(world, tid, expected):
    """The assigned slots must translate with the contact through every action."""
    if world.confirmed[tid]:
        return  # No crew remains after confirmation.
    if world.role_mapping(tid) != expected or expected["role_frame"] != COURSE_FRAME:
        raise AssertionError("Course configuration changed during a fixed rollout")
    pi = np.asarray(expected["pi"])
    angles = expected["reference_heading"] - 2. * np.pi * pi / len(pi)
    refs = world.target_pos[tid] + world.radius * np.column_stack((np.cos(angles), np.sin(angles)))
    if not np.allclose(world.references(tid), refs, rtol=0., atol=1e-10):
        raise AssertionError("Course references disagree with the assigned roles")


def run(job, *, course=False, integrator="legacy", trained_course=None):
    from control.controller import FusionController
    from control.matching import coalition_role_map, crossing_count, hungarian_assignment, reference_slots
    from control.rollout import RolloutCost

    source, phase, assets, out = job
    if trained_course is not None:
        if course or assets is not None or integrator != "midpoint":
            raise ValueError("The trained course grid requires its own checkpoint and midpoint integration")
        course = True
    if source["split"] != "dev":
        raise ValueError("Only the declared development cases may enter")
    scene = with_batch_deadline(source) if phase == "nearby" else source
    # The saved scene must recreate all opt-in settings before World.restore_state.
    # Keep the original source and legacy configuration byte-for-byte unchanged.
    overrides = {"role_frame": COURSE_FRAME} if course else {}
    if integrator != "legacy":
        overrides["integrator"] = integrator
    if overrides:
        scene = {**scene, "config": {**scene["config"], **overrides}}
    key = f'{source["id"]}-{phase}'
    tid = 0
    trace = None
    expected = None

    class TraceWorld(World):
        """Observe the common step return without altering the physical snapshot."""
        def step(self, action, max_dt=None):
            if expected is not None:
                _check_course(self, tid, expected)
            reward = super().step(action, max_dt=max_dt)
            if trace is not None:
                trace["hash"].update(canonical_json([self.time, self.state, self.target_pos,
                                                      self.hold, self.last_raw_action, self.last_action]))
                trace["hold_resets"] = int(self.hold_resets[tid]) - initial_resets
                if trace["hold_resets"] and self.hold[tid] > 0:
                    trace["recovered"] = True
                trace["guard_interventions"] = self.safety_filter.interventions - initial_interventions
            return reward

    world = TraceWorld(scene)
    if phase == "nearby":
        decision = Fixed3Parallel().schedule(world.global_state())
        world.apply_decision(decision)
        tid = int(decision.new_coalitions[0]["target_id"])
    if trained_course is not None:
        from control.trained_course import TrainedCourseController
        policy = TrainedCourseController(trained_course)
    elif course:
        from control.course_controller import CourseController
        policy = CourseController(weights(assets, 41), weight=COURSE_WEIGHT)
    else:
        policy = FusionController(weights(assets, 41), seed=41)
    controller = ensure_fleet_execution_controller(policy)
    available = _warmup(world, controller, phase, tid)
    state = world.save_state()
    snapshot = out / "snapshots" / f"{key}.json"
    save_snapshot(snapshot, scene, state, world.global_state())
    identity = snapshot_hash(state)
    result = dict(key=key, phase=phase, scene=source["id"], target_id=tid,
                  time_s=world.time, hold_s=world.hold[tid], available=available,
                  snapshot_sha256=file_sha256(snapshot), state_hash=identity, reason=world.reason,
                  external=active_external_snapshot(world, tid))
    if not available:
        result["unavailable_reason"] = ("no_nearby_crew_at_5s" if not world.done and not world.confirmed[tid]
                                        else "landmark_not_reached_before_termination")
        return result
    crew = world._crews[tid]
    if len(crew) != 3 or (phase == "approach" and world.hold[tid] != 0):
        raise AssertionError("Expected a three-member focal team at the registered phase")
    scorer = RolloutCost(world, controller)
    ref_pi = tuple(hungarian_assignment(world, tid))
    slots = reference_slots(world, tid)
    controller_state = controller.save_state()
    initial_resets = int(world.hold_resets[tid])
    initial_interventions = int(world.safety_filter.interventions)

    def measure(pi, lambdas):
        nonlocal trace, expected
        trace = dict(hash=sha256(), recovered=False)
        if course:
            expected = dict(coalition_role_map(world, tid, pi=pi, lambdas=lambdas),
                            reference_heading=world.reference_heading(tid))
        measured = scorer.rollout_cost(state, list(pi), list(lambdas), HORIZON, tid)
        if course:
            measured["role_mapping"]["reference_heading"] = world.reference_heading(tid)
            if measured["role_mapping"] != expected:
                raise AssertionError("Recorded mapping differs from the replayed course configuration")
        if snapshot_hash(world.save_state()) != identity or controller.save_state() != controller_state:
            raise AssertionError("Rollout leaked physical or controller state")
        if measured["pi"] != list(pi) or measured["lambdas"] != list(lambdas):
            raise AssertionError("Configuration mismatch")
        weighted = {k: v * scorer.weights[k] for k, v in measured["components"].items()}
        weighted["penalty"] = measured["penalty"]
        if not isclose(sum(weighted.values()), measured["J"], abs_tol=1e-10):
            raise AssertionError("Cost reconstruction failed")
        return dict(**measured, weighted=weighted, **trace_row(trace),
                    hypothetical_chord_crossings=crossing_count(world.state[crew, :2], slots[list(pi)]))

    rows = [measure(*candidate) for candidate in GRID]
    original = rows[GRID.index((ref_pi, REFERENCE))]
    repeat = measure(ref_pi, REFERENCE)
    if canonical_json(original) != canonical_json(repeat):
        raise AssertionError("The repeated reference did not reproduce the original physical future")
    raw = out / "futures" / f"{key}.json"
    atomic_json(raw, dict(state_hash=identity, candidates=rows, repeated_reference=repeat))
    result.update(contrasts(rows, ref_pi), raw_sha256=file_sha256(raw), repeat_exact=True,
                  repeat_trajectory_sha256=repeat["trajectory_sha256"],
                  candidates=len(rows), penalized=sum(r["penalty"] > 0 for r in rows),
                  with_resets=sum(r["hold_resets"] > 0 for r in rows),
                  with_recovery=sum(r["recovered"] for r in rows),
                  with_interventions=sum(r["guard_interventions"] > 0 for r in rows))
    return result


def trace_row(trace):
    return dict(trajectory_sha256=trace["hash"].hexdigest(),
                **{k: v for k, v in trace.items() if k != "hash"})


def summarize(records):
    if len({r["key"] for r in records}) != len(records):
        raise ValueError("Duplicate landmark attempt")
    phases = {}
    for phase in ("all", "approach", "mid_hold", "nearby"):
        attempts = [r for r in records if phase == "all" or r["phase"] == phase]
        rows = [r for r in attempts if r["available"]]
        report = dict(attempts=len(attempts), observed=len(rows),
                      unavailable=dict(Counter(r["unavailable_reason"] for r in attempts if not r["available"])))
        phases[phase] = report
        if not rows:
            continue
        if any(not r["repeat_exact"] or r["candidates"] != len(GRID) for r in rows):
            raise ValueError("Incomplete or irreproducible finite grid")
        report.update(candidates=sum(r["candidates"] for r in rows), exact_repeats=len(rows),
                      penalized=sum(r["penalized"] for r in rows),
                      with_resets=sum(r["with_resets"] for r in rows),
                      with_recovery=sum(r["with_recovery"] for r in rows),
                      with_interventions=sum(r["with_interventions"] for r in rows),
                      strict_joint_wins=sum(r["strict_joint_gain"] > 1e-9 for r in rows),
                      median_strict_joint_gain=median(r["strict_joint_gain"] for r in rows),
                      interaction_eligible=sum(r["max_abs_interaction"] is not None for r in rows),
                      nonzero_interactions=sum((r["max_abs_interaction"] or 0) > 1e-9 for r in rows))
        for arm in ARMS:
            selected = [r["arms"][arm] for r in rows]
            report[arm] = dict(
                median_rank=median(r["rank"] for r in selected),
                median_gap_to_grid_min=median(r["gap_to_grid_min"] for r in selected),
                median_gain=median(r["gain"] for r in selected),
                improved=sum(r["gain"] > 1e-9 for r in selected),
                confirmed=sum(r["confirmed"] for r in selected),
                resets=sum(r["hold_resets"] for r in selected),
                guard_interventions=sum(r["guard_interventions"] for r in selected),
                total_gain={k: sum(r["weighted_gain"][k] for r in selected) for k in TERMS})
    return phases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--assets", type=Path)
    source.add_argument("--trained-course", type=Path, help="Fresh course SAC inference checkpoint")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--integrator", choices=("legacy", "midpoint"))
    p.add_argument("--course", action="store_true",
                   help="Use the formation-course rule with the original v5 actor (transfer only)")
    args = p.parse_args()
    if args.trained_course is not None:
        from control.trained_course import CONTRACT, TrainedCourseController
        if args.course or args.integrator == "legacy":
            p.error("Use --trained-course alone for the midpoint SAC grid")
        args.integrator = "midpoint"
        TrainedCourseController(args.trained_course)
    else:
        args.integrator = args.integrator or "legacy"
        weights(args.assets, 41)
    jobs, sources = [], []
    for group, count, phases in (("3_1", 6, ("approach", "mid_hold")), ("6_3", 3, ("nearby",))):
        cases = list(benchmark_scenes(DEV, [group]))[:count]
        if len(cases) != count:
            raise ValueError("Missing preregistered development cases")
        for entry, scene in cases:
            sources.append(dict(id=scene["id"], sha256=entry["sha256"], phases=phases))
            jobs.extend((scene, phase, args.assets, args.out) for phase in phases)
    args.out.mkdir(parents=True, exist_ok=False)
    plan = dict(schema="three-member-grid-v1", diagnostic_only=True, formal_evaluation=False,
                actor="attempt003-raw-700k-seed41", checkpoint_sha256=WEIGHTS[41],
                horizon_s=HORIZON, matchings=MATCHINGS, member_vectors=VECTORS, sources=sources,
                reference_and_repeat="minimum individual arrival cost assignment with member weights 0.5",
                approach="initial", mid_hold="first observed hold >= T_hold/2",
                nearby="first Fixed3Parallel crew, active external crew within 40m at 5s, shared batch horizon",
                script=file_sha256(__file__), implementation=implementation_fingerprint(ROOT))
    if args.trained_course is not None:
        plan.update(actor="course-sac", checkpoint_sha256=file_sha256(args.trained_course),
                    controller=TrainedCourseController.version, observation_contract=CONTRACT,
                    role_frame=COURSE_FRAME, actor_usage="fresh imitation and SAC training",
                    unfixed_member_weight="learned_adapter")
    elif args.course:
        from control.course_controller import CourseController
        plan.update(controller=CourseController.version, role_frame=COURSE_FRAME,
                    actor_usage="v5 transfer without retraining", unfixed_member_weight=COURSE_WEIGHT)
    if args.course or args.integrator != "legacy":
        plan["integrator"] = args.integrator
    atomic_json(args.out / "plan.json", plan)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=worker_init) as pool:
        records = list(pool.map(partial(run, course=args.course, integrator=args.integrator,
                                        trained_course=args.trained_course), jobs))
    summary = summarize(records)
    atomic_json(args.out / "records.json", records)
    atomic_json(args.out / "summary.json", summary)
    print(json.dumps(summary["all"], indent=2))


if __name__ == "__main__":
    main()
