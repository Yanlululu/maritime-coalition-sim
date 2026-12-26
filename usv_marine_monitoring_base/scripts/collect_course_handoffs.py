"""Measured Chapter 5 handoffs, developer and training sources only.

Collect one actual completion-to-dispatch boundary per source. Finish the
source mission under DispatchBaseline before following any private branch.
Branch outcomes condition on no further dispatches: other active teams
continue physically and released boats remain in the common IDLE policy.
A separate intervention defers the successor until another actual release.
No member, completion time, or label is copied from the scheduling proxy.
A paired pressure budget changes D before simulation. Both runs keep their
original group and split. A missing planning estimate triggers the local
dispatch rule and is never counted as a physical failure.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from itertools import islice
import json
from math import dist, isfinite
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.records import (atomic_json, encode_snapshot, file_sha256,
                          implementation_fingerprint, snapshot_hash)
from data.thesis_protocol import task_followup, with_batch_deadline
from env.scenarios import benchmark_scenes, canonical_bytes
from env.thesis import generate_batch
from env.world import COURSE_FRAME, World
from scheduling import run_mission
from scheduling.dispatch_baseline import DispatchBaseline
from scheduling.execution import ensure_fleet_execution_controller
from scripts.collect_thesis_events import follow_candidate
from scripts.diagnose_thesis import WEIGHTS, weights

OPTIONS = ("original_3", "replace_one", "expand_4", "expand_5", "expand_6")
LABEL_POLICY = "fixed_crew_no_further_dispatch"
WAIT = "withhold_dispatch_until_next_actual_release"
IMMEDIATE = "immediate"


def _geometry(scene):
    unchanged = deepcopy(scene)
    del unchanged["id"], unchanged["config"]["horizon"]
    for t in unchanged["targets"]:
        del t["deadline"]
    return sha256(canonical_bytes(unchanged)).hexdigest()


def sources(*, integrator="legacy", budget_pair=None):
    """Fixed 12 groups. Wait interventions are declared before seeing outcomes."""
    if integrator not in {"legacy", "midpoint"}:
        raise ValueError("Unknown integrator")
    if budget_pair is not None and (not isfinite(budget_pair) or budget_pair <= 0):
        raise ValueError("Require a finite positive paired deadline")
    for cohort in ("original_dev", "joint_dev", "original_train"):
        split = cohort.split("_")[1]
        for n, m, offset in ((6, 3, 0), (9, 4, 100)):
            if cohort == "joint_dev":
                cases = [generate_batch(n, m, i+offset, split="dev", deadline=210.) for i in range(2)]
            else:
                cases = [s for _, s in islice(benchmark_scenes(
                    ROOT / "data/benchmarks_v12" / split, [f"{n}_{m}"]), 2)]
            for i, source in enumerate(cases):
                scene = source if cohort == "joint_dev" else with_batch_deadline(source)
                digest = sha256(canonical_bytes(source)).hexdigest()
                config = dict(cohort=cohort, split=split, source_id=source["id"], source_sha256=digest,
                              source_group=source["design"].get("source_group", digest),
                              derived_sha256=sha256(canonical_bytes(scene)).hexdigest(),
                              seed=source["seed"], horizon_s=scene["config"]["horizon"],
                              geometry_sha256=_geometry(scene), integrator=integrator,
                              arm="reference", run_id=source["id"], budget_pair=budget_pair,
                              wait=i == 0 and cohort in ("original_train", "joint_dev"))
                yield config, scene
                if budget_pair is not None:
                    # A fresh run, including the first scheduling decision. No
                    # cropping, retrospective relabeling, or outcome selection.
                    budget = float(budget_pair)
                    if budget >= config["horizon_s"]:
                        raise ValueError("Pressure budget must be shorter than each reference")
                    pressure = deepcopy(scene)
                    suffix = f"-stress-D{budget!r}"
                    pressure["id"] += suffix
                    pressure["config"]["horizon"] = budget
                    for t in pressure["targets"]:
                        t["deadline"] = budget
                    if _geometry(pressure) != config["geometry_sha256"]:
                        raise AssertionError("Pairing changed the source geometry")
                    yield dict(config, arm="stress", run_id=source["id"] + suffix, horizon_s=budget,
                               derived_sha256=sha256(canonical_bytes(pressure)).hexdigest()), pressure


def proposals(world, target, original):
    """Issue only free members. Missing sizes are explicit attempts."""
    free = {int(i) for i in np.flatnonzero((world.assignments < 0) & (world.status == "IDLE"))}
    original = sorted(original)
    if len(set(original)) != 3 or len(original) != 3 or not free.issuperset(original):
        raise ValueError("The actual successor must have a fully released triple")
    if world.done or world.confirmed[target] or len(world._crews[target]):
        raise ValueError("Require a live, unassigned target")
    def distance(i):
        return dist(world.state[i, :2], world.target_pos[target]), i
    spare = sorted(free - set(original), key=distance)
    result = {"original_3": original}
    if spare:
        result["replace_one"] = sorted(sorted(original, key=distance)[:2] + spare[:1])
    for n in range(1, min(len(spare), 3)+1):
        result[f"expand_{3+n}"] = sorted(original + spare[:n])
    return result


def _save(world, controller):
    return dict(world=world.save_state(), controller=deepcopy(controller.save_state()))


def _branch(source_world, controller, snapshot):
    trial = source_world.clone()
    trial.restore_state(snapshot["world"])
    controller.restore_state(deepcopy(snapshot["controller"]))
    if snapshot_hash(_save(trial, controller)) != snapshot_hash(snapshot):
        raise AssertionError("Different branch initial state")
    return trial


def _probe(base, controller, target, crew, first_time, intervention):
    snapshot = _save(base, controller)
    identity = snapshot_hash(snapshot)
    choices = proposals(base, target, crew)
    rows = []
    try:
        for name, additions in choices.items():
            trial = _branch(base, controller, snapshot)
            row = follow_candidate(trial, controller, target, name, additions)
            # Historical collector also emits latent simulation parameters.
            # Retain only current measurements and common geometry in features.
            for key in ("max_speed", "max_turn_rate", "agility", "mode", "rho_target"):
                row["task_features"].pop(key, None)
            row.update(label_policy=LABEL_POLICY, state_id=identity,
                       member_release_s=[float(base.release_time[i]) for i in additions],
                       stop_state_id=snapshot_hash(_save(trial, controller)),
                       from_first_release_s=row["completion_s"]-first_time
                       if row["safe_confirmation"] is True else None)
            rows.append(row)
    finally:
        controller.restore_state(deepcopy(snapshot["controller"]))
    if snapshot_hash(_save(base, controller)) != identity:
        raise AssertionError("Branch changed its parent")
    return dict(intervention=intervention, state_id=identity, snapshot=encode_snapshot(snapshot),
                time_s=base.time, wait_s=base.time-first_time, target_id=target,
                just_completed=base.last_completed, idle=np.flatnonzero(base.assignments < 0).tolist(),
                rows=rows, unavailable=[dict(candidate=k, reason="insufficient_idle_members")
                                        for k in OPTIONS if k not in choices])


def _unavailable(intervention, reason, stop):
    return dict(intervention=intervention, reason=reason, stop_s=stop, rows=[],
                unavailable=[dict(candidate=k, reason=reason) for k in OPTIONS])


def _observed(world, start, target, end_ids):
    """Actual source retains the scheduler including any later interventions."""
    completion = float(world.completion_times[target]) if world.confirmed[target] else None
    sample = dict(target_id=target, time_s=start, deadline_s=world.horizon)
    outcome = task_followup(sample, world.dispatch_log, completion, world.last_collision,
                            world.assignments, world.time)
    end = completion if completion is not None else world.time
    # An action at the completion timestamp takes place after the observed
    # confirmation. It cannot affect the already completed task.
    other = [d for d in world.dispatch_log if d["target_id"] != target and start <= d["time"] < end]
    return dict(**sample, **outcome, completion_s=completion,
                other_dispatches=other, stop_state_id=end_ids.get(end),
                label_policy="actual_scheduler_censor_at_focal_reinforcement")


def collect_scene(config, scene, controller):
    """The source mission runs once. All counterfactuals start after it ends."""
    if (scene["split"] not in {"train", "dev"} or scene["split"] != config["split"] or
            sha256(canonical_bytes(scene)).hexdigest() != config["derived_sha256"]):
        raise ValueError("Expected the declared train/dev source")
    world = World(scene, config=dict(role_frame=COURSE_FRAME, integrator=config["integrator"]))
    controller = ensure_fleet_execution_controller(controller)
    source_hash = sha256()
    first, end_ids = None, {}

    def observe(before, after, action):
        nonlocal first
        source_hash.update(np.r_[world.time, world.state.ravel(), world.assignments,
                                 world.target_pos.ravel(), world.target_vel.ravel(), world.hold,
                                 world.confirmed, world.last_action.ravel()].tobytes())
        if world.last_completed or world.done:
            snap = _save(world, controller)
            end_ids[world.time] = snapshot_hash(snap)
            if first is None and not world.done and world.last_completed:
                first = snap

    result = run_mission(world, controller, DispatchBaseline(seed=41), step_callback=observe)
    if result.constraint_violations:
        raise AssertionError("Invalid source dispatch")
    terminal = _save(world, controller)
    final_id = snapshot_hash(terminal)
    support = []
    for e in result.events:
        if e["kind"] == "schedule":
            meta = e["decision"]["metadata"]
            support.append(dict(time_s=e["time"], triggers=e["triggers"], proposals=meta["proposals"],
                                supported=meta["valid"], reasons=meta["unsupported"],
                                local_fallback=meta["local_fallback"]))
    source = dict(**config, schema="course-handoffs-v2", role_frame=COURSE_FRAME,
                  scheduling_support=support,
                  controller_version=controller.version, actor_weight=controller.weight,
                  checkpoint_sha256=file_sha256(controller.checkpoint), execution_policy=controller.execution_policy,
                  source_stop=world.reason, source_time_s=world.time, source_collision=world.last_collision,
                  source_trajectory_sha256=source_hash.hexdigest(), source_terminal_id=final_id,
                  source_dispatches=world.dispatch_log, source_completion_s=result.completion_times,
                  source_releases=[e for e in result.events if e["kind"] == "task_completed"],
                  calibration_eligible=False, formal_evaluation=False, events=[])
    interventions = [IMMEDIATE, WAIT] if config["wait"] else [IMMEDIATE]
    if first is None:
        source["events"] = [_unavailable(i, "no_nonterminal_release", world.time) for i in interventions]
        return source
    try:
        base = _branch(world, controller, first)
        start = base.time
        new = [d for d in world.dispatch_log if d["kind"] == "new" and d["time"] == start]
        if not new:
            source["events"] = [_unavailable(i, "no_immediate_successor", start) for i in interventions]
            return source
        if len(new) != 1:
            raise AssertionError("Expected one pending target for these scales")
        target, crew = new[0]["target_id"], sorted(new[0]["members"])
        if not all(base.release_time[i] == start for i in crew):
            raise AssertionError("The initial full parallel dispatch should leave no spare triple")
        source.update(handoff_s=start, successor=target, original_members=crew,
                      actual=_observed(world, start, target, end_ids))
        immediate = _probe(base, controller, target, crew, start, IMMEDIATE)
        source["events"].append(immediate)
        original = immediate["rows"][0]
        actual = source["actual"]
        comparable = not actual["other_dispatches"] and actual["observation"] != "crew_changed"
        source["source_replay_exact"] = original["stop_state_id"] == actual["stop_state_id"] if comparable else None
        if source["source_replay_exact"] is False:
            raise AssertionError("Uninterrupted same-crew replay diverged from the actual source")
        if config["wait"]:
            # Suppress all new assignments until the next physical completion.
            # Active crews, idle navigation and all physical clocks continue.
            wait = _branch(world, controller, first)
            while not wait.done:
                wait.step(controller.act(wait))
                if wait.last_completed:
                    break
            if wait.done:
                source["events"].append(_unavailable(WAIT, wait.reason, wait.time))
            else:
                source["events"].append(_probe(wait, controller, target, crew, start, WAIT))
    finally:
        controller.restore_state(deepcopy(terminal["controller"]))
        if snapshot_hash(_save(world, controller)) != final_id:
            raise AssertionError("Original mission changed")
    return source


def _summarize_arm(records):
    if not records or len({b["source_group"] for b in records}) != len(records):
        raise ValueError("Require unique source groups")
    summary = {}
    for b in records:
        expected = [IMMEDIATE, WAIT] if b["wait"] else [IMMEDIATE]
        if [e["intervention"] for e in b["events"]] != expected:
            raise ValueError("Missing handoff attempt")
        for e in b["events"]:
            if Counter(r["candidate"] for r in e["rows"] + e["unavailable"]) != Counter(OPTIONS):
                raise ValueError("Missing or duplicate alternative")
            for r in e["rows"]:
                ok = r["safe_confirmation"]
                if ((ok is None) != r["censored"] or
                    (ok is True) != (r["conditional_time_s"] is not None) or
                    (ok is True) != (r["from_first_release_s"] is not None) or
                    r["state_id"] != e["state_id"] or not set(r["members"]).issubset(e["idle"])):
                    raise ValueError("Inconsistent timing, membership or censoring")
    for cohort in sorted({b["cohort"] for b in records}):
        batch = [b for b in records if b["cohort"] == cohort]
        info = dict(split=batch[0]["split"], source_groups=len(batch),
                    source_outcomes=dict(Counter(b["source_stop"] for b in batch)),
                    scheduling_calls=sum(len(b.get("scheduling_support", [])) for b in batch),
                    unsupported_rounds=sum(r["local_fallback"] for b in batch
                                           for r in b.get("scheduling_support", [])),
                    actual_handoffs=dict(Counter(b["actual"]["observation"] for b in batch if "actual" in b)),
                    exact_replays=sum(b.get("source_replay_exact") is True for b in batch),
                    intervened=sum("actual" in b and b["source_replay_exact"] is None for b in batch))
        for mode in (IMMEDIATE, WAIT):
            events = [e for b in batch for e in b["events"] if e["intervention"] == mode]
            rows = [r for e in events for r in e["rows"]]
            info[mode] = dict(attempts=len(events), snapshots=sum(bool(e["rows"]) for e in events),
                              missing_events=dict(Counter(e["reason"] for e in events if not e["rows"])),
                              outcomes=dict(Counter(r["observation"] for r in rows)),
                              candidates=dict(Counter(r["candidate"] for r in rows)),
                              missing_candidates=dict(Counter(r["reason"] for e in events for r in e["unavailable"])))
        summary[cohort] = info
    return dict(cohorts=summary, formal_evaluation=False, calibration_eligible=False,
                contrasts=[dict(source=b["source_id"], cohort=b["cohort"], source_group=b["source_group"],
                                run_id=b.get("run_id"), horizon_s=b.get("horizon_s"),
                                source_outcome=b["source_stop"], actual=b.get("actual", {}).get("observation"),
                                first_release_s=b.get("handoff_s"), successor=b.get("successor"),
                                immediate_s=b.get("actual", {}).get("conditional_time_s"),
                                trials=[dict(intervention=e["intervention"], wait_s=e.get("wait_s"),
                                             candidate=r["candidate"], members=r["members"],
                                             observation=r["observation"], observed_s=r["observed_s"],
                                             service_s=r["conditional_time_s"],
                                             total_s=r["from_first_release_s"])
                                        for e in b["events"] for r in e["rows"]]) for b in records])


def summarize(records):
    """Pair by geometry before counting. Never collapse a missing label to zero."""
    if not records or len({r.get("integrator") for r in records}) != 1:
        raise ValueError("Expected a single integrator")
    references = [r for r in records if r.get("arm", "reference") == "reference"]
    stress = [r for r in records if r.get("arm") == "stress"]
    if len(stress) + len(references) != len(records):
        raise ValueError("Unknown budget arm")
    summary = _summarize_arm(references)
    summary.update(source_groups=len(references), runs=len(records), integrator=records[0].get("integrator"))
    budgets = {r.get("budget_pair") for r in records}
    if len(budgets) != 1 or bool(stress) != (None not in budgets):
        raise ValueError("Budget pairing missing or inconsistent")
    if not stress:
        return summary
    summary["stress"] = _summarize_arm(stress)
    pressure = {r["source_group"]: r for r in stress}
    if pressure.keys() != {r["source_group"] for r in references}:
        raise ValueError("Incomplete budget pair")
    def details(b):
        calls = b["scheduling_support"]
        return dict(run_id=b["run_id"], horizon_s=b["horizon_s"], source_stop=b["source_stop"],
                    stop_s=b["source_time_s"], confirmations=len(b["source_completion_s"]),
                    unsupported_rounds=sum(x["local_fallback"] for x in calls),
                    scheduling_calls=len(calls), successor=b.get("successor"),
                    original_members=b.get("original_members"), actual=b.get("actual", {}).get("observation"),
                    immediate=[r["observation"] for r in b["events"][0]["rows"]])
    paired = []
    for ref in references:
        tight = pressure[ref["source_group"]]
        if (any(ref[key] != tight[key] for key in ("cohort", "split", "source_sha256", "geometry_sha256",
                                                    "source_id", "seed", "wait", "checkpoint_sha256",
                                                    "actor_weight", "role_frame", "controller_version"))
                or tight["horizon_s"] != ref["budget_pair"] or tight["horizon_s"] >= ref["horizon_s"]):
            raise ValueError("Paired geometries, budgets or execution settings differ")
        paired.append(dict(source_group=ref["source_group"], split=ref["split"], cohort=ref["cohort"],
                           source_id=ref["source_id"], reference=details(ref), stress=details(tight)))
    summary.update(paired_sources=paired, budget_pair=records[0]["budget_pair"])
    return summary


def controller_config(assets, trained):
    if (assets is None) == (trained is None):
        raise ValueError("Require exactly one deployment policy")
    if trained is not None:
        return dict(controller="TrainedCourseController", weight=None,
                    checkpoint_sha256=file_sha256(trained))
    weights(assets,41)
    return dict(controller="CourseController", weight=.1, checkpoint_sha256=WEIGHTS[41])


def build_controller(assets, trained, digest):
    if trained is not None:
        from control.trained_course import TrainedCourseController
        controller = TrainedCourseController(trained)
    else:
        from control.course_controller import CourseController
        controller = CourseController(weights(assets, 41), weight=.1)
    if file_sha256(controller.checkpoint) != digest:
        raise ValueError("Deployed policy differs from declared policy")
    return controller


def job(args):
    config, scene, assets, out, trained, digest = args
    actor = build_controller(assets, trained, digest)
    record = collect_scene(config, scene, actor)
    path = out / "sources" / (config["run_id"] + ".json")
    atomic_json(path, record)
    print(config["run_id"], record["source_stop"], [len(e["rows"]) for e in record["events"]], flush=True)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    policy = p.add_mutually_exclusive_group(required=True)
    policy.add_argument("--assets", type=Path)
    policy.add_argument("--trained-course", type=Path)
    p.add_argument("--workers", type=int, choices=(1, 2), default=2)
    p.add_argument("--integrator", choices=("legacy", "midpoint"), default="legacy")
    p.add_argument("--budget-pair", type=float, help="Additional shorter common deadline in seconds")
    args = p.parse_args()
    if args.trained_course and args.integrator != "midpoint":
        p.error("Trained course requires --integrator midpoint")
    model = controller_config(args.assets,args.trained_course)
    cases = list(sources(integrator=args.integrator, budget_pair=args.budget_pair))
    arms = 1 if args.budget_pair is None else 2
    if (len(cases) != 12*arms or len({c["source_group"] for c, _ in cases}) != 12
            or len({c["run_id"] for c, _ in cases}) != len(cases) or sum(c["wait"] for c, _ in cases) != 4*arms):
        raise ValueError("Incomplete declared sample")
    args.out.mkdir(parents=True, exist_ok=False)
    atomic_json(args.out / "plan.json", dict(
        sources=[c for c, _ in cases], role_frame=COURSE_FRAME, scheduler="DispatchBaseline",
        integrator=args.integrator, budget_pair=args.budget_pair, grouping_unit="source_group",
        strategy="compare", seed=41, **model,
        candidate_order=OPTIONS, candidate_rule="nearest spare replaces farthest or augments original",
        fixed_followup=LABEL_POLICY, wait_intervention=WAIT,
        implementation=implementation_fingerprint(ROOT),
        scripts={p.name: file_sha256(p) for p in (Path(__file__), ROOT/"scripts/collect_thesis_events.py",
                                                ROOT/"scripts/diagnose_thesis.py")},
        formal_evaluation=False, calibration_eligible=False))
    from evaluate_foundation import _worker_init
    with ProcessPoolExecutor(args.workers, initializer=_worker_init) as pool:
        paths = list(pool.map(job, [(c,s,args.assets,args.out,args.trained_course,model["checkpoint_sha256"])
                                    for c,s in cases]))
    records = [json.loads(path.read_bytes()) for path in paths]
    if any(any(r[k] != v for k, v in c.items()) for r, (c, _) in zip(records, cases, strict=True)):
        raise ValueError("Source group mismatch")
    summary = summarize(records)
    summary.update(source_files={path.name: file_sha256(path) for path in paths},
                   plan_sha256=file_sha256(args.out / "plan.json"))
    atomic_json(args.out / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("runs", "source_groups", "integrator", "cohorts")}, indent=2))
    if "stress" in summary:
        print(json.dumps(summary["stress"]["cohorts"], indent=2))


if __name__ == "__main__":
    main()
