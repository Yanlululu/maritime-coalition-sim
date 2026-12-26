"""Compare continuing an active triple to adding newly released members.

A trusted local midpoint handoff archive defines every sampling opportunity.
These are interventions. The pending successor is deliberately deferred during
follow-up. Existing external teams and unassigned hulls remain physical.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from math import dist
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.records import (atomic_json, decode_snapshot, file_sha256,
                          implementation_fingerprint, snapshot_hash)
from env.scenarios import canonical_bytes
from env.world import COURSE_FRAME, World
from scheduling.execution import ensure_fleet_execution_controller
from scripts.collect_ch5_efficacy_data import _decision
from scripts.collect_course_handoffs import IMMEDIATE, LABEL_POLICY, _branch, _save
from scripts.collect_thesis_events import follow_candidate
from scripts.diagnose_thesis import WEIGHTS
from scripts.collect_course_handoffs import controller_config, build_controller

# The summary binds plan.json and every raw file. Check bytes before any
# snapshot reconstruction and pass only these verified records to workers.
OPTIONS = ("maintain", "add_1", "replace_reserve", "add_2", "add_3")
HIDDEN = ("max_speed", "max_turn_rate", "agility", "mode", "rho_target")


def _verified(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Untrusted or changed handoff file {path.name}")
    return json.loads(data)


def load_handoffs(root, trusted_summary_sha256, *, model=None):
    """Only use a trusted digest from a locally produced collector run."""
    if (len(trusted_summary_sha256) != 64 or
            any(c not in "0123456789abcdef" for c in trusted_summary_sha256)):
        raise ValueError("Expected a lowercase SHA-256 digest")
    summary = _verified(root/"summary.json", trusted_summary_sha256)
    plan = _verified(root/"plan.json", summary["plan_sha256"])
    if model is None:
        model = dict(controller="CourseController",weight=.1,checkpoint_sha256=WEIGHTS[41])
    if (plan["integrator"] != "midpoint" or plan["role_frame"] != COURSE_FRAME or
            plan["seed"] != 41 or any(plan[k]!=v for k,v in model.items())):
        raise ValueError("Incompatible handoff archive")
    for name, digest in plan["implementation"]["files"].items():
        if name.startswith(("env/", "control/", "scheduling/")) and file_sha256(ROOT/name) != digest:
            raise ValueError(f"Execution implementation changed: {name}")
    records = []
    for config in plan["sources"]:
        name = config["run_id"] + ".json"
        record = _verified(root/"sources"/name, summary["source_files"][name])
        if (config["split"] not in {"train", "dev"} or any(record[k] != v for k, v in config.items())
                or record["actor_weight"] != model["weight"]
                or record["checkpoint_sha256"] != model["checkpoint_sha256"]
                or record["events"][0]["intervention"] != IMMEDIATE):
            raise ValueError("Unexpected source or non-immediate snapshot")
        records.append(record)
    return records, summary


def candidates(world, target):
    """Never withdraw an active boat. Add only IDLEs released at this event."""
    free = [i for i in range(world.n_usv) if world.assignments[i] < 0 and
            world.status[i] == "IDLE" and world.release_time[i] == world.time]
    free.sort(key=lambda i: (dist(world.state[i, :2], world.target_pos[target]), i))
    if len(world._crews[target]) != 3 or world.done or world.confirmed[target]:
        return {}
    choices = {"maintain": []}
    if free:
        choices["add_1"] = free[:1]
    if len(free) >= 2:
        choices["replace_reserve"] = free[1:2]
        choices["add_2"] = sorted(free[:2])
    if len(free) >= 3:
        choices["add_3"] = sorted(free[:3])
    return choices


def dispatch_pose(base, target, additions):
    """Inspect actual membership and reference at dispatch, before any rollout."""
    view = base.clone()
    if additions:
        view.apply_decision(_decision(view, target, additions, reinforcement=True))
    phase = base.target_reference_heading(target) if additions else base.reference_heading(target)
    mapping = view.role_mapping(target)
    if mapping["reference_heading"] != phase or view.time != base.time or not np.array_equal(view.state, base.state):
        raise AssertionError("Incorrect formation frame or changed physical state")
    return phase, mapping


def _trial(base, controller, snapshot, target, deferred, name, additions):
    phase, mapping = dispatch_pose(base, target, additions)
    trial = _branch(base, controller, snapshot)
    row = follow_candidate(trial, controller, target, name, additions)
    dispatches = trial.dispatch_log[len(base.dispatch_log):]
    if (len(dispatches) != int(bool(additions)) or any(
            d["target_id"] != target or d["kind"] != "reinforcement" or d["time"] != base.time
            for d in dispatches) or len(trial._crews[deferred]) or trial.confirmed[deferred]
            or row["members"] != mapping["member_ids"] or row["just_released"] != sorted(additions)):
        raise AssertionError("Conflicting dispatch during fixed-crew follow-up")
    for key in HIDDEN:
        row["task_features"].pop(key, None)
    row["task_features"]["reference_phase_rad"] = phase
    ids = row["members"]
    row.update(label_policy=LABEL_POLICY, role_mapping=mapping, state_id=snapshot_hash(snapshot),
               member_release_s=[float(base.release_time[i]) if base.release_time[i] >= 0 else None for i in ids],
               from_first_release_s=row["conditional_time_s"], stop_member_states=trial.state[ids].tolist(),
               stop_state_id=snapshot_hash(_save(trial, controller)))
    return row


def collect(record, controller):
    event = record["events"][0]
    result = dict(intervention="reserve", rows=[], unavailable=[], time_s=event.get("time_s"),
                  state_id=event.get("state_id"), deferred_target=event.get("target_id"),
                  target_id=None, original_members=[], idle=event.get("idle", []))
    def unavailable(reason):
        result.update(reason=reason, unavailable=[dict(candidate=k, reason=reason) for k in OPTIONS])
        return result
    if "snapshot" not in event:
        return unavailable(event["reason"])
    snap = decode_snapshot(event["snapshot"])
    scene = snap["world"]["payload"]["scene"]
    if (scene["split"] not in {"train", "dev"} or scene["split"] != record["split"]
            or sha256(canonical_bytes(scene)).hexdigest() != record["derived_sha256"]
            or snapshot_hash(snap) != event["state_id"]):
        raise ValueError("Mismatch in archived physical state")
    controller = ensure_fleet_execution_controller(controller)
    base = _branch(World(scene, config=dict(role_frame=COURSE_FRAME, integrator="midpoint")), controller, snap)
    pending = event["target_id"]
    if (base.time != event["time_s"] or base.done or base.config["integrator"] != "midpoint"
            or base.config["role_frame"] != COURSE_FRAME or controller.weight != record["actor_weight"]
            or file_sha256(controller.checkpoint) != record["checkpoint_sha256"]
            or controller.version != record["controller_version"]
            or base.confirmed[pending] or len(base._crews[pending]) or not base.last_completed
            or base.horizon != record["horizon_s"] or not np.isnan(base.started_at[pending])):
        raise ValueError("Expected first release before successor dispatch")
    active = [j for j, crew in enumerate(base._crews) if len(crew) and not base.confirmed[j]]
    result.update(snapshot=event["snapshot"], just_completed=base.last_completed, active_targets=active)
    if not active:
        return unavailable("no_active_coalition")
    target = min(active)
    result.update(target_id=target, original_members=base._crews[target].tolist())
    choices = candidates(base, target)
    if not choices:
        return unavailable("not_an_active_triple")
    try:
        for name in OPTIONS:
            if name not in choices:
                result["unavailable"].append(dict(candidate=name, reason="insufficient_released_members"))
                continue
            result["rows"].append(_trial(base, controller, snap, target, pending, name, choices[name]))
    finally:
        controller.restore_state(deepcopy(snap["controller"]))
        if snapshot_hash(_save(base, controller)) != event["state_id"]:
            raise AssertionError("Reserve trials changed the archived source")
    return result


def job(args):
    record, assets, out, digest, trained = args
    actor = build_controller(assets,trained,record["checkpoint_sha256"])
    event = collect(record, actor)
    batch = {k: record[k] for k in ("run_id", "source_id", "source_group", "seed", "arm", "split",
             "cohort", "horizon_s", "budget_pair", "geometry_sha256", "derived_sha256", "source_sha256",
             "controller_version", "execution_policy", "checkpoint_sha256", "actor_weight", "integrator",
             "role_frame", "calibration_eligible", "formal_evaluation")}
    batch.update(schema="course-reserve-v1", handoff_sha256=digest, events=[event])
    path = out/"sources"/(record["run_id"]+".json")
    atomic_json(path, batch)
    print(record["run_id"], Counter(r["observation"] for r in event["rows"]), flush=True)
    return path


def summarize(records):
    groups = {}
    for b in records:
        key = b["source_group"]
        arms = groups.setdefault(key, {})
        if b["arm"] in arms:
            raise ValueError("Duplicate source arm")
        arms[b["arm"]] = b
        event = b["events"][0]
        if Counter(r["candidate"] for r in event["rows"]+event["unavailable"]) != Counter(OPTIONS):
            raise ValueError("Incomplete candidate accounting")
        for row in event["rows"]:
            ok = row["safe_confirmation"]
            if ((ok is True) != (row["conditional_time_s"] is not None) or (ok is None) != row["censored"]
                    or row["state_id"] != event["state_id"] or set(HIDDEN).intersection(row["task_features"])
                    or row["members_before"] != event["original_members"]
                    or row["target_id"] == event["deferred_target"]):
                raise ValueError("Invalid reserve label")
    for arms in groups.values():
        if set(arms) != {"reference", "stress"} or any(
                arms["reference"][k] != arms["stress"][k] for k in ("geometry_sha256", "split", "source_id")):
            raise ValueError("Unpaired geometry")
    def report(events):
        rows = [r for e in events for r in e["rows"]]
        return dict(attempts=len(events), snapshots=sum(bool(e["rows"]) for e in events),
                    unavailable=dict(Counter(r["reason"] for e in events for r in e["unavailable"])),
                    outcomes=dict(Counter(r["observation"] for r in rows)),
                    by_candidate={k: dict(Counter(r["observation"] for r in rows if r["candidate"] == k))
                                  for k in OPTIONS})
    arms = {}
    for arm in ("reference", "stress"):
        cases = [b for b in records if b["arm"] == arm]
        arms[arm] = dict(overall=report([b["events"][0] for b in cases]), cohorts={
            c: report([b["events"][0] for b in cases if b["cohort"] == c])
            for c in sorted({b["cohort"] for b in cases})})
    return dict(source_groups=len(groups), runs=len(records), arms=arms,
                formal_evaluation=False, calibration_eligible=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    policy = p.add_mutually_exclusive_group(required=True)
    policy.add_argument("--assets",type=Path)
    policy.add_argument("--trained-course",type=Path)
    for key in ("handoffs", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--workers", type=int, choices=(1, 2), default=2)
    p.add_argument("--trusted-summary-sha256", required=True,
                   help="SHA-256 of summary.json from your own trusted handoff run. Never trust external archives.")
    args = p.parse_args()
    model = controller_config(args.assets,args.trained_course)
    inputs, archive = load_handoffs(args.handoffs,args.trusted_summary_sha256,model=model)
    args.out.mkdir(parents=True, exist_ok=False)
    atomic_json(args.out/"plan.json", dict(
        archive_sha256=args.trusted_summary_sha256, handoff_files=archive["source_files"],
        sources=[dict(run_id=b["run_id"], group=b["source_group"], split=b["split"],
                      state_id=b["events"][0].get("state_id")) for b in inputs],
        target_rule="minimum active ID before successor dispatch", actor_weight=model["weight"],
        candidate_order=OPTIONS, addition_rule="nearest newly released, substitute second nearest for add_1",
        controller=model["controller"], checkpoint_sha256=model["checkpoint_sha256"], role_frame=COURSE_FRAME,
        integrator="midpoint", label_policy=LABEL_POLICY, deferred_successor=True,
        implementation=implementation_fingerprint(ROOT),
        scripts={p.name:file_sha256(p) for p in (Path(__file__), ROOT/"scripts/collect_course_handoffs.py",
                                               ROOT/"scripts/collect_thesis_events.py")}))
    from evaluate_foundation import _worker_init
    jobs = [(b, args.assets, args.out, archive["source_files"][b["run_id"]+".json"],args.trained_course) for b in inputs]
    with ProcessPoolExecutor(args.workers, initializer=_worker_init) as pool:
        paths = list(pool.map(job, jobs))
    records = [json.loads(path.read_bytes()) for path in paths]
    summary = summarize(records)
    summary.update(plan_sha256=file_sha256(args.out/"plan.json"),
                   source_files={path.name: file_sha256(path) for path in paths})
    atomic_json(args.out/"summary.json", summary)
    print(json.dumps({arm: info["overall"] for arm, info in summary["arms"].items()}))


if __name__ == "__main__":
    main()
