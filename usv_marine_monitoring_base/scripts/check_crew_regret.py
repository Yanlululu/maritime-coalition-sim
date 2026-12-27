"""Score fixed-crew counterfactuals at a common physical task boundary.

This development audit evaluates a single focal decision. It cannot establish
whole-batch performance. Immediate, delayed and reserve decisions are distinct.
Supply both trusted summary hashes before reconstructing any snapshot.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control.trained_course import TrainedCourseController
from data.records import (atomic_json, canonical_json, decode_snapshot, file_sha256,
                          snapshot_hash, validate_execution_policy)
from data.thesis_protocol import BATCH
from env.scenarios import canonical_bytes
from env.thesis import PROTOCOL, check_batch
from env.world import COURSE_FRAME, World
from scheduling.conditional_estimator import load_estimator
from scheduling.dispatch_baseline import MotionProxy
from scheduling.execution import ensure_fleet_execution_controller
from scheduling.model_core import DispatchObjective, estimate_current_efficacy
from scheduling.thesis_selection import Entry, RoundArchive
from scripts.collect_course_handoffs import LABEL_POLICY, _branch
from scripts.export_course_samples import join

def verified(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Archive digest mismatch for {path}")
    return json.loads(raw)


def sources(archive, actor_hash, summaries):
    """Check all raw hashes and the paired reserve provenance before decoding."""
    dev, raw_hashes = [], {}
    for name in ("handoffs","reserves"):
        trusted = summaries[name]
        root = archive/name
        summary = verified(root/"summary.json", trusted)
        plan = verified(root/"plan.json", summary["plan_sha256"])
        files = summary["source_files"]
        declared = {s["run_id"]+".json": s for s in plan["sources"]}
        if (set(files) != {f.name for f in (root/"sources").glob("*.json")} or set(files) != set(declared)
                or plan["checkpoint_sha256"] != actor_hash or plan["role_frame"] != COURSE_FRAME
                or plan["integrator"] != "midpoint" or summary["formal_evaluation"]):
            raise ValueError("Archive, controller or protocol mismatch")
        if name == "reserves" and (plan["archive_sha256"] != summaries["handoffs"]
                                    or plan["handoff_files"] != raw_hashes):
            raise ValueError("Unmatched reserve inputs")
        for filename, digest in sorted(files.items()):
            rec = verified(root/"sources"/filename, digest)
            validate_execution_policy(rec)
            if (rec["split"] != declared[filename]["split"] or rec["run_id"]+".json" != filename
                    or rec["controller_version"] != TrainedCourseController.version
                    or rec["actor_weight"] is not None or rec["checkpoint_sha256"] != actor_hash
                    or rec["role_frame"] != COURSE_FRAME or rec["integrator"] != "midpoint"
                    or (name == "reserves" and rec["handoff_sha256"] != raw_hashes[filename])):
                raise ValueError("Mismatched physical source")
            if rec["split"] == "dev":
                dev.append(rec)
        raw_hashes = files
    rows, _, groups, _ = join(dev)
    if not rows or not groups:
        raise ValueError("Incomplete development cohort")
    return dev, groups, len(rows)


def estimator_view(scene, state):
    """The paired original-dev derivative stores its joint clock only in design.

    Require the same fixed deadline for every target in the scene AND in the
    restored state. Map just the clock name on a copy used for prediction.
    A raw v1.2 scene or a mismatched frame/geometry remains incompatible.
    """
    cfg = state["config"]
    check_batch(scene, cfg)
    protocol = scene["design"].get("deadline_protocol")
    if protocol not in (BATCH, PROTOCOL) or any(t["deadline"] != cfg["horizon"] for t in state["targets"]):
        raise ValueError("Expected the archived common deadline")
    if protocol == BATCH:
        return dict(state, config=dict(cfg, deadline_protocol=PROTOCOL)), protocol
    return state, protocol


def restore(record, event, controller):
    snap = decode_snapshot(event["snapshot"])
    scene = snap["world"]["payload"]["scene"]
    if (snapshot_hash(snap) != event["state_id"] or scene["split"] != "dev"
            or sha256(canonical_bytes(scene)).hexdigest() != record["derived_sha256"]):
        raise ValueError("Unexpected physical snapshot or geometry")
    world = _branch(World(scene, config=dict(role_frame=COURSE_FRAME, integrator="midpoint")), controller, snap)
    j = event["target_id"]
    if (world.time != event["time_s"] or world.done or world.confirmed[j]
            or world.horizon != record["horizon_s"] or world.config["role_frame"] != COURSE_FRAME
            or world.config["integrator"] != "midpoint"):
        raise ValueError("Unexpected target, time or physical contract")
    for row in event["rows"]:
        if (row["label_policy"] != LABEL_POLICY or row["state_id"] != event["state_id"]
                or row["target_id"] != j or row["time_s"] != world.time or row["deadline_s"] != world.horizon
                or sorted(row["members_before"]) != sorted(world._crews[j].tolist())
                or any(world.status[i] != "IDLE" for i in row["dispatched"])
                or world.state[row["members"]].tolist() != row["member_states"]):
            raise ValueError("Crew, pose, task or evaluation time changed")
    return estimator_view(scene, world.global_state())


def score(crews, estimates, *, floor, epsilon):
    """Rank without outcomes. The fixed event time is common to all crews."""
    archive = RoundArchive(epsilon)
    predictions = []
    for row, est in zip(crews, estimates, strict=True):
        p, duration = est.probability, est.service_time
        predictions.append(dict(candidate=row["candidate"], members=row["members"],
                                probability=p, duration_s=duration,
                                unsupported_reason=est.diagnostics.get("invalid_reason")))
        if duration is not None:
            value = DispatchObjective(max(0., floor-p), duration)
            archive.consider(Entry(value, len(predictions)-1, tuple(sorted(row["members"]))))
    selected = archive.select().plan if archive.evaluated else None
    # Outcomes enter only after the final choice. A failed or censored
    # outcome has no duration and never incurs an invented time penalty.
    successful = []
    for item, row in zip(predictions, crews, strict=True):
        y = row["safe_confirmation"]
        item.update(observed_success=y, observed_duration_s=row["conditional_time_s"],
                    brier=(item["probability"]-y)**2 if y is not None else None)
        if y is True:
            successful.append(row["conditional_time_s"])
    fastest = min(successful, default=None)
    winner = predictions[selected] if selected is not None else None
    outcome = ("abstain" if winner is None else "censored" if winner["observed_success"] is None
               else "success" if winner["observed_success"] else "failure")
    return dict(predictions=predictions, supported=archive.evaluated, outcome=outcome,
                selected=winner["candidate"] if winner else None,
                strict_best=archive.best.objective.as_tuple() if archive.best else None,
                fastest_success_s=fastest, regret_s=(winner["observed_duration_s"]-fastest
                                                    if outcome == "success" else None))


def summarize(items):
    rows = [row for item in items for row in item["predictions"]]
    errors = [row["brier"] for row in rows if row["brier"] is not None]
    possible = [x for x in items if x["fastest_success_s"] is not None]
    times = [x["regret_s"] for x in possible if x["outcome"] == "success"]
    return dict(events=len(items), rows=len(rows), labelled=len(errors), brier=mean(errors) if errors else None,
                supported=sum(x["supported"] for x in items),
                unsupported=Counter(r["unsupported_reason"] or "unknown" for r in rows if r["duration_s"] is None),
                unsupported_successes=sum(r["duration_s"] is None and r["observed_success"] is True for r in rows),
                successful_available=len(possible), selected_success=len(times),
                mixed_events=sum(any(r["observed_success"] is False for r in x["predictions"]) for x in possible),
                abstentions=sum(x["outcome"] == "abstain" for x in items),
                abstained_with_success=sum(x["outcome"] == "abstain" for x in possible),
                failed_with_success=sum(x["outcome"] == "failure" for x in possible),
                censored_with_success=sum(x["outcome"] == "censored" for x in possible),
                fastest_selected=sum(t <= 1e-9 for t in times), mean_regret_s=mean(times) if times else None,
                max_regret_s=max(times, default=None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--fit", required=True, type=Path, help="Root of expanded and conditional fits")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--handoffs-sha256", required=True)
    parser.add_argument("--reserves-sha256", required=True)
    args = parser.parse_args()
    summaries = dict(handoffs=args.handoffs_sha256, reserves=args.reserves_sha256)
    actor = args.archive/"actor/actor.pt"
    actor_hash = file_sha256(actor)
    records, groups, count = sources(args.archive, actor_hash, summaries)
    controller = ensure_fleet_execution_controller(TrainedCourseController(actor))
    models = {"motion": MotionProxy()}
    for name, folder in (("original", args.archive/"fit-trained"), ("expanded", args.fit/"expanded"),
                         ("conditional", args.fit/"conditional")):
        model = load_estimator(folder/"model.json", controller_hash=actor_hash,
                               controller=controller.version, actor_weight=controller.weight)
        if model.source_groups.intersection(groups):
            raise ValueError("Development source used for fitting or calibration")
        models[name] = model
    events = []
    seen = set()
    for record in records:
        for event in record["events"]:
            rows = event["rows"]
            if not rows:
                continue
            group, budget, intervention = record["source_group"], record["horizon_s"], event["intervention"]
            # join() already rejects nonidentical duplicates for this key.
            key = group, budget, intervention, event["state_id"], event["target_id"], event["time_s"]
            if key in seen:
                continue
            seen.add(key)
            state, protocol = restore(record, event, controller)
            cfg = state["config"]
            scores = {}
            for name, model in models.items():
                estimates = [estimate_current_efficacy(state, event["target_id"], r["members"], model)
                             for r in rows]
                scores[name] = score(rows, estimates, floor=cfg["p_min"], epsilon=cfg["epsilon_p"])
            events.append(dict(source_group=group, source_protocol=protocol, estimator_protocol=cfg["deadline_protocol"],
                               deadline_s=budget, intervention=intervention,
                               state_id=event["state_id"], target_id=event["target_id"], time_s=event["time_s"],
                               arm=record["arm"], candidates=len(rows), floor=cfg["p_min"],
                               epsilon=cfg["epsilon_p"], scores=scores))
    if sum(e["candidates"] for e in events) != count:
        raise ValueError("Candidate count changed")
    sets = dict(all_rows=events, choices=[e for e in events if e["candidates"] > 1])
    for e in events:
        sets.setdefault(e["intervention"]+"/"+e["arm"], []).append(e)
        if e["candidates"] > 1:
            sets.setdefault("choices/"+e["source_protocol"], []).append(e)
    metrics = {label: {m: summarize([e["scores"][m] for e in subset]) for m in models}
               for label, subset in sets.items()}
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out/"events.jsonl"
    path.write_bytes(b"".join(map(canonical_json, events)))
    atomic_json(args.out/"summary.json", dict(script_sha256=file_sha256(__file__), checkpoint_sha256=actor_hash,
                source_summaries=summaries, model_sha256={k: getattr(v, "digest", None) for k, v in models.items()},
                events_sha256=file_sha256(path), groups=len(groups), formal_evaluation=False, metrics=metrics))
    print(json.dumps(metrics["choices"], indent=2))


if __name__ == "__main__":
    main()
