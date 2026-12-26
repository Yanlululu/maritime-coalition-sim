"""Join fixed-crew physical branches without duplicating reference budgets or leaking outcomes."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.records import atomic_json, canonical_json, file_sha256

# IDs, scene seeds, simulator internals, next states and result codes are not input features.
TASK = ("remaining_deadline_s", "hold_s", "hold_required_s", "max_gap_rad", "r_min", "r_max",
        "phi_gap_max_rad", "reference_phase_rad", "target_velocity", "target_heading_sincos",
        "members_count", "effective_count")
MEMBER = ("body_velocity", "relative_ground_velocity", "relative_heading_sincos", "effective",
          "relative_position", "in_reinforcement_approach", "status")


def check_outcome(row):
    flag, duration = row["safe_confirmation"], row["conditional_time_s"]
    success = row["observation"] == "confirmed"
    failure = row["observation"] in {"deadline_failure", "involved_collision"}
    if flag is not (True if success else False if failure else None) or row["censored"] != (flag is None):
        raise ValueError("Conflicting outcome and censoring")
    if not success:
        if duration is not None or row["completion_s"] is not None:
            raise ValueError("A failed or censored task has no conditional completion time")
        return
    end = row["completion_s"]
    if (duration is None or end is None or not 0 < duration <= row["deadline_s"]-row["time_s"]+1e-8
            or not isclose(end-row["time_s"], duration, abs_tol=1e-8)):
        raise ValueError("Completion must be measured from evaluation, within budget")


def sample(record, event, row):
    check_outcome(row)
    task = row["task_features"]
    if (event["state_id"] != row["state_id"] or event["time_s"] != row["time_s"]
            or event["target_id"] != row["target_id"] or row["deadline_s"] != record["horizon_s"]
            or not isclose(task["remaining_deadline_s"], row["deadline_s"]-row["time_s"], abs_tol=1e-8)):
        raise ValueError("Wrong snapshot, target or clock")
    crew = row["members"]
    if (not 3 <= len(crew) <= 6 or len(set(crew)) != len(crew)
            or sorted(row["members_before"]+row["dispatched"]) != sorted(crew)
            or not set(row["dispatched"]).issubset(event["idle"])
            or [v["id"] for v in row["member_features"]] != crew or len(crew) != task["members_count"]):
        raise ValueError("Member association or occupancy mismatch")
    members = [{**{k:v[k] for k in MEMBER}, "newly_dispatched": v["id"] in row["dispatched"],
                "just_released": v["id"] in row["just_released"]} for v in row["member_features"]]
    inputs = dict(task={k:task[k] for k in TASK}, members=members,
                  external_active_count=len(row["external_active"]),
                  min_external_distance_m=row["min_external_distance_m"])
    meta = dict(source_group=record["source_group"], split=record["split"], run=record["run_id"],
                state_id=event["state_id"], target_id=event["target_id"], intervention=event["intervention"],
                candidate=row["candidate"], action=row["action"], crew=crew, budget_s=row["deadline_s"],
                evaluation_s=row["time_s"])
    labels = dict(safe_confirmation=row["safe_confirmation"], conditional_time_s=row["conditional_time_s"],
                  probability_mask=not row["censored"], duration_mask=row["safe_confirmation"] is True)
    return dict(meta=meta, inputs=inputs, labels=labels, observation=row["observation"])


def join(records):
    splits, rows, missing, seen, sources = {}, {}, {}, {}, {}
    controls = set()
    for record in records:
        group, split = record["source_group"], record["split"]
        if split not in ("train", "dev") or splits.setdefault(group, split) != split:
            raise ValueError("Source split leakage")
        if sources.setdefault(record["source_id"], group) != group:
            raise ValueError("Source changed group")
        controls.add((record["checkpoint_sha256"], record["actor_weight"], record["role_frame"],
                      record["integrator"], record["controller_version"]))
        for e in record["events"]:
            key = (group, record["horizon_s"], e["intervention"])
            digest = sha256(canonical_json(e)).hexdigest()
            if key in seen:
                if seen[key] != digest:
                    raise ValueError("Different results for the same source, budget and intervention")
                continue
            seen[key] = digest
            for r in e["rows"]:
                row = sample(record, e, r)
                identity = key + (r["target_id"],tuple(sorted(r["members"])))
                if identity in rows:
                    raise ValueError("Duplicate candidate")
                rows[identity] = row
            for r in e["unavailable"]:
                missing[key + (r["candidate"],)] = dict(source_group=group, split=split,
                    budget_s=record["horizon_s"], intervention=e["intervention"], **r)
    if len(controls) != 1:
        raise ValueError("Require one control and integration version")
    return [rows[k] for k in sorted(rows)], list(missing.values()), splits, controls.pop()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", nargs="+", required=True, type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    records = []
    for root in args.sources:
        summary = json.loads((root/"summary.json").read_bytes())
        files = summary["source_files"]
        if set(files) != {f.name for f in (root/"sources").glob("*.json")}:
            raise ValueError("Unexpected or absent source files")
        for name, digest in sorted(files.items()):
            path = root/"sources"/name
            if file_sha256(path) != digest:
                raise ValueError("Source content changed")
            records.append(json.loads(path.read_bytes()))
    rows, unavailable, splits, controls = join(records)
    args.out.mkdir(parents=True, exist_ok=False)
    report = {}
    for split in ("train", "dev"):
        part = [v for v in rows if v["meta"]["split"] == split]
        target = args.out/f"{split}.jsonl"
        target.write_bytes(b"".join(map(canonical_json, part)))
        report[split] = dict(groups=list(splits.values()).count(split), rows=len(part),
                             probability=sum(r["labels"]["probability_mask"] for r in part),
                             duration=sum(r["labels"]["duration_mask"] for r in part),
                             actions=Counter(r["meta"]["action"] for r in part),
                             observations=Counter(r["observation"] for r in part), sha256=file_sha256(target))
    atomic_json(args.out/"unavailable.json", unavailable)
    report.update(control=controls, source_splits=splits, unavailable=len(unavailable),
                  source_summaries=[file_sha256(d/"summary.json") for d in args.sources],
                  script_sha256=file_sha256(__file__), calibration_eligible=False, formal_evaluation=False)
    atomic_json(args.out/"summary.json", report)
    print({k:report[k] for k in ("train", "dev", "unavailable")})


if __name__ == "__main__":
    main()
