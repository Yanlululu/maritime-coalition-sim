"""Reconstruct observed crew labels and decompose MotionProxy position error.

Pass one or more complete train or dev cohort directories. Each controller
and each split is audited separately. No fitting or mission replay is done.
Only observations already made at the evaluation epoch enter the proxy.
Optional --labels exports independently reconstructed outcomes with row keys.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import atan2, hypot, isclose, isfinite, pi
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.records import atomic_json, canonical_json, file_sha256
from scheduling.dispatch_baseline import MotionProxy
from scheduling.model_core import estimate_current_efficacy, state_maps
from scheduling.nominal_release import predict_releases


def check(valid, context):
    if not valid:
        raise ValueError(context)


def outcome(row, record):
    """Compute fixed-crew follow-up from actual events, independently of task_followup."""
    j, t = row["target_id"], row["time_s"]
    changes = [d["time"] for d in record["dispatches"] if d["target_id"] == j and d["time"] > t]
    release = record["releases"].get(str(j))
    collision = record["collision"]
    end = record["elapsed_s"]
    if changes:
        end, reason, success = min(changes), "crew_changed", None
    elif release:
        end, reason, success = release["time_s"], "confirmed", True
        check(row["members"] == release["members"], "Crew differs at confirmation")
    elif collision:
        crew = row["members"]
        local = collision["first"] in crew or (
            collision["second"] == j if collision["reason"] == "target_collision"
            else collision["second"] in crew)
        reason, success = ("involved_collision", False) if local else ("other_collision", None)
    else:
        check(isclose(end, record["deadline_s"], abs_tol=1e-8), "Unrecognized early stop")
        reason, success = "deadline_failure", False
    check(t < end <= record["elapsed_s"], "Invalid event order")
    return dict(observation=reason, observed_s=end-t, safe_confirmation=success, censored=success is None,
                completion_s=end if success else None, conditional_time_s=end-t if success else None,
                release_states=release["states"] if success else None,
                final_target_pos=release["target_pos"] if success else None,
                final_target_vel=release["target_vel"] if success else None)


def check_release(cfg, release):
    ids, states = release["members"], release["states"]
    check(sorted(map(int, states)) == ids and 3 <= len(ids) <= 6, "Invalid release roster")
    check(all(len(v) == 6 and all(map(isfinite, v)) for v in states.values()), "Bad release state")
    check(all(len(release[k]) == 2 and all(map(isfinite, release[k])) for k in ("target_pos", "target_vel")),
          "Bad final target state")
    x, y = release["target_pos"]
    # Late reserves need not yet be effective when the original members confirm.
    relative = [(v[0]-x, v[1]-y) for v in states.values()]
    angles = sorted(atan2(b, a) for a, b in relative if cfg["r_min"] <= hypot(a, b) <= cfg["r_max"])
    check(len(angles) >= 3, "Too few effective members at confirmation")
    gap = max(b-a for a, b in zip(angles, angles[1:]+[angles[0]+2*pi]))
    check(gap <= cfg["phi_gap_max"]+1e-8, "Incomplete bearing coverage")
    return f"{len(angles)} of {len(ids)}"


def reconcile(record, stats):
    """Cross-check decisions, actual orders, occupied intervals and confirmed releases."""
    cfg, stop, deadline = record["config"], record["elapsed_s"], record["deadline_s"]
    check(deadline == cfg["horizon"] and 0 < stop <= deadline+1e-8 and cfg["safety_enabled"],
          "Wrong horizon or unguarded execution")
    events = record["events"]
    schedules = [e for e in events if e["kind"] == "schedule"]
    check(len(schedules) == record["schedule_calls"], "Incorrect scheduler count")
    planned = [(e["time"], kind, d["members"], d["target_id"]) for e in schedules
               for kind, field in (("new", "new_coalitions"), ("reinforcement", "reinforcements"))
               for d in e["decision"][field]]
    actual = [(d["time"], d["kind"], d["members"], d["target_id"]) for d in record["dispatches"]]
    check(planned == actual, "Dispatch differs from issued decision")
    for kind, event in (("new", "task_started"), ("reinforcement", "task_reinforced")):
        check([(e["time"], e["members"], e["target_id"]) for e in events if e["kind"] == event]
              == [(t, crew, j) for t, k, crew, j in actual if k == kind], "Dispatch event mismatch")
    releases = record["releases"]
    completed = [e for e in events if e["kind"] == "task_completed"]
    check(len(completed) == len({e["target_id"] for e in completed}) == len(releases), "Repeated release")
    for e in completed:
        r = releases[str(e["target_id"])]
        check(e["time"] == r["time_s"] <= stop and sorted(e["released_members"]) == r["members"],
              "Release differs from confirmation")
        stats["at_release"][check_release(cfg, r)] += 1
    targets = set(range(len(record["hold_resets"])))
    check((record["reason"] == "safe_success") == (len(completed) == len(targets) and not record["collision"]),
          "Invalid batch outcome")
    check(events[-1]["kind"] == "mission_finished" and events[-1]["time"] == stop
          and events[-1]["reason"] == record["reason"] and set(events[-1]["confirmed"]) == set(map(int, releases)),
          "Inconsistent terminal event")
    collision = record["collision"]
    if collision:
        check(collision["reason"] == record["reason"] and collision["time"] == stop,
              "Inconsistent collision type or time")
    else:
        check(record["reason"] == "safe_success" or
              (record["reason"] == "timeout" and isclose(stop, deadline, abs_tol=1e-8)),
              "Inconsistent terminal result")
    previous, orders = {}, {}
    crews = defaultdict(list)
    for d in record["dispatches"]:
        j, t = d["target_id"], d["time"]
        check(j in targets and 0 <= t < stop and (t, j) not in orders, "Invalid dispatch")
        check((d["kind"] == "new") == (not crews[j]), "Invalid crew change")
        orders[t, j] = d
        for i, state in zip(d["members"], d["physical_state"], strict=True):
            if i in previous:
                old = releases[str(previous[i])]
                check(old["time_s"] <= t and previous[i] != j, "Concurrent occupation")
                stats["reuse"]["actual"] += 1
                if old["time_s"] == t:
                    check(state == old["states"][str(i)], "Changed hull state at immediate reuse")
                    stats["reuse"]["immediate"] += 1
            previous[i] = j
            crews[j].append(i)
        check(3 <= len(set(crews[j])) == len(crews[j]) <= 6, "Invalid crew size")
    check(set(record["unstarted"]) == targets-set(crews), "Wrong unstarted task list")
    for j, r in releases.items():
        check(sorted(crews[int(j)]) == r["members"], "Released roster differs from orders")
    contact = None
    if collision:
        active = {i:j for i, j in previous.items() if str(j) not in releases}
        first, second = active.get(collision["first"]), collision["second"]
        if collision["reason"] == "target_collision":
            contact = "idle_target" if first is None else "own_target" if first == second else "other_target"
        elif first is None or second not in active:
            contact = "idle_boat"
        else:
            contact = "same_crew" if first == active[second] else "different_crews"
    check(contact == record["contact"], "Wrong contact attribution")
    return orders


def verify_rows(record, stats):
    orders = reconcile(record, stats)
    seen = set()
    for row in record["rows"]:
        state, j, t = row["state"], row["target_id"], row["time_s"]
        check(all(row[k] == record[k] for k in ("seed", "scene_id", "source_group", "split", "deadline_s")),
              "Observation source mismatch")
        check(t == state["time"] and (t, j) not in seen, "Duplicate or misdated observation")
        seen.add((t, j))
        target = state["targets"][j]
        check(all(g["deadline"] == record["deadline_s"] and
                  (g["completion_time"] is None or g["completion_time"] <= t)
                  for g in state["targets"]), "Future confirmation or wrong deadline")
        check(all(u["release_time"] <= t and u["status_since"] <= t for u in state["usvs"]),
              "Observation includes a future member state")
        prior = sorted(i for d in record["dispatches"] if d["target_id"] == j and d["time"] < t
                       for i in d["members"])
        check(prior == sorted(target["members"]) == sorted(row["members_before"])
              and row["active"] is bool(prior) and not target["confirmed"], "Incorrect prior crew")
        cmd = orders.pop((t, j), None)
        if cmd:
            expected = "start" if not prior else "reinforce"
            check(row["event"] == expected and row["members"] == sorted(prior+cmd["members"]),
                  "Dispatch observation mismatch")
            for i, physical in zip(cmd["members"], cmd["physical_state"], strict=True):
                u = state["usvs"][i]
                check(u["status"] == "IDLE" and physical == [*u["position"], u["heading"], *u["body_velocity"]],
                      "Invalid pre-dispatch member state")
            if expected == "start":
                stats["initial_sizes"][len(row["members"])] += 1
        else:
            check(row["members"] == prior and prior and row["event"] in ("first_hold", "transit"),
                  "Incorrect in-progress crew")
            if row["event"] == "first_hold":
                check(0 < target["hold"] <= target["T_hold"], "Invalid hold observation")
        rebuilt = outcome(row, record)
        for key, value in rebuilt.items():
            check(row[key] == value and type(row[key]) is type(value), f"Label mismatch at {t}, target {j}: {key}")
        if rebuilt["safe_confirmation"]:
            check(rebuilt["conditional_time_s"] + 1e-8 >= target["T_hold"] - target["hold"],
                  "Confirmation earlier than remaining hold")
        stats["events"][row["event"]] += 1
        stats["observations"][rebuilt["observation"]] += 1
        yield row, rebuilt
    check(not orders, "Dispatch without observation")


def proxy_terms(row):
    """Exact vector identity for a clock forecast and a constant-velocity centre."""
    state, j, ids = row["state"], row["target_id"], row["members"]
    estimate = estimate_current_efficacy(state, j, ids, MotionProxy())
    duration = estimate.service_time
    if duration is None:
        return []
    boats, targets = state_maps(state)
    target = targets[j]
    p0, v = np.asarray(target["position"]), np.asarray(target["velocity"])
    predicted = predict_releases(boats, target, ids, duration, state["config"])
    # No outcome is read until both forecast time and hull states are fixed.
    observed = row["conditional_time_s"]
    centre = np.asarray(row["final_target_pos"])
    clock = v*(duration-observed)
    motion = p0+v*observed-centre
    terms = []
    for i in ids:
        nominal = np.asarray(predicted[i]["position"])
        measured = np.asarray(row["release_states"][str(i)][:2])
        member = (nominal-p0-v*duration)-(measured-centre)
        total = nominal-measured
        check(np.max(np.abs(total-(clock+motion+member))) < 1e-8, "Position decomposition mismatch")
        terms.append(np.stack((clock, motion, member, total)))
    return terms


def summarize(terms):
    if not terms:
        return dict(member_records=0)
    terms = np.stack(terms)
    total = terms[:, 3, :]
    norm = np.linalg.norm(terms, axis=2)
    squared = (total**2).sum()
    weights = (terms*total[:, None, :]).sum(axis=(0, 2))/squared if squared else None
    return dict(member_records=len(terms), average_norm_m=norm.mean(axis=0),
                median_norm_m=np.median(norm, axis=0), contribution_to_squared_error=weights)


def audit(folder, label_stream=None):
    folder = Path(folder)
    summary = json.loads((folder/"summary.json").read_bytes())
    plan = json.loads((folder/"plan.json").read_bytes())
    split = plan["split"]
    check(split in ("train", "dev") and not plan["formal_evaluation"], "Require train/dev cohort")
    check(summary["plan_sha256"] == file_sha256(folder/"plan.json"), "Altered plan")
    files = summary["source_files"]
    check(set(files) == {f.name for f in (folder/"sources").glob("*.json")}, "Unexpected source set")
    if "sources" in plan:
        declared = {s["id"]:s for s in plan["sources"]}
        check(len(plan["sources"]) == len(declared) == summary["source_groups"], "Duplicated source")
    else:
        declared = {k:dict(sha256=v, arm="baseline") for k, v in plan["scenes"].items()}
        check(len(declared) == summary["overall"]["n"], "Development group count mismatch")
    check(len(files) == len(declared) > 0, "Incomplete cohort")
    stats = defaultdict(Counter)
    groups = set()
    rows_hash = sha256()
    terms, stages = defaultdict(list), defaultdict(Counter)
    for name, digest in sorted(files.items()):
        path = folder/"sources"/name
        check(Path(name).name == name and file_sha256(path) == digest, f"File mismatch: {name}")
        record = json.loads(path.read_bytes())
        cfg = record["config"]
        check(cfg["dt_sim"] == plan.get("dt", plan.get("dt_sim")) and cfg["integrator"] == plan["integrator"]
              and cfg["role_frame"] == plan.get("role_frame", cfg["role_frame"]), "Wrong integration contract")
        expected = declared.pop(record["scene_id"])
        group = record["source_group"]
        check(group not in groups and record["split"] == split and expected.get("source_group", group) == group
              and record["scene_sha256"] == expected["sha256"] and record["arm"] == expected["arm"],
              f"Source mismatch: {name}")
        groups.add(group)
        stats["terminals"][record["reason"]] += 1
        if record["contact"]:
            stats["contacts"][record["contact"]] += 1
        try:
            for row, label in verify_rows(record, stats):
                key = {k:row[k] for k in ("source_group", "split", "event", "time_s", "target_id", "members")}
                line = canonical_json(dict(plan_sha256=summary["plan_sha256"], **key, **label))
                rows_hash.update(line)
                if label_stream:
                    label_stream.write(line)
                stage = row["event"]
                if stage == "start":
                    stage = "first_dispatch" if row["time_s"] == 0 else "later_start"
                stages[stage][label["observation"]] += 1
                if label["safe_confirmation"]:
                    values = proxy_terms(row)
                    terms[stage].extend(values)
                    if not values:
                        stages[stage]["confirmed_without_supported_estimate"] += 1
        except (ValueError, KeyError, IndexError) as error:
            raise ValueError(f"{name}: {error}") from error
    if "sources" in plan:
        for k in ("events", "observations", "initial_sizes", "terminals"):
            check({str(key):v for key, v in stats[k].items()} == summary[k], f"Aggregate mismatch: {k}")
    else:
        check(stats["terminals"] == summary["overall"]["outcomes"], "Dev outcomes mismatch")
    return dict(split=split, source_groups=len(groups), controller=plan.get("controller", plan.get("policy")),
                checkpoint_sha256=plan["checkpoint_sha256"], plan_sha256=summary["plan_sha256"],
                summary_sha256=file_sha256(folder/"summary.json"), rebuilt_labels_sha256=rows_hash.hexdigest(),
                counts=stats, stages=stages, proxy_position={s:summarize(terms[s]) for s in stages})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--labels", type=Path, help="Optional JSONL containing every reconstructed label")
    a = p.parse_args()
    if a.labels and a.labels.resolve() == a.out.resolve():
        p.error("Use distinct paths for statistics and labels")
    for dst in (a.out, a.labels):
        if dst and any(dst.resolve().is_relative_to(folder.resolve()) for folder in a.folders):
            p.error("Keep outputs outside the measured sources")
    if a.labels:
        a.labels.parent.mkdir(parents=True, exist_ok=True)
        with a.labels.open("xb") as stream:
            try:
                results = [audit(folder, stream) for folder in a.folders]
            except Exception:
                a.labels.unlink()
                raise
    else:
        results = [audit(folder) for folder in a.folders]
    atomic_json(a.out, dict(
        schema="physical-crew-audit-v1", script_sha256=file_sha256(__file__), cohorts=results,
        proxy="MotionProxy fixed reference, including for fitted-controller trajectories",
        terms=["v*(forecast time - observed time)", "initial centre + v*observed time - actual centre",
               "(nominal hull - forecast centre) - (observed hull - actual centre)", "total"],
        statistic="Successful rows with supported estimates only. Each member observation has one vote. "
                  "Mean norms do not add. Signed projections onto total error sum to 1 for the first three "
                  "terms unless total error is zero. No independence of repeated observations is assumed."))


if __name__ == "__main__":
    main()
