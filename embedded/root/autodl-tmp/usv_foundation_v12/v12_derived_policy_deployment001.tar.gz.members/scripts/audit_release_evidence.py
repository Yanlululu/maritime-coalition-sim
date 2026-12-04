"""Read-only reconciliation of release summaries with every physical evidence file.

This checks recorded evidence, not a new simulation or an evaluation for tuning.
The existing gates still own grid sizes, statistical comparisons and performance
thresholds. Missing or inconsistent evidence fails closed. Unconfirmed completion
times may be NaN in NPZ and null in JSON; all physical state arrays must be finite.
Snapshot object tags are never instantiated by this auditor.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.records import TERMINAL_REASONS, canonical_json, file_sha256, validate_efficacy_record, validate_execution_policy

SECTION_NAMES = ("fusion", "provenance", "trajectories", "reinforcement", "ch5")
SCHEMA = "usv-release-evidence-audit-v1"
TOL = 1.e-7


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b, *, tolerance=TOL):
    return bool(np.allclose(a, b, atol=tolerance, rtol=1.e-10, equal_nan=False))


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def integer(value, minimum=0):
    return type(value) is int and value >= minimum


class EvidenceReader:
    """Relative references cannot escape their explicit input root."""
    def __init__(self):
        self.files = {}

    @staticmethod
    def path(root, relative):
        root = Path(root).resolve()
        name = str(relative).replace("\\", "/")
        parts = PurePosixPath(name)
        require(name and not parts.is_absolute() and ":" not in name and
                all(p not in {"", ".", ".."} for p in name.split("/")), "unsafe evidence reference")
        candidate = root / Path(*parts.parts)
        for parent in (candidate, *candidate.parents):
            if parent == root:
                break
            require(not parent.is_symlink() and not getattr(parent, "is_junction", lambda: False)(),
                    "linked evidence reference is not allowed")
        path = candidate.resolve()
        require(root in path.parents and path.is_file(), "missing or escaped evidence reference: " + name)
        return path

    def bytes(self, root, relative, label):
        path = self.path(root, relative)
        value = path.read_bytes()
        receipt = {"input": label, "path": str(relative).replace("\\", "/"),
                   "bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}
        key = (label, receipt["path"])
        require(key not in self.files or self.files[key] == receipt, "evidence changed during audit")
        self.files[key] = receipt
        return value

    def json(self, root, relative, label):
        return json.loads(self.bytes(root, relative, label).decode("utf-8-sig"))

    def jsonl(self, root, relative, label):
        return [json.loads(line) for line in self.bytes(root, relative, label).decode("utf-8-sig").splitlines() if line.strip()]

    def npz(self, root, relative, label):
        payload = self.bytes(root, relative, label)
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            return {name: archive[name] for name in archive.files}


def section():
    return {"passed": True, "errors": [], "error_count": 0, "counts": {}}


def error(part, context, message):
    part["passed"] = False
    part["error_count"] += 1
    # Bound diagnostic output, never the number of inspected artifacts.
    if len(part["errors"]) < 150:
        part["errors"].append({"context": context, "error": str(message)[:600]})


def count(part, key, value=1):
    part["counts"][key] = part["counts"].get(key, 0) + value


def checked(part, context, callback):
    try:
        return callback()
    except Exception as exc:
        error(part, context, f"{type(exc).__name__}: {exc}")
        return None


def check_physical_arrays(arrays, *, evaluation=False):
    required = {"time", "state", "target_pos", "target_vel", "assignments", "status", "hold", "gaps",
                "raw_action", "applied_action", "thrust"}
    if evaluation:
        required |= {"target_heading", "valid_counts", "confirmed", "status_since", "release_time",
                     "completion_times", "fusion_weights", "idle_override", "policy_action", "r_min", "r_max", "r_safe", "phi_gap_max", "T_hold"}
    require(required <= set(arrays), "trajectory is missing required arrays: " + ", ".join(sorted(required - set(arrays))))
    times = arrays["time"]
    require(times.ndim == 1 and len(times) > 0, "invalid trajectory time axis")
    frames = len(times)
    state, targets = arrays["state"], arrays["target_pos"]
    require(state.ndim == 3 and state.shape[0] == frames and state.shape[2] == 6, "expected full 3-DoF vessel state")
    require(targets.ndim == 3 and targets.shape[0] == frames and targets.shape[2] == 2, "invalid target position shape")
    n, t = state.shape[1], targets.shape[1]
    require(n >= 3 and t >= 1, "empty fleet or target set")
    shapes = {"target_vel": (frames, t, 2), "assignments": (frames, n), "status": (frames, n),
              "hold": (frames, t), "gaps": (frames, t), "raw_action": (frames, n, 2),
              "applied_action": (frames, n, 2), "thrust": (frames, n, 2)}
    if evaluation:
        shapes.update(target_heading=(frames, t), valid_counts=(frames, t), confirmed=(frames, t),
                      status_since=(frames, n), release_time=(frames, n), completion_times=(t,),
                      fusion_weights=(frames - 1, n), idle_override=(frames - 1, n), policy_action=(frames - 1, n, 2))
    for name, shape in shapes.items():
        require(arrays[name].shape == shape, "trajectory shape mismatch: " + name)
    for name, values in arrays.items():
        if name == "status":
            require(values.dtype.kind in "US" and set(np.unique(values)) <= {"IDLE", "APPROACHING", "ENGAGED", "RELEASED"},
                    "invalid member lifecycle state")
        elif name == "completion_times":
            require(values.dtype.kind in "fiu" and not np.isinf(values).any(), "invalid completion-time sentinel")
        elif name == "terminal_collision":
            require(values.shape == () and values.dtype.kind in "US", "terminal collision must be a scalar JSON string without pickle")
        else:
            require(values.dtype.kind in "fbiu" and np.isfinite(values).all(), "nonfinite or nonnumeric trajectory array: " + name)
    require(np.all(np.diff(times) > 0) and times[0] >= 0, "physical time must increase strictly")
    assignment = arrays["assignments"]
    require(assignment.dtype.kind in "iu" and np.all((assignment >= -1) & (assignment < t)), "invalid assignment indices")
    for target in range(t):
        sizes = np.sum(assignment == target, axis=1)
        require(np.all((sizes == 0) | ((sizes >= 3) & (sizes <= 6))), "physical coalition size outside [3,6]")
    require(np.all(arrays["hold"] >= 0) and np.all((arrays["gaps"] >= 0) & (arrays["gaps"] <= 2*np.pi + TOL)),
            "invalid physical hold or angular gap")
    require(np.all(np.abs(arrays["raw_action"]) <= 1. + TOL) and np.all(np.abs(arrays["applied_action"]) <= 1. + TOL),
            "normalized actuator saturation violated")
    require(close(arrays["thrust"], 750. * arrays["applied_action"] + 250.), "applied action and actual thrust disagree")
    if evaluation:
        require(arrays["confirmed"].dtype.kind == "b" and not np.any(arrays["confirmed"][:-1] & ~arrays["confirmed"][1:]),
                "confirmation cannot be undone")
        require(not arrays["confirmed"][0].any(), "evaluation cannot start already confirmed")
        for key in ("r_min", "r_max", "r_safe", "phi_gap_max", "T_hold"):
            require(arrays[key].shape == () and float(arrays[key]) > 0, "invalid task parameter: " + key)
        require(float(arrays["phi_gap_max"]) < np.pi, "angular gap bound is not a closed encirclement criterion")
        require(np.all(arrays["hold"] <= float(arrays["T_hold"]) + TOL), "holding progress exceeds its confirmation threshold")
    return frames, n, t


def integration_steps(times, dt_sim):
    require(finite_number(dt_sim) and dt_sim > 0, "missing finite positive integration time step")
    # World integrates at a fixed global dt_sim grid, including shortened steps.
    return int(np.sum(np.ceil((times[1:] - 1.e-9) / dt_sim) - np.floor((times[:-1] + 1.e-9) / dt_sim)))


def audit_terminal_evidence(record, arrays, *, required=False):
    """Check direct World counters, with explicit legacy absence and no substep reconstruction."""
    names = ("terminal_collision", "hold_reset_counts")
    missing = [f"{source}.{name}" for source, value in (("record", record), ("npz", arrays))
               for name in names if name not in value]
    require(not required or not missing, "missing direct physical evidence: " + ", ".join(missing))
    reason = record["reason"]
    require(reason in TERMINAL_REASONS, "unknown physical terminal reason")
    times, hold, confirmed = arrays["time"], arrays["hold"], arrays["confirmed"]
    frames, targets = hold.shape
    n = arrays["state"].shape[1]
    # World.hold_resets counts advance_hold geometry interruptions. Its
    # collision branch clears outstanding holds without incrementing it.
    visible = (hold[:-1] > TOL) & (hold[1:] <= TOL) & ~confirmed[:-1]
    excluded = []
    if reason.endswith("collision") and len(visible):
        excluded = np.flatnonzero(visible[-1] & ~confirmed[-1]).tolist()
        visible[-1, ~confirmed[-1]] = False
    result = {"complete": not missing, "missing": missing, "full_substep_trajectory": False,
              "visible_zero_reset_lower_bound": visible.sum(axis=0).tolist(),
              "collision_clear_excluded_targets": excluded,
              "counter_semantics": "World.hold_resets: geometric interruptions counted inside advance_hold; terminal collision clearing is separate"}
    counts = None
    if "hold_reset_counts" in arrays:
        counts = arrays["hold_reset_counts"]
        require(counts.shape == (frames, targets) and counts.dtype.kind in "iu", "invalid physical hold-reset counter shape/type")
        require(np.all(counts >= 0) and int(counts.max(initial=0)) <= np.iinfo(np.int64).max,
                "physical hold-reset counts outside nonnegative int64 range")
        counts = counts.astype(np.int64)
        require(np.all(counts[0] == 0) and np.all(counts[1:] >= counts[:-1]), "hold-reset counters must start at zero and never decrease")
        increments = np.diff(counts, axis=0)
        require(np.all(increments >= visible), "physical hold-reset counts are below visible zero-reset lower bound")
        require(not np.any(increments[confirmed[:-1]]), "completed targets cannot gain new geometric hold resets")
    if "hold_reset_counts" in record:
        final = record["hold_reset_counts"]
        require(isinstance(final, list) and len(final) == targets and
                all(integer(value) and value <= np.iinfo(np.int64).max for value in final),
                "invalid per-target terminal hold-reset counts")
        require(all(value >= lower for value, lower in zip(final, result["visible_zero_reset_lower_bound"])),
                "terminal hold-reset counts are below visible zero-reset lower bound")
        if counts is not None:
            require(np.array_equal(final, counts[-1]), "JSON and NPZ terminal hold-reset counts disagree")
    collision_present = "terminal_collision" in record or "terminal_collision" in arrays
    collision = record.get("terminal_collision")
    if "terminal_collision" in arrays:
        encoded = arrays["terminal_collision"]
        require(encoded.shape == () and encoded.dtype.kind in "US", "terminal collision must be scalar JSON")
        raw = encoded.item()
        if isinstance(raw, bytes):raw = raw.decode("utf-8")
        stored = json.loads(raw)
        if "terminal_collision" in record:
            require(canonical_json(stored) == canonical_json(collision), "JSON and NPZ terminal collision disagree")
        collision = stored
    if collision_present:
        if not reason.endswith("collision"):
            require(collision is None, "noncollision terminal must carry null collision evidence")
            require(finite_number(record["minimum_separation"]) and
                    record["minimum_separation"] + TOL >= float(arrays["r_safe"]),
                    "noncollision terminal reports a physical safety-distance violation")
        else:
            require(isinstance(collision, dict) and
                    {"time", "reason", "first", "second", "distance", "simultaneous_count"} <= set(collision),
                    "collision terminal lacks the World collision record")
            require(collision["reason"] == reason and finite_number(collision["time"]) and
                    close(collision["time"], times[-1]) and collision["time"] > times[0],
                    "collision category or physical substep timestamp disagrees with terminal")
            first, second = collision["first"], collision["second"]
            require(integer(first) and first < n and integer(second), "invalid terminal collision IDs")
            if reason == "target_collision":
                require(second < targets and not confirmed[-1, second], "collision target is absent or already externally removed")
                endpoint = float(np.linalg.norm(arrays["state"][-1, first, :2] - arrays["target_pos"][-1, second]))
            else:
                require(first < second < n, "boat collision requires distinct ordered vessel IDs")
                assignment = arrays["assignments"][-1]
                intra = assignment[first] >= 0 and assignment[first] == assignment[second]
                require(intra == (reason == "intra_collision"), "collision category disagrees with physical terminal coalitions")
                endpoint = float(np.linalg.norm(arrays["state"][-1, first, :2] - arrays["state"][-1, second, :2]))
            distance = collision["distance"]
            require(finite_number(distance) and 0 <= distance < float(arrays["r_safe"]) and distance <= endpoint + TOL,
                    "collision distance is outside safety bound or exceeds its physical endpoint distance")
            require(finite_number(record["minimum_separation"]) and close(distance, record["minimum_separation"]),
                    "terminal swept collision distance disagrees with global minimum separation")
            maximum_pairs = n * (n - 1) // 2 + n * int((~confirmed[-1]).sum())
            require(integer(collision["simultaneous_count"], 1) and collision["simultaneous_count"] <= maximum_pairs,
                    "invalid simultaneous collision-pair count")
    return result


def audit_trajectory(record, arrays, *, require_physical_evidence=False):
    frames, n, t = check_physical_arrays(arrays, evaluation=True)
    times = arrays["time"]
    require(frames >= 2 and close(times[0], 0.), "evaluation must contain actual physical evolution from t=0")
    require(record["n_usv"] == n and record["n_targets"] == t and record["control_calls"] == frames - 1, "record dimensions/control count disagree with trajectory")
    require(close(record["elapsed_s"], times[-1]), "elapsed time disagrees with terminal physical frame")
    config = record["effective_world_config"]
    require(np.all(np.diff(times) <= config["dt_control"] + TOL), "control interval exceeds declared dt_control")
    require(record["physics_steps"] == integration_steps(times, config["dt_sim"]), "physics-step count disagrees with integration grid")
    for name in ("r_min", "r_max", "r_safe", "phi_gap_max", "T_hold"):
        require(close(float(arrays[name]), config[name]), "physical task parameter differs from declared effective config: " + name)
    confirmed = arrays["confirmed"][-1]
    require(int(confirmed.sum()) == record["confirmed_count"], "confirmed count disagrees with physical terminal frame")
    require(record["safe_success"] == bool(confirmed.all()) == (record["reason"] == "safe_success"), "safe terminal label disagrees with physical confirmations")
    require(len(record["completion_times"]) == t, "missing per-target completion labels")
    for j in range(t):
        completion = arrays["completion_times"][j]
        value = record["completion_times"][j]
        if confirmed[j]:
            first = np.flatnonzero(arrays["confirmed"][:, j])[0]
            require(finite_number(value) and close(completion, value) and close(completion, times[first]), "confirmation timestamp disagrees with first confirmed frame")
            require(completion > float(arrays["T_hold"]) and close(arrays["hold"][first, j], arrays["T_hold"]), "confirmation lacks the physical holding interval")
        else:
            require(value is None and np.isnan(completion), "unconfirmed target must retain null/NaN completion-time sentinel")
    require((finite_number(record["makespan_s"]) and close(record["makespan_s"], times[-1])) if confirmed.all()
            else record["makespan_s"] is None, "censored failure cannot be reported as a successful makespan")
    audit_terminal_evidence(record, arrays, required=require_physical_evidence)
    return frames - 1


def _event_index(times, event):
    when = event.get("time")
    require(finite_number(when), "event lacks finite physical timestamp")
    index = int(np.searchsorted(times, when))
    candidates = [i for i in (index - 1, index) if 0 <= i < len(times) and close(times[i], when)]
    require(bool(candidates), "event timestamp has no matching physical frame")
    return min(candidates, key=lambda i: abs(times[i] - when))


def audit_events(record, arrays, events):
    """Rebuild action-time crews; stored frames precede same-time dispatches."""
    times, assignment = arrays["time"], arrays["assignments"]
    require(events and all(isinstance(event, dict) for event in events), "missing physical event log")
    event_times = [event.get("time") for event in events]
    require(all(finite_number(value) for value in event_times) and np.all(np.diff(event_times) >= -TOL), "event log is not in physical time order")
    post_dispatch = assignment[:-1].copy()
    expected_dispatch, actual_dispatch = Counter(), Counter()
    completion_events = Counter()
    schedules, operator_rows = 0, []
    n_targets = arrays["confirmed"].shape[1]
    for event in events:
        index = _event_index(times, event)
        kind = event.get("kind")
        require(kind != "constraint_violation", "event log contains a hard-constraint violation")
        if kind == "schedule":
            schedules += 1
            require(index < len(post_dispatch), "dispatch after final physical frame")
            decision = event["decision"]
            operator_rows.extend(decision.get("metadata", {}).get("alns_operator_history", []))
            current = post_dispatch[index]
            for key, emitted in (("new_coalitions", "task_started"), ("reinforcements", "task_reinforced")):
                for group in decision[key]:
                    target, members = group["target_id"], group["members"]
                    require(integer(target) and target < n_targets and members and len(set(members)) == len(members), "invalid dispatch target or duplicate/empty members")
                    require(all(integer(i) and i < len(current) for i in members), "dispatch member outside fleet")
                    require(not arrays["confirmed"][index, target] and np.all(current[members] == -1), "dispatch withdraws a busy vessel or serves a completed target")
                    size = int(np.sum(current == target))
                    require(size == 0 if key == "new_coalitions" else size >= 3, "new/reinforcement dispatch misclassifies an active coalition")
                    require(3 <= size + len(members) <= 6, "dispatch violates coalition bounds")
                    if key == "reinforcements":
                        require(times[index] > 0, "t=0 assignment is not a mid-task reinforcement")
                    current[members] = target
                    expected_dispatch[(emitted, index, target, tuple(sorted(members)))] += 1
        elif kind in {"task_started", "task_reinforced"}:
            actual_dispatch[(kind, index, event["target_id"], tuple(sorted(event["members"])))] += 1
        elif kind == "task_completed":
            completion_events[(index, event["target_id"])] += 1
            if record["mode"] == "multi":
                require(index > 0 and set(event.get("released_members", [])) == set(np.flatnonzero(post_dispatch[index - 1] == event["target_id"])),
                        "completion event does not synchronously release its actual members")
        elif kind == "mission_finished":
            require(index == len(times) - 1 and event["reason"] == record["reason"] and
                    set(event["confirmed"]) == set(np.flatnonzero(arrays["confirmed"][-1])), "mission finish event disagrees with terminal state")
    require(expected_dispatch == actual_dispatch, "dispatch decisions and actual task_started/task_reinforced events disagree")
    changes = arrays["confirmed"][1:] & ~arrays["confirmed"][:-1]
    expected_completion = Counter((int(i + 1), int(j)) for i, j in np.argwhere(changes))
    require(completion_events == expected_completion, "task completion events disagree with physical confirmation transitions")
    expected_next = post_dispatch.copy()
    for index, target in np.argwhere(changes):
        expected_next[index, expected_next[index] == target] = -1
    require(np.array_equal(expected_next, assignment[1:]), "members changed without a matching dispatch or confirmed release")
    reinforcements = [event for event in events if event["kind"] == "task_reinforced"]
    require(record["reinforcement_count"] == len(reinforcements) and record["reinforced_member_count"] == sum(len(e["members"]) for e in reinforcements),
            "reinforcement totals do not match real dispatch events")
    require(record["schedule_calls"] == schedules and record["constraint_violations"] == 0, "schedule receipt count or constraint status mismatch")
    actual_waits = [e for e in events if e['kind'] == 'wait_for_crew_finished' and e.get('actual_wait') is True]
    started = [e for e in events if e['kind'] == 'wait_for_crew_started']
    for event in actual_waits:
        require(event['duration_s'] > 0 and any(e['target_id'] == event['target_id'] and close(e['time'] + event['duration_s'], event['time']) for e in started), 'actual wait lacks a matching physical-time start')
    require(record.get('wait_for_crew_count') == len(actual_waits) and close(record.get('wait_for_crew_seconds'), sum(e['duration_s'] for e in actual_waits)), 'actual wait count/duration differs from logged physical events')
    sizes = {str(m): 0.0 for m in range(3, 7)}
    for target in range(n_targets):
        counts = np.sum(post_dispatch == target, axis=1)
        require(np.all((counts == 0) | ((counts >= 3) & (counts <= 6))), "action-time crew violates coalition size")
        for m in range(3, 7):
            sizes[str(m)] += float(np.diff(times)[counts == m].sum())
    require(set(record["coalition_size_seconds"]) == set(sizes) and all(close(value, record["coalition_size_seconds"][m]) for m, value in sizes.items()),
            "coalition size durations disagree with action-time crews")
    total = sum(sizes.values())
    require(close(record["mean_active_coalition_size"], sum(int(m)*value for m, value in sizes.items())/total) if total else record["mean_active_coalition_size"] is None,
            "mean active coalition size disagrees with physical durations")
    require(record["alns_operator_iterations"] == len(operator_rows) and
            record["alns_destroy_counts"] == dict(Counter(row["destroy"] for row in operator_rows)) and
            record["alns_repair_counts"] == dict(Counter(row["repair"] for row in operator_rows)), "ALNS execution totals disagree with actual schedule history")
    return post_dispatch, len(reinforcements)


def audit_idle_execution(record, arrays, post_dispatch):
    """IDLE owns unassigned hulls; the active Actor action is never overwritten."""
    validate_execution_policy(record)
    mask, policy = arrays['idle_override'], arrays['policy_action']
    active=arrays['fusion_active']
    require(active.dtype.kind == 'b' and active.shape == post_dispatch.shape and np.array_equal(active,post_dispatch>=0),
            'Action-time active mask differs from event-reconstructed assignments')
    expected_idle=~active
    require(mask.dtype.kind == 'b' and mask.shape == post_dispatch.shape and np.array_equal(mask,expected_idle),
            'Common IDLE override mask must select every and only action-time idle vessel')
    require(policy.shape == (*post_dispatch.shape, 2) and np.isfinite(policy).all() and np.all(np.abs(policy)<=1.+TOL),
            'Missing, nonfinite or out-of-bounds pre-IDLE policy actions')
    submitted=arrays['raw_action'][1:]
    require(submitted.shape == policy.shape and np.array_equal(submitted[~mask],policy[~mask]),
            'Common IDLE layer changed an active coalition policy action')
    require(integer(record.get('idle_override_vessel_steps')) and record['idle_override_vessel_steps']==int(mask.sum()),
            'IDLE execution ownership count differs from the raw control-frame mask')
    return int(mask.sum())


def audit_fusion(record, arrays, post_dispatch):
    require(post_dispatch is not None, "missing validated action-time assignment reconstruction")
    audit_idle_execution(record,arrays,post_dispatch)
    weights = arrays["fusion_weights"]
    require(np.isfinite(weights).all() and np.all((weights >= 0) & (weights <= 1)), "nonfinite or out-of-range raw fusion weight")
    # The producer extends a Python list via ndarray.tolist(), then reduces
    # in float64. NPZ stores the original float32 actor output; mirror the
    # producer's accumulation precision rather than relaxing agreement bounds.
    active = weights[post_dispatch >= 0].astype(np.float64)
    require('fusion_active' in arrays and np.array_equal(arrays['fusion_active'], post_dispatch >= 0), 'recorded active fusion mask disagrees with actual dispatch')
    temporal = [float(np.std(weights[post_dispatch[:, i] >= 0, i].astype(np.float64))) for i in range(weights.shape[1]) if np.sum(post_dispatch[:, i] >= 0) >= 2]
    require(record.get('fusion_weight_temporal_std_by_member') == temporal and (close(record.get('fusion_weight_temporal_std_mean'), float(np.mean(temporal)), tolerance=1e-10) if temporal else record.get('fusion_weight_temporal_std_mean') is None), 'temporal lambda variation does not match raw active-member actions')
    require(record.get("fusion_weight_scope") == "assigned_vessels_only" and record.get("fusion_weight_samples") == len(active), "fusion sample count/scope differs from actual assigned vessels")
    for field, function in (("mean", np.mean), ("std", np.std), ("min", np.min), ("max", np.max)):
        value = record.get("fusion_weight_" + field)
        require(finite_number(value) and close(value, float(function(active)), tolerance=1.e-10) if len(active) else value is None,
                "missing/nonfinite/inconsistent per-episode fusion statistic: " + field)
    if record["mode"] == "single":
        require(len(active) > 0, "single-target controller has no actual active-vessel actions")
    if record["controller_baseline"] in {"SAC", "Boids"} and len(active):
        require(np.all(active == (1. if record["controller_baseline"] == "SAC" else 0.)), "pure controller did not use its declared fusion endpoint")
    calls = record.get("safety_filter_calls")
    require(record.get("effective_world_config", {}).get("safety_enabled") is True and integer(calls, 1) and calls == len(weights),
            "safety filter must actually execute once for every physical control action")
    for field in ("safety_interventions", "safety_rejections", "safety_prediction_calls", "safety_predicted_candidates", "safety_risk_activations", "safety_infeasible_predictions"):
        require(integer(record.get(field)), "missing real nonnegative safety counter: " + field)
    changed = int(np.any(np.abs(arrays["applied_action"][1:] - arrays["raw_action"][1:]) > 1.e-10, axis=2).sum())
    require(record["safety_interventions"] == changed, "safety intervention count disagrees with actual filtered actions")
    return len(active), changed


def training_registry(directories, reader, part):
    registry, seen = {}, set()
    from control.sac import read_checkpoint
    for index, directory in enumerate(directories):
        root, label = Path(directory), f"training_{index}"
        def inspect():
            provenance = reader.json(root, "provenance.json", label)
            require(provenance.get("foundation_version") == "v1.2-foundation" and provenance.get("run_role") == "main", "pilot or missing main-training provenance")
            role, seed = provenance.get("mode"), provenance.get("seed")
            require(role in {"fusion", "sac"} and integer(seed), "invalid main training role/seed")
            require((role, seed) not in registry, "duplicate supplied main training role/seed")
            selected_relative = 'stable_best.pt'
            config_record = reader.json(root, 'config.json', label)
            if config_record.get('observer_protocol'):
                from scripts.averaged_policy_evidence import verify_final_average
                selected = verify_final_average(root)
                selected_relative = Path(selected['path']).relative_to(root.resolve()).as_posix()
                for filename, expected in selected['evidence_files'].items():
                    evidence_path = Path(filename)
                    evidence_root = root.resolve() if evidence_path.is_relative_to(root.resolve()) else root.resolve().parent
                    evidence_label = label if evidence_root == root.resolve() else label+'_observer_protocol'
                    relative = evidence_path.relative_to(evidence_root).as_posix()
                    reader.bytes(evidence_root, relative, evidence_label)
                    require(reader.files[evidence_label, relative]['sha256'] == expected, 'derived-policy evidence changed during audit')
            path = reader.path(root, selected_relative)
            digest = file_sha256(path)
            saved = read_checkpoint(path)
            config = saved.get("config", {})
            from scripts.full_foundation import validate_main_origin
            summary = reader.json(root,'summary.json',label)
            validate_main_origin(root,saved,provenance,summary)
            if role == 'sac':
                require(summary.get('bc_updates') == 0 and summary.get('bc_env_steps') == 0 and config.get('bc_steps', 0) == 0, 'pure SAC has behavior-cloning or missing zero-BC evidence')
            require(config.get("policy_mode") == role and config.get("seed") == seed and config.get("baseline") == ("ARBoids" if role == "fusion" else "SAC"), "selected checkpoint is not the declared independently trained role/seed")
            require(saved.get("checkpoint_kind") == "inference_only" and integer(saved.get("training", {}).get("updates"), 1), "selected main policy lacks actual training updates")
            require(digest not in seen, "independent roles/seeds share one identical checkpoint")
            seen.add(digest)
            registry[role, seed] = digest
            reader.files[label, selected_relative] = {"input": label, "path": selected_relative, "bytes": path.stat().st_size, "sha256": digest}
            count(part, "main_checkpoints")
        checked(part, label, inspect)
    fusion_seeds = {seed for role, seed in registry if role == "fusion"}
    sac_seeds = {seed for role, seed in registry if role == "sac"}
    if len(fusion_seeds) < 3 or fusion_seeds != sac_seeds:
        error(part, "training_grid", "require the same >=3 independent main seeds for fusion and pure SAC")
    return registry


def audit_episode_provenance(record, manifest, registry):
    definition = manifest["definition"]
    validate_execution_policy(record,definition)
    require(record.get("schema") == "usv-foundation-evaluation-v1" and record.get("complete") is True and record.get("run_fingerprint") == manifest["fingerprint"], "record is not complete or belongs to a different evaluation")
    require(record["mode"] == definition["mode"] and record["method"] in definition["methods"] and record["trained_seed"] in definition["trained_seeds"], "record role/seed/method is absent from evaluation definition")
    baseline = record["controller_baseline"]
    require(baseline == (record["method"] if record["mode"] == "single" else definition["controller_baseline"]), "record controller differs from declared evaluation method")
    if baseline == "Boids":
        require(record["controller_role"] == "untrained_deterministic" and record["checkpoint_sha256"] is None, "Boids mislabeled as a learned controller")
        return
    role = "sac" if baseline == "SAC" else "fusion"
    expected = {"SAC": "independently_trained_pure_sac", "ARBoids": "trained_adaptive_fusion", "ArrivalCost+Fusion": "arrival_cost_matching_with_fusion"}
    require(baseline in expected and record["controller_role"] == expected[baseline], "an endpoint ablation is not an independently trained SAC baseline")
    require(definition.get("sac_endpoint_ablation") is False, "formal evaluation enables a shared-actor SAC endpoint ablation")
    require(record["checkpoint_sha256"] == registry.get((role, record["trained_seed"])) and record["checkpoint_sha256"] is not None, "evaluation checkpoint does not match its actual independent main role/seed")
    info = definition["method_checkpoints"][baseline][str(record["trained_seed"])]
    require(info["sha256"] == record["checkpoint_sha256"] and info["saved_seed"] == record["trained_seed"] and
            info["training_baseline"] == ("SAC" if role == "sac" else "ARBoids") and integer(info["sac_updates"], 1), "evaluation checkpoint metadata disagrees with actual main training identity")


def _mapping(value):
    require(isinstance(value, dict) and isinstance(value.get("__mapping__"), list), "snapshot is not an encoded mapping")
    return {key: item for key, item in value["__mapping__"] if isinstance(key, str)}


def _snapshot_array(value):
    require(isinstance(value, dict) and value.get("__array__") is True, "snapshot field is not an encoded ndarray")
    result = np.asarray(value["values"], dtype=value["dtype"]).reshape(value["shape"])
    require(result.dtype.kind in "fbiu" and np.isfinite(result).all(), "nonfinite physical snapshot field")
    return result


def audit_ch5_record(record, root, reader, label):
    validate_efficacy_record(record)
    future = reader.npz(root, record["trajectory"], label)
    warmup = reader.npz(root, record["warmup_trajectory"], label)
    check_physical_arrays(future)
    check_physical_arrays(warmup)
    require(reader.files[label, record["trajectory"]]["sha256"] == record["trajectory_sha256"] and
            reader.files[label, record["warmup_trajectory"]]["sha256"] == record["warmup_trajectory_sha256"], "Ch5 trajectory byte hash mismatch")
    snapshot = reader.json(root, record["snapshot"], label)
    require(snapshot.get("schema") == "usv-exact-snapshot-v1", "missing exact physical snapshot")
    require(hashlib.sha256(canonical_json(snapshot["snapshot"])).hexdigest() == record["state_hash_before"] == record["state_hash_after"], "Ch5 state identity differs from the actual encoded snapshot")
    require(hashlib.sha256(canonical_json(snapshot["scene"])).hexdigest() == record["configured_scene_sha256"], "configured scenario identity differs from snapshot scene")
    payload = _mapping(_mapping(snapshot["snapshot"])["payload"])
    start = record["snapshot_time_s"]
    require(close(warmup["time"][0], 0.) and close(warmup["time"][-1], start) and close(future["time"][0], start) and close(payload["time"], start), "warmup, snapshot and candidate dispatch use different physical clocks")
    for key in ("state", "target_pos", "target_vel"):
        require(np.array_equal(warmup[key][-1], future[key][0]) and np.array_equal(_snapshot_array(payload[key]), future[key][0]), "dispatch changed physical state: " + key)
    before, after = warmup["assignments"][-1], future["assignments"][0]
    require(np.array_equal(_snapshot_array(payload["assignments"]), before), "snapshot crew differs from actual warmup crew")
    target = record["target_id"]
    require(integer(target) and target < future["target_pos"].shape[1], "invalid task identity")
    previous = set(np.flatnonzero(before == target).tolist())
    current = set(np.flatnonzero(after == target).tolist())
    added = current - previous
    dispatch_events=reader.jsonl(root,record['events'],label)
    require(reader.files[label,record['events']]['sha256']==record['events_sha256'], 'Ch5 actual event log hash mismatch')
    require(len(dispatch_events)==int(bool(added)), 'Ch5 event count differs from actual membership addition')
    if added:
        event=dispatch_events[0]
        require(event['kind']=='task_reinforced' and close(event['time'],start) and set(event['members'])==added and
                set(event['members_before'])==previous and set(event['members_after'])==current,
                'Ch5 reinforcement event differs from actual warmup/future membership')
    require(previous <= current and len(previous) >= 3 and len(current) <= 6, "Ch5 reinforcement withdrew existing members or violated cardinality")
    require(set(record["member_ids_before"]) == previous and set(record["members"]) == current and set(record["added_member_ids"]) == added and
            record["members_before"] == len(previous) and record["members_after"] == len(current), "Ch5 membership labels disagree with the warmup-to-future assignment difference")
    require(len(record["member_ids_before"]) == len(previous) and len(record["members"]) == len(current) and len(record["added_member_ids"]) == len(added), "duplicate membership labels")
    expected_after = before.copy()
    for member in added:
        require(before[member] == -1 and warmup["status"][-1, member] == "IDLE", "reinforcement did not come from an actually idle vessel")
        expected_after[member] = target
    require(np.array_equal(after, expected_after), "unrelated assignment changed at Ch5 dispatch")
    require(np.all(warmup["assignments"] == before) and np.all(future["assignments"][:-1] == after),
            "Ch5 warmup or fixed-candidate future contains an unlogged membership change")
    expected_final = after.copy()
    if record["target_confirmed"]:
        expected_final[expected_final == target] = -1
    require(np.array_equal(future["assignments"][-1], expected_final), "Ch5 final membership change is not the confirmed synchronous release")
    require(record["midtask_reinforcement"] == bool(added and start > 0) and (not added or (start > 0 and len(warmup["time"]) >= 2)), "reinforcement label lacks a real pre-dispatch physical history")
    require(len(future["time"]) >= 2 and close(record["future_elapsed_s"], future["time"][-1] - start), "remaining duration differs from actual future physical interval")
    config = _mapping(payload["config"])
    require(record["physics_steps"] == integration_steps(future["time"], config["dt_sim"]), "Ch5 physical-step count disagrees with the trajectory integration grid")
    require(np.array_equal(record["final_state"], future["state"][-1]) and np.array_equal(record["final_target_pos"], future["target_pos"][-1]), "Ch5 final state label differs from the actual future trajectory")
    require(np.all(np.diff(future["time"]) <= config["dt_control"] + TOL) and
            np.all(np.diff(warmup["time"]) <= config["dt_control"] + TOL), "Ch5 trajectory skips control-time intervals")
    require(close(record["hold_fraction"], warmup["hold"][-1, target] / record["hold_required_s"]) and
            close(record["task_features"]["hold_s"], future["hold"][0, target]) and
            close(record["task_features"]["max_gap_rad"], future["gaps"][0, target]), "Ch5 claimed holding phase or coverage differs from the actual measured stage")
    require(record["actual_sampling_stage"] == ("holding" if warmup["hold"][-1, target] > 0 else "approaching"), "Ch5 stage label is not the observed stage")
    require(set(feature["id"] for feature in record["member_features"]) == current and len(record["member_features"]) == len(current), "Ch5 variable-size member features do not cover actual members")
    for feature in record["member_features"]:
        member = feature["id"]
        require(close(feature["relative_position"], future["state"][0, member, :2] - future["target_pos"][0, target]) and
                close(feature["body_velocity"], future["state"][0, member, 3:]) and feature["status"] == future["status"][0, member], "Ch5 member features differ from the actual candidate initial state")
    spec = snapshot["scene"]["targets"][target]
    require(record["target_spec"] == spec and record["difficulty"] == spec["difficulty"] and
            close(record["task_features"]["remaining_deadline_s"], max(0., spec["deadline"] - start)), "Ch5 task/difficulty/deadline features differ from actual scene")
    final_time = float(future["time"][-1])
    require(close(record['future_horizon_s'],spec['deadline']-start) and close(record['source_deadline_s'],spec['deadline']) and config['horizon']>=spec['deadline']-TOL,
            'Ch5 natural task deadline was replaced by an artificial label window')
    require(final_time <= spec['deadline'] + TOL, 'Ch5 overran its natural physical deadline')
    status = record["label_status"]
    if record["target_confirmed"]:
        require(close(record["actual_confirmation_time_s"], final_time) and close(record["remaining_confirmation_time_s"], final_time - start) and
                close(future["hold"][-1, target], record["hold_required_s"]) and np.all(future["assignments"][-1] != target), "Ch5 positive label lacks a held and synchronously released final crew")
    else:
        require(record["actual_confirmation_time_s"] is None and record["remaining_confirmation_time_s"] is None, "unconfirmed Ch5 time must be null, not an imputed successful duration")
    if status == "deadline_failure":
        require(final_time >= spec["deadline"] - TOL, "deadline failure is actually an earlier label-window censor")
    return bool(record["midtask_reinforcement"]), status


def accumulate_target_speed_ranges(rows, record, arrays):
    """Describe already-validated control frames, without adding acceptance gates."""
    group = record.get("group")
    group = group if isinstance(group, str) and group else "missing"
    speed = np.linalg.norm(arrays["target_vel"], axis=-1)
    unconfirmed = ~arrays["confirmed"]
    labels = record.get("target_difficulties")
    labels_available = (isinstance(labels, list) and len(labels) == speed.shape[1]
                        and all(isinstance(value, str) and value in {"low", "medium", "high"}
                                for value in labels))
    for subset in ("all", "high"):
        row = rows.setdefault((group, subset), {
            "group": group, "subset": subset, "contributing_episodes": 0,
            "unconfirmed_target_control_frames": 0, "speed_min_mps": None, "speed_max_mps": None,
            "missing_or_invalid_target_difficulties_episodes": 0,
        })
        if subset == "high" and not labels_available:
            row["missing_or_invalid_target_difficulties_episodes"] += 1
            continue
        mask = unconfirmed if subset == "all" else unconfirmed & (np.asarray(labels) == "high")[None, :]
        values = speed[mask]
        if not values.size:
            continue
        row["contributing_episodes"] += 1
        row["unconfirmed_target_control_frames"] += int(values.size)
        minimum, maximum = float(values.min()), float(values.max())
        row["speed_min_mps"] = minimum if row["speed_min_mps"] is None else min(row["speed_min_mps"], minimum)
        row["speed_max_mps"] = maximum if row["speed_max_mps"] is None else max(row["speed_max_mps"], maximum)


def target_speed_observations(rows):
    return {
        "source": "raw NPZ target_vel and confirmed, after physical trajectory validation",
        "pooling": "group x subset(all/high), pooling supplied methods and training seeds",
        "frame_definition": "saved control-state frames including t=0; count one target-frame only while confirmed is false",
        "high_definition": "explicit per-target target_difficulties == high; missing or invalid label lists excluded from high without inference",
        "interpretation": "recorded speed range, not continuous-time extrema; correlated frames are not independent tasks; descriptive only, not an acceptance gate",
        "rows": sorted(rows.values(), key=lambda row: (row["group"], row["subset"])),
    }


def audit_release_evidence(evaluation_dirs, training_dirs, ch5_dir):
    """Return five fail-closed sections; inputs are never modified or simulated."""
    parts = {name: section() for name in SECTION_NAMES}
    reader = EvidenceReader()
    registry = training_registry(training_dirs, reader, parts["provenance"])
    modes = set()
    target_speed_rows = {}
    for index, directory in enumerate(evaluation_dirs):
        root, label = Path(directory), f"evaluation_{index}"
        manifest = checked(parts["provenance"], label, lambda: reader.json(root, "evaluation_manifest.json", label))
        if manifest is None:
            continue
        records = sorted((root / "episodes").rglob("*.json"))
        if not records:
            error(parts["provenance"], label, "no actual episode records")
        for path in records:
            relative = path.relative_to(root).as_posix()
            context = label + "/" + relative
            record = checked(parts["provenance"], context, lambda: reader.json(root, relative, label))
            if record is None:
                continue
            modes.add(record.get("mode"))
            count(parts["provenance"], "episode_records")
            checked(parts["provenance"], context, lambda: audit_episode_provenance(record, manifest, registry))
            arrays = checked(parts["trajectories"], context, lambda: reader.npz(root, record["trajectory"], label))
            if arrays is None:
                error(parts["fusion"], context, "missing readable raw physical weights and actions")
                error(parts["reinforcement"], context, "missing readable raw assignment history")
                continue
            physical = checked(parts["trajectories"], context, lambda: audit_trajectory(record, arrays, require_physical_evidence=True))
            count(parts["trajectories"], "episode_npz_files")
            if physical is None:
                error(parts["fusion"], context, "invalid physical trajectory prevents weight reconciliation")
                error(parts["reinforcement"], context, "invalid physical trajectory prevents event reconciliation")
                continue
            count(parts["trajectories"], "physical_control_intervals", physical)
            count(parts["trajectories"], "direct_physical_evidence_episodes")
            count(parts["trajectories"], "direct_geometric_hold_resets", sum(record["hold_reset_counts"]))
            count(parts["trajectories"], "direct_terminal_collisions", int(record["terminal_collision"] is not None))
            accumulate_target_speed_ranges(target_speed_rows, record, arrays)
            events = checked(parts["reinforcement"], context, lambda: reader.jsonl(root, record["events"], label))
            reconstruction = checked(parts["reinforcement"], context, lambda: audit_events(record, arrays, events)) if events is not None else None
            if reconstruction is None:
                error(parts["fusion"], context, "missing validated action-time crew history")
                continue
            post, additions = reconstruction
            count(parts["reinforcement"], "episode_event_logs")
            count(parts["reinforcement"], "actual_reinforcement_events", additions)
            stats = checked(parts["fusion"], context, lambda: audit_fusion(record, arrays, post))
            if stats is not None:
                count(parts["fusion"], "audited_episodes")
                count(parts["fusion"], "actual_active_weight_samples", stats[0])
                count(parts["fusion"], "actual_filtered_vessel_actions", stats[1])
                count(parts["fusion"], "common_idle_vessel_actions", record['idle_override_vessel_steps'])
    if modes != {"single", "multi"}:
        error(parts["provenance"], "evaluation_modes", "both actual single- and multi-target evidence are required")
    for name, key in (("fusion", "audited_episodes"), ("trajectories", "episode_npz_files"), ("reinforcement", "episode_event_logs")):
        if not parts[name]["counts"].get(key):
            error(parts[name], "evaluation_inputs", "no successfully inspected physical evidence")
    ch5 = parts["ch5"]
    if ch5_dir is None:
        error(ch5, "ch5", "missing actual Ch5 dataset directory")
    else:
        root, label = Path(ch5_dir), "ch5"
        manifest = checked(ch5, label, lambda: reader.json(root, "manifest.json", label))
        rows = checked(ch5, label, lambda: reader.jsonl(root, "dataset.jsonl", label))
        if not rows or manifest is None:
            error(ch5, label, "missing actual Ch5 labels or collection identity")
        else:
            definition = manifest.get("definition", {})
            expected_hash = hashlib.sha256(canonical_json(definition)).hexdigest()
            if manifest.get("fingerprint") != expected_hash:
                error(ch5, label, "collection definition fingerprint is inconsistent")
            fusion_hashes = {digest for (role, _), digest in registry.items() if role == "fusion"}
            for row in rows:
                context = "ch5/" + str(row.get("state_id", "missing"))
                count(ch5, "rows")
                def inspect_row():
                    validate_execution_policy(row,definition)
                    require(row.get("run_fingerprint") == expected_hash, "Ch5 row belongs to a different collection definition")
                    require(row.get("baseline") == "ARBoids" and row.get("checkpoint_sha256") in fusion_hashes and row["checkpoint_sha256"] == definition["checkpoint_sha256"], "Ch5 was not generated by a frozen main fusion controller")
                    return audit_ch5_record(row, root, reader, label)
                result = checked(ch5, context, inspect_row)
                if result is not None:
                    reinforced, status = result
                    count(ch5, "audited_rows")
                    count(ch5, "actual_midtask_reinforcement_rows", int(reinforced))
                    count(ch5, status)
    receipts = sorted(reader.files.values(), key=lambda row: (row["input"], row["path"]))
    return {"schema": SCHEMA, "audited_at_utc": datetime.now(timezone.utc).isoformat(),
            "passed": all(part["passed"] for part in parts.values()), "sections": parts,
            "inspected_files": len(receipts), "inspected_files_sha256": hashlib.sha256(canonical_json(receipts)).hexdigest(),
            "scope": "read-only recorded-evidence reconciliation; not a fresh simulation or a statistical performance gate",
            "completion_time_sentinels": "NaN only for unconfirmed NPZ completion_times; null for unconfirmed JSON times",
            "physical_terminal_evidence": {"required_for_release": True,
                "source": "World.last_collision and World.hold_resets copied directly by evaluator",
                "trajectory_sampling": "control frames; not all physics substeps",
                "collision_time": "right endpoint of the physical integration substep detecting the swept collision, not interpolated first contact",
                "hold_reset_counts": "geometric hold interruptions; terminal collision hold clearing is separate",
                "full_substep_trajectory": False},
            "observed_target_speeds": target_speed_observations(target_speed_rows),
            "auditor_sha256": file_sha256(Path(__file__))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, action="append", required=True)
    parser.add_argument("--training", type=Path, action="append", required=True)
    parser.add_argument("--ch5", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New audit JSON, outside all input directories")
    args = parser.parse_args(argv)
    output = args.out.resolve()
    for root in [*args.evaluation, *args.training, args.ch5]:
        require(Path(root).resolve() not in output.parents, "audit output may not modify an input directory")
    require(not output.exists(), "audit output already exists; never overwrite prior evidence")
    result = audit_release_evidence(args.evaluation, args.training, args.ch5)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(canonical_json(result))
    print(json.dumps({"passed": result["passed"], "sections": {name: {"passed": part["passed"], "error_count": part["error_count"], "counts": part["counts"]} for name, part in result["sections"].items()}}))
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
