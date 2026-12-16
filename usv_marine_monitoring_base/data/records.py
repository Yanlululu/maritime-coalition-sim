"""Lossless snapshots and atomic records; no synthetic outcome generation."""
from __future__ import annotations

import dataclasses
import hashlib
import importlib
import json
import math
import os
from pathlib import Path

import numpy as np


TERMINAL_REASONS = ("safe_success", "intra_collision", "inter_collision", "target_collision", "timeout")


def json_value(value):
    """Convert measured records to JSON and reject nonfinite numeric labels."""
    if dataclasses.is_dataclass(value):
        return json_value(dataclasses.asdict(value))
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("measured records cannot contain NaN/Infinity; use null for censored times")
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"unsupported record type: {type(value).__name__}")


def canonical_json(value):
    return (json.dumps(json_value(value), ensure_ascii=False, sort_keys=True,
                       allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1 << 20), b""):
            digest.update(part)
    return digest.hexdigest()


def implementation_fingerprint(root):
    """Identify the physics/control code used by a data or evaluation run."""
    root = Path(root)
    files = {str(path.relative_to(root)).replace("\\", "/"): file_sha256(path)
             for folder in ("env", "control", "scheduling", "data")
             for path in sorted((root / folder).glob("*.py"))}
    for relative in ("evaluate_foundation.py", "scripts/collect_ch4_rollout_data.py", "scripts/collect_ch5_efficacy_data.py"):
        path = root / relative
        if path.exists():
            files[relative] = file_sha256(path)
    return {"sha256": hashlib.sha256(canonical_json(files)).hexdigest(), "files": files}


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_bytes(canonical_json(value))
    os.replace(temporary, path)


def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def encode_snapshot(value):
    """Preserve ndarray dtype/shape and nonfinite *state sentinels* losslessly.

    State sentinels (e.g. an unconfirmed completion time) are tagged, never
    confused with measured finite training labels. No pickle is necessary.
    """
    if isinstance(value, np.ndarray):
        return {"__array__": True, "dtype": value.dtype.str, "shape": list(value.shape),
                "values": encode_snapshot(value.tolist())}
    if isinstance(value, np.generic):
        return encode_snapshot(value.item())
    if isinstance(value, np.random.Generator):
        return {"__generator__": type(value.bit_generator).__name__,
                "state": encode_snapshot(value.bit_generator.state)}
    if dataclasses.is_dataclass(value):
        return {"__dataclass__": f"{type(value).__module__}:{type(value).__qualname__}",
                "fields": encode_snapshot({f.name: getattr(value, f.name) for f in dataclasses.fields(value)})}
    if hasattr(value, "__dict__") and type(value).__module__.startswith(("env.", "control.", "scheduling.")):
        return {"__project_object__": f"{type(value).__module__}:{type(value).__qualname__}",
                "attributes": encode_snapshot(value.__dict__)}
    if isinstance(value, dict):
        return {"__mapping__": [[encode_snapshot(k), encode_snapshot(v)] for k, v in value.items()]}
    if isinstance(value, tuple):
        return {"__tuple__": [encode_snapshot(v) for v in value]}
    if isinstance(value, list):
        return [encode_snapshot(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return {"__float__": "nan" if math.isnan(value) else "inf" if value > 0 else "-inf"}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"unsupported exact snapshot type: {type(value).__name__}")


def decode_snapshot(value):
    if isinstance(value, list):
        return [decode_snapshot(v) for v in value]
    if not isinstance(value, dict):
        return value
    if "__array__" in value:
        return np.asarray(decode_snapshot(value["values"]), dtype=value["dtype"]).reshape(value["shape"])
    if "__mapping__" in value:
        return {decode_snapshot(k): decode_snapshot(v) for k, v in value["__mapping__"]}
    if "__tuple__" in value:
        return tuple(decode_snapshot(v) for v in value["__tuple__"])
    if "__float__" in value:
        return float(value["__float__"])
    if "__generator__" in value:
        bit_generator = getattr(np.random, value["__generator__"])()
        bit_generator.state = decode_snapshot(value["state"])
        return np.random.Generator(bit_generator)
    if "__dataclass__" in value:
        module, qualified = value["__dataclass__"].split(":", 1)
        # Snapshot files are project-generated artifacts, not an arbitrary
        # object-loading service. Limit reconstruction to project classes.
        if not module.startswith(("env.", "control.", "scheduling.")):
            raise ValueError("snapshot dataclass is outside this project")
        cls = importlib.import_module(module)
        for name in qualified.split("."):
            cls = getattr(cls, name)
        return cls(**decode_snapshot(value["fields"]))
    if "__project_object__" in value:
        module, qualified = value["__project_object__"].split(":", 1)
        if not module.startswith(("env.", "control.", "scheduling.")):
            raise ValueError("snapshot object is outside this project")
        cls = importlib.import_module(module)
        for name in qualified.split("."):
            cls = getattr(cls, name)
        instance = cls.__new__(cls)
        instance.__dict__.update(decode_snapshot(value["attributes"]))
        return instance
    return {k: decode_snapshot(v) for k, v in value.items()}


def snapshot_hash(state):
    return hashlib.sha256(canonical_json(encode_snapshot(state))).hexdigest()


def validate_execution_policy(record, definition=None):
    """Bind actual data to the common untrained IDLE execution layer."""
    from scheduling.execution import EXECUTION_POLICY_VERSION
    value = record.get('execution_policy')
    if value != EXECUTION_POLICY_VERSION or (definition is not None and definition.get('execution_policy') != value):
        raise ValueError('Missing, outdated or inconsistent common IDLE execution policy identity')
    return value


def validate_cost_record(record):
    json_value(record)
    validate_execution_policy(record)
    if record.get("schema") != "usv-ch4-rollout-v1":
        raise ValueError("unexpected Ch4 schema")
    if record.get("foundation_version") != "v1.2-foundation":
        raise ValueError("v1.2 requires newly acquired, version-bound Ch4 evidence")
    m = int(record["m"])
    if not 3 <= m <= 6 or sorted(record["pi"]) != list(range(m)):
        raise ValueError("pi must be a permutation of m coalition slots")
    weights = np.asarray(record["lambdas"], dtype=float)
    if weights.shape != (m,) or np.any((weights < 0) | (weights > 1)) or not np.isfinite(weights).all():
        raise ValueError("lambda values must be finite in [0,1]")
    if not np.isfinite(record["J"]) or record["J"] < 0 or record["physics_steps"] < 1:
        raise ValueError("J must come from a nonempty finite physical rollout")
    if record["state_hash_before"] != record["state_hash_after"]:
        raise ValueError("candidate rollout failed exact state restoration")
    if len(record["state_hash_before"]) != 64:
        raise ValueError("expected SHA256 state identity")
    if (not isinstance(record.get("candidate_plan"), str) or
            not record["candidate_plan"].startswith("plans/state-") or
            len(record.get("candidate_plan_sha256", "")) != 64):
        raise ValueError("Ch4 labels require their immutable pre-rollout candidate-plan identity")
    validate_role_mapping(record["role_mapping"], record["pi"], record["lambdas"])
    external = record["external_context"]
    groups = external["active_external_coalitions"]
    ids = [i for group in groups for i in group["member_ids"]]
    distance = external["minimum_main_external_distance_m"]
    if (external["nearby_threshold_m"] != 40. or any(not 3 <= len(group["member_ids"]) <= 6 for group in groups) or
            len(ids) != len(set(ids)) or set(ids) != set(external["external_member_ids"]) or
            set(ids) & set(record["role_mapping"]["member_ids"])):
        raise ValueError("invalid active external-coalition evidence")
    if distance is not None and (not np.isfinite(distance) or distance < 0):
        raise ValueError("invalid measured external-boat distance")
    if external["nearby_active_external_coalition"] != bool(ids and distance is not None and distance <= 40.):
        raise ValueError("nearby context must be measured from an active external coalition within 40 m")
    return record


def validate_role_mapping(mapping, pi=None, lambdas=None):
    members = mapping["member_ids"]
    permutation = mapping["pi"]
    m = len(members)
    if not 3 <= m <= 6 or len(set(members)) != m or sorted(permutation) != list(range(m)):
        raise ValueError("invalid member-to-role bijection")
    inverse = np.argsort(permutation).tolist()
    if (mapping["role_to_member_index"] != inverse or
            mapping["role_to_member_id"] != [members[index] for index in inverse] or
            (pi is not None and list(pi) != permutation)):
        raise ValueError("role/member inverse maps disagree")
    values = mapping["lambdas_member"]
    if lambdas is not None and values != list(lambdas):
        raise ValueError("rollout lambda must remain in actual member order")
    if values is None:
        if mapping["lambdas_role"] is not None:
            raise ValueError("adaptive lambda configuration has no fixed role values")
    elif (len(values) != m or not np.isfinite(values).all() or any(not 0 <= value <= 1 for value in values) or
          mapping["lambdas_role"] != [values[index] for index in inverse]):
        raise ValueError("role-aligned lambda is not the exact member-order permutation")


def validate_efficacy_record(record):
    json_value(record)
    validate_execution_policy(record)
    if record.get("schema") != "usv-ch5-efficacy-v1":
        raise ValueError("unexpected Ch5 schema")
    from .acquisition import NATURAL_PROTOCOL, validate_sampling_weight
    if record.get("foundation_version") != "v1.2-foundation" or record.get("sampling_protocol") != NATURAL_PROTOCOL:
        raise ValueError("v1.2 accepts only the natural-landmark protocol, never pressure/deadline overrides")
    validate_sampling_weight(record)
    if any(key not in record for key in ('reference_joint_probability','proposal_joint_probability')):
        raise ValueError('Natural records must explicitly retain both joint sampling probabilities')
    validate_role_mapping(record["role_mapping"])
    if (record.get("right_censored") is not False or record.get("label_status") not in {"safe_confirmation", "observed_collision", "deadline_failure"} or
            record.get("source_deadline_s") != record.get("target_spec", {}).get("deadline") or
            record.get("terminal_before_requested_phase") is not None or
            record.get("natural_distribution_calibration_eligible") is not True):
        raise ValueError("natural labels must retain the unchanged source deadline, with no window censor or terminal rewind")
    if not 3 <= record["members_after"] <= 6 or record["members_before"] > record["members_after"]:
        raise ValueError("invalid coalition cardinality")
    if not 0 <= record["hold_fraction"] <= 1 or record["future_elapsed_s"] < 0:
        raise ValueError("invalid holding phase or elapsed label")
    if record["target_confirmed"] != (record["remaining_confirmation_time_s"] is not None):
        raise ValueError("confirmation time must be null exactly when no confirmation was observed")
    if record["remaining_confirmation_time_s"] is not None and record["remaining_confirmation_time_s"] < 0:
        raise ValueError("negative measured confirmation time")
    if record["physics_steps"] < 1 or record["state_hash_before"] != record["state_hash_after"]:
        raise ValueError("physical future label or state restoration missing")
    if "added_member_ids" in record:
        added = record["added_member_ids"]
        if len(set(added)) != len(added) or record["members_before"] + len(added) != record["members_after"]:
            raise ValueError("reinforcement IDs disagree with coalition size")
        if record["midtask_reinforcement"] != bool(added and record["snapshot_time_s"] > 0):
            raise ValueError("a t=0 allocation cannot count as midtask reinforcement")
    if record.get("safe_target_confirmation", False) != bool(record["target_confirmed"] and not record.get("collision", False)):
        raise ValueError("safe confirmation disagrees with physical terminal label")
    if record['censored'] is not False or record.get('confirmation_time_observed') != record['target_confirmed']:
        raise ValueError('Natural terminal labels are fully observed; missing successful time is not window censoring')
    if "label_status" in record:
        status = record["label_status"]
        right_censored = status in {"episode_horizon_censored", "label_horizon_censored"}
        observed_failure = status in {"observed_collision", "deadline_failure"}
        if status not in {"safe_confirmation", "observed_collision", "deadline_failure", "episode_horizon_censored", "label_horizon_censored"}:
            raise ValueError("unknown efficacy label status")
        if record["right_censored"] != right_censored or record["observed_task_failure"] != observed_failure:
            raise ValueError("right censoring and observed failure must be distinguished")
        if (status == "safe_confirmation") != record["safe_target_confirmation"]:
            raise ValueError("efficacy label status disagrees with safe outcome")
        if status == "label_horizon_censored" and (record["stopped_on"] != "label_horizon" or record["future_reason"] != "running"):
            raise ValueError("a label-window truncation is not a terminal deadline failure")
        if status in {"deadline_failure", "episode_horizon_censored"} and record["future_reason"] != "timeout":
            raise ValueError("deadline/episode horizon status requires physical timeout")
        if status == "observed_collision" and not record["collision"]:
            raise ValueError("collision label lacks actual collision")
    members = record["member_features"]
    task = record["task_features"]
    if len(members) != record["members_after"] or task["members_count"] != len(members):
        raise ValueError("variable-length member features disagree with coalition size")
    if len({member["id"] for member in members}) != len(members):
        raise ValueError("duplicate member feature IDs")
    for member in members:
        for name, width in (("relative_position", 2), ("relative_heading_sincos", 2),
                            ("body_velocity", 3), ("relative_ground_velocity", 2)):
            values = np.asarray(member[name], dtype=float)
            if values.shape != (width,) or not np.isfinite(values).all():
                raise ValueError(f"invalid member feature: {name}")
        orientation = np.asarray(member["relative_heading_sincos"])
        if np.max(np.abs(orientation)) > 1 + 1e-8 or not np.isclose(orientation @ orientation, 1, atol=1e-7):
            raise ValueError("relative heading must be a valid sine/cosine pair")
        if member["effective"] != (member["status"] == "ENGAGED"):
            raise ValueError("engagement flag disagrees with real post-dispatch status")
        if member["in_reinforcement_approach"] and member["status"] != "APPROACHING":
            raise ValueError("an engaged reinforcement cannot still be marked as approaching")
    if not 0 <= task["max_gap_rad"] <= 2 * math.pi + 1e-8:
        raise ValueError("invalid maximum angular gap feature")
    if not 0 <= task["hold_s"] <= task["hold_required_s"] or task["hold_required_s"] <= 0:
        raise ValueError("invalid holding feature")
    if task["remaining_deadline_s"] < 0 or task["remaining_episode_s"] < 0:
        raise ValueError("negative remaining-time feature")
    if task["effective_count"] != sum(member["effective"] for member in members):
        raise ValueError("effective member count disagrees with member features")
    if task["mode"] != record["target_mode"]:
        raise ValueError("target mode feature disagrees with sample metadata")
    for name in ("max_speed", "max_turn_rate", "agility", "rho_target"):
        if task[name] <= 0:
            raise ValueError(f"target feature must be positive: {name}")
    return record
