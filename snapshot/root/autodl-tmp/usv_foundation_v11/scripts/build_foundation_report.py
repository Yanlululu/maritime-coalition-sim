"""Build a foundation report from measured artifacts; absent evidence never passes.

The report is descriptive. This program neither trains a model nor executes an
evaluation, smoke test, or pytest. Every external check needs its real log and
exit status. Use --fail-on-incomplete when a release job must enforce all gates.
"""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SINGLE_METHODS = ("Boids", "SAC", "ARBoids", "ArrivalCost+Fusion")
MULTI_METHODS = ("NearestDistance", "Fixed3Parallel", "NoReinforcement", "GenericALNS")
SINGLE_GROUPS = ("3_1", "4_1", "5_1", "6_1")
MULTI_GROUPS = ("6_3", "9_4")
REASONS = ("safe_success", "intra_collision", "inter_collision", "target_collision", "timeout")
FOSSEN_URL = "https://www.fossen.biz/html/marineCraftModel.html"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_jsonl(path):
    rows = []
    if not Path(path).is_file():
        return rows
    for number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: invalid JSON: {exc}") from exc
    return rows


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def gate(status, details, *, mandatory=True, **evidence):
    return {"status": status, "mandatory": mandatory, "details": details, **evidence}


def evidence_status(errors, present):
    return "FAIL" if errors else "PASS" if present else "MISSING"


def apply_release_audit(gates, audit):
    """Strengthen existing decisions; an audit can never erase a failed gate."""
    sections = audit.get("sections", {})
    dependencies = {
        "fusion": ("fusion_weight_non_collapse",),
        "provenance": ("evaluation_provenance", "empirical_training_plateau", "shared_multi_controller"),
        "trajectories": ("evaluation_records", "physical_holding_duration"),
        "reinforcement": ("multi_target_3seed_and_reinforcement_activity",),
        "ch5": ("ch5_schema_and_real_labels", "data_volume_and_informativeness"),
    }
    audit_statuses = []
    for name, dependent_gates in dependencies.items():
        section = sections.get(name, {})
        status = "PASS" if section.get("passed") is True else "FAIL" if section.get("passed") is False else "MISSING"
        audit_statuses.append(status)
        for gate_name in dependent_gates:
            existing = gates[gate_name]
            old_status = existing["status"]
            existing["status"] = ("FAIL" if "FAIL" in (old_status, status) else
                                  "MISSING" if "MISSING" in (old_status, status) else "PASS")
            existing["release_audit"] = {"section": name, "status": status,
                                         "report": "release_evidence_audit.json"}
    status = ("FAIL" if "FAIL" in audit_statuses or audit.get("passed") is False else
              "MISSING" if "MISSING" in audit_statuses or audit.get("passed") is not True else "PASS")
    gates["release_evidence_integrity"] = gate(status,
        "Read-only verification of every measured trajectory, physical clock, learned-controller identity, safety call and reinforcement transition.",
        report="release_evidence_audit.json", sections=sections)


def coincident_multi_methods(records):
    """Disclose identical paired outcomes even for baselines outside a hard gate."""
    cells = defaultdict(dict)
    for row in records:
        if row.get("mode") == "multi":
            cells[row["group"], row["method"]][row["trained_seed"], row["scene_seed"]] = row
    coincident = []
    for group in MULTI_GROUPS:
        for index, first in enumerate(MULTI_METHODS):
            for second in MULTI_METHODS[index + 1:]:
                a, b = cells[group, first], cells[group, second]
                if a and a.keys() == b.keys() and all(
                    a[key]["reason"] == b[key]["reason"] and
                    abs(a[key]["elapsed_s"] - b[key]["elapsed_s"]) <= 1e-9 for key in a):
                    coincident.append({"group": group, "methods": [first, second], "paired_episodes": len(a)})
    return coincident


def resolve_record_path(root, relative):
    path = Path(relative)
    return path if path.is_absolute() else Path(root) / path


def load_dataset(dataset, inputs):
    path = Path(dataset) / "manifest.json"
    if not path.is_file():
        return {}, [f"Missing frozen dataset manifest: {path}"], None
    inputs.add(path.resolve())
    manifest = read_json(path)
    expected, errors = {}, []
    for group in manifest.get("groups", []):
        name = str(group["group"])
        scenes = group.get("scenes", [])
        expected[name] = {row["sha256"] for row in scenes}
        if len(scenes) != 100 or len(expected[name]) != 100:
            errors.append(f"{name}: frozen group must have 100 distinct scene hashes")
    if set(SINGLE_GROUPS + MULTI_GROUPS) - set(expected):
        errors.append("The frozen manifest does not contain all six required groups")
    return expected, errors, sha256(path)


def load_evaluations(directories, inputs):
    records, errors, manifests = [], [], []
    for directory in dict.fromkeys(Path(x).resolve() for x in directories):
        manifest_path = directory / "evaluation_manifest.json"
        if not manifest_path.is_file():
            errors.append(f"Missing evaluation manifest: {manifest_path}")
            continue
        inputs.add(manifest_path)
        manifest = read_json(manifest_path)
        manifests.append({"root": str(directory), **manifest})
        for path in sorted((directory / "episodes").rglob("*.json")):
            record = read_json(path)
            if record.get("schema") != "usv-foundation-evaluation-v1":
                errors.append(f"Unexpected episode schema: {path}")
                continue
            inputs.add(path.resolve())
            record.update(_root=str(directory), _path=str(path), _manifest=manifest)
            records.append(record)
    return records, errors, manifests


def inspect_evaluations(records, manifests, expected, dataset_digest, load_errors, inputs):
    errors, category_errors, hold_errors, provenance_errors, duplicates = list(load_errors), [], [], [], []
    confirmations = 0
    seen = set()
    checkpoints = {}
    checked_checkpoint_files = {}
    for record in records:
        label = record.get("_path", "episode")
        reason = record.get("reason")
        if reason not in REASONS:
            category_errors.append(f"{label}: unknown terminal reason {reason!r}")
        count = record.get("confirmed_count", -1)
        n_targets = record.get("n_targets", -1)
        if record.get("safe_success") != (reason == "safe_success") or (reason == "safe_success") != (count == n_targets):
            category_errors.append(f"{label}: reason/success/confirmation count disagree")
        if record.get("complete") is not True or record.get("physics_steps", 0) <= 0 or not finite(record.get("elapsed_s")) or record["elapsed_s"] <= 0:
            errors.append(f"{label}: lacks a completed positive-length physical rollout")
        times = record.get("completion_times", [])
        checks = record.get("confirmation_checks", [])
        observed = {i for i, value in enumerate(times) if value is not None}
        if len(times) != n_targets or len(observed) != count or len(checks) != count:
            hold_errors.append(f"{label}: missing per-target completion evidence")
        checked_ids = set()
        for check in checks:
            tid = check.get("target_id")
            start, when, required = (check.get(k) for k in ("started_at", "actual_completion_time", "hold_required"))
            if not all(finite(x) for x in (start, when, required)) or required <= 0 or when <= required or when - start < required - 1e-7:
                hold_errors.append(f"{label}: confirmation violates the physical holding duration")
            elif tid not in observed or tid in checked_ids or abs(times[tid] - when) > 1e-8 or when > record["elapsed_s"] + 1e-8:
                hold_errors.append(f"{label}: completion timestamps are inconsistent")
            checked_ids.add(tid)
            confirmations += 1
        if checked_ids != observed:
            hold_errors.append(f"{label}: confirmation target IDs do not match completion_times")
        if reason == "safe_success":
            if not finite(record.get("makespan_s")) or abs(record["makespan_s"] - record["elapsed_s"]) > 1e-8:
                errors.append(f"{label}: success makespan is not observed episode time")
        elif record.get("makespan_s") is not None:
            errors.append(f"{label}: failure must have a censored (null) successful makespan")
        group = record.get("group")
        key = (record.get("mode"), group, record.get("method"), record.get("trained_seed"), record.get("scene_sha256"))
        if key in seen:
            duplicates.append(str(key))
        seen.add(key)
        if record.get("scene_sha256") not in expected.get(group, set()):
            provenance_errors.append(f"{label}: scene is absent from the selected frozen group")
        manifest = record["_manifest"]
        definition = manifest.get("definition", {})
        if record.get("run_fingerprint") != manifest.get("fingerprint"):
            provenance_errors.append(f"{label}: evaluation fingerprint mismatch")
        if dataset_digest and definition.get("dataset_manifest_sha256") != dataset_digest:
            provenance_errors.append(f"{label}: frozen dataset manifest hash mismatch")
        for field in ("trajectory", "events"):
            if not record.get(field) or not resolve_record_path(record["_root"], record[field]).is_file():
                errors.append(f"{label}: missing measured {field} artifact")
        learned = record.get("controller_baseline") != "Boids"
        if learned:
            seed = str(record.get("trained_seed"))
            baseline = record.get("controller_baseline")
            info = definition.get("method_checkpoints", {}).get(baseline, {}).get(seed)
            if info is None:
                info = definition.get("checkpoints", {}).get(seed, {})
            digest = record.get("checkpoint_sha256")
            training_baseline = info.get("training_baseline", "ARBoids")
            identity = f"{training_baseline}:{seed}"
            if not digest or info.get("sha256") != digest or info.get("saved_seed") != record.get("trained_seed") or info.get("sac_updates", 0) < 1:
                provenance_errors.append(f"{label}: missing independent trained-checkpoint provenance")
            elif identity in checkpoints and checkpoints[identity] != digest:
                provenance_errors.append(f"Training identity {identity} refers to multiple checkpoints in this report")
            else:
                checkpoints[identity] = digest
            if info.get("path"):
                checkpoint_path = resolve_record_path(record["_root"], info["path"]).resolve()
                if checkpoint_path not in checked_checkpoint_files:
                    checked_checkpoint_files[checkpoint_path] = sha256(checkpoint_path) if checkpoint_path.is_file() else None
                    if checkpoint_path.is_file():
                        inputs.add(checkpoint_path)
                if checked_checkpoint_files[checkpoint_path] != digest:
                    provenance_errors.append(f"{label}: checkpoint file is missing or its content SHA256 differs")
            else:
                provenance_errors.append(f"{label}: missing checkpoint source path")
            claimed_role = record.get("controller_role")
            if claimed_role == "independently_trained_pure_sac" and training_baseline != "SAC":
                provenance_errors.append(f"{label}: independent SAC role has no SAC training provenance")
    if duplicates:
        errors.append(f"Duplicate episode identities: {duplicates[:8]}")
    hashes_by_role = defaultdict(list)
    for identity, digest in checkpoints.items():
        hashes_by_role[identity.split(":", 1)[0]].append(digest)
    if any(len(set(values)) != len(values) for values in hashes_by_role.values()):
        provenance_errors.append("Independent learned seeds within a training role share identical checkpoint hashes")
    cells = defaultdict(list)
    for record in records:
        cells[record.get("mode"), record.get("group"), record.get("method"), record.get("trained_seed")].append(record)
    completeness = {}
    for mode, groups, methods in (("single", SINGLE_GROUPS, SINGLE_METHODS), ("multi", MULTI_GROUPS, MULTI_METHODS)):
        seeds = sorted({r["trained_seed"] for r in records if r.get("mode") == mode})
        missing, bad = [], []
        if len(seeds) < 3:
            missing.append(f"Need at least 3 independent trained seeds; found {seeds}")
        for group in groups:
            for method in methods:
                for seed in seeds:
                    rows = cells[mode, group, method, seed]
                    if not rows:
                        missing.append(f"{group}/{method}/seed-{seed}")
                    elif len(rows) != 100 or {r.get("scene_sha256") for r in rows} != expected.get(group, set()):
                        bad.append(f"{group}/{method}/seed-{seed}: {len(rows)} episodes; require the exact 100 frozen scenes")
        status = "FAIL" if bad else "MISSING" if missing else "PASS"
        completeness[mode] = gate(status, "Every required method and seed uses the same 100 frozen initial scenes.", seeds=seeds, missing=missing, invalid=bad)
    gates = {
        "evaluation_records": gate(evidence_status(errors, records), "Real terminal episode records and evidence files.", errors=errors, episodes=len(records)),
        "categorical_partition": gate(evidence_status(category_errors, records), "The five terminal categories are mutually exclusive and exhaustive.", errors=category_errors),
        "physical_holding_duration": gate(evidence_status(hold_errors, confirmations), "Benchmark initial states are outside the ring; each confirmation is later than T_hold and includes at least T_hold after assignment.", errors=hold_errors, confirmations_checked=confirmations),
        "evaluation_provenance": gate(evidence_status(provenance_errors, records), "Frozen scene identities, evaluation fingerprints and distinct learned checkpoint contents per training role.", errors=provenance_errors, checkpoint_sha256_by_role_seed=checkpoints),
        "single_complete_grid": completeness["single"], "multi_complete_grid": completeness["multi"],
    }
    violations = [r["_path"] for r in records if r.get("constraint_violations") != 0]
    gates["zero_constraint_violations"] = gate(evidence_status(violations, records), "All supplied evaluations must have zero scheduling constraint violations.", invalid_records=violations)
    multi_pair_errors = []
    multi_by_seed = defaultdict(set)
    for r in records:
        if r.get("mode") == "multi":
            calibration = r["_manifest"].get("definition", {}).get("efficacy_calibrations", {}).get(str(r["trained_seed"]), {})
            multi_by_seed[r["trained_seed"]].add((r.get("controller_baseline"), r.get("checkpoint_sha256"), calibration.get("sha256")))
            provenance = calibration.get("provenance", {})
            required_bins = {f"{m}:{tier}" for m in range(3, 7) for tier in ("low", "medium", "high")}
            counts = calibration.get("cell_sample_counts", {})
            if calibration.get("artifact_version") != 2 or calibration.get("method") != "size_motion_beta_shrinkage" or set(counts) != required_bins or any(n < 1 for n in counts.values()):
                multi_pair_errors.append(f"{r['_path']}: missing complete measured size-by-maneuver calibration")
            if not calibration.get("sha256") or r.get("checkpoint_sha256") not in provenance.get("checkpoint_sha256", []) or not provenance.get("splits") or not set(provenance["splits"]) <= {"dev", "development", "validation"}:
                multi_pair_errors.append(f"{r['_path']}: missing compatible dev-only efficacy calibration")
            else:
                calibration_path = Path(calibration.get("path", "__missing__"))
                if not calibration_path.is_file() or sha256(calibration_path) != calibration["sha256"]:
                    multi_pair_errors.append(f"{r['_path']}: missing or damaged efficacy calibration artifact")
                else:
                    inputs.add(calibration_path.resolve())
    for seed, identities in multi_by_seed.items():
        if len(identities) != 1 or next(iter(identities))[0] != "ARBoids":
            multi_pair_errors.append(f"seed-{seed}: scheduler comparisons must share one frozen ARBoids controller and calibration")
    gates["shared_multi_controller"] = gate(evidence_status(multi_pair_errors, multi_by_seed), "Scheduler methods share the same frozen ARBoids controller and compatible dev-only calibration for a seed.", errors=multi_pair_errors)
    return gates, cells


def statistics(values):
    values = [float(value) for value in values if finite(value)]
    return {"mean": float(np.mean(values)) if values else None,
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0 if values else None,
            "median": float(np.median(values)) if values else None}


def summarize_cells(cells):
    rows = []
    for (mode, group, method, seed), episodes in sorted(cells.items()):
        if not episodes:
            continue
        counts = {reason: sum(r.get("reason") == reason for r in episodes) for reason in REASONS}
        n = len(episodes)
        collisions = sum(counts[k] for k in REASONS if k.endswith("collision"))
        rows.append({"mode": mode, "group": group, "method": method, "seed": seed, "episodes": n,
                     **counts, "safe_completion_rate": counts["safe_success"] / n,
                     "collision_rate": collisions / n,
                     "single_target_completion_rate": sum(r['confirmed_count'] for r in episodes) / sum(r['n_targets'] for r in episodes),
                     "reinforcement_count": sum(r.get("reinforcement_count", 0) for r in episodes),
                     "reinforced_member_count": sum(r.get("reinforced_member_count", 0) for r in episodes),
                     "mean_active_coalition_size": statistics(r.get("mean_active_coalition_size") for r in episodes),
                     "coalition_size_seconds": {str(m): sum(r.get("coalition_size_seconds", {}).get(str(m), 0.) for r in episodes) for m in range(3, 7)},
                     "success_makespan_s": statistics(r.get("makespan_s") for r in episodes),
                     "inference_ms": statistics(r.get("inference_mean_ms") for r in episodes),
                     "schedule_latency_ms": statistics(r.get("schedule_latency_mean_ms") for r in episodes)})
    pooled = []
    grouping = defaultdict(list)
    for row in rows:
        grouping[row["mode"], row["group"], row["method"]].append(row)
    for (mode, group, method), values in sorted(grouping.items()):
        n = sum(v["episodes"] for v in values)
        pooled.append({"mode": mode, "group": group, "method": method, "seed_count": len(values), "episodes": n,
                       "success_across_seeds": statistics(v["safe_completion_rate"] for v in values),
                       "collision_across_seeds": statistics(v["collision_rate"] for v in values),
                       "successful_mean_time_across_seeds": statistics(v["success_makespan_s"]["mean"] for v in values),
                       "pooled_success_time_s": statistics(r.get("makespan_s") for v in values for r in cells[mode, group, method, v['seed']]),
                       "pooled_success_rate": sum(v["safe_success"] for v in values) / n,
                       "pooled_collision_rate": sum(v[reason] for v in values for reason in REASONS if reason.endswith("collision")) / n})
    return rows, pooled


def performance_gates(per_seed, complete):
    result = {}
    for method, mandatory in (("ARBoids", True), ("ArrivalCost+Fusion", False)):
        rows = [r for r in per_seed if r["mode"] == "single" and r["method"] == method]
        failures = []
        for row in rows:
            small = row["group"] in {"3_1", "4_1"}
            success_min = {"3_1": .80, "4_1": .85, "5_1": .88, "6_1": .88}[row["group"]]
            collision_max = .03 if small else .05
            if row["safe_completion_rate"] + 1e-12 < success_min or row["collision_rate"] > collision_max + 1e-12:
                failures.append({"group": row["group"], "seed": row["seed"], "success": row["safe_completion_rate"], "collision": row["collision_rate"], "required_success": success_min, "maximum_collision": collision_max})
        status = "FAIL" if failures else "PASS" if complete["single_complete_grid"]["status"] == "PASS" else "MISSING"
        result[f"single_{method}_per_seed_performance"] = gate(status, "Every seed separately: size 3/4/5/6 success >= .80/.85/.88/.88, collision <= .03/.03/.05/.05 (v1.1 thresholds).", mandatory=mandatory, failures=failures, evaluated_cells=len(rows))
    rows = [r for r in per_seed if r["mode"] == "multi" and r["method"] in {"NearestDistance", "GenericALNS"}]
    failures = [{"group": r["group"], "method": r["method"], "seed": r["seed"], "collision_rate": r["collision_rate"]} for r in rows if r["collision_rate"] > 0.05 + 1e-12]
    status = "FAIL" if failures else "PASS" if complete["multi_complete_grid"]["status"] == "PASS" else "MISSING"
    result["multi_primary_collision_rates"] = gate(status, "NearestDistance and GenericALNS collision <= .05 in both scales, for every reported controller seed.", failures=failures)
    return result


def load_training(directories, inputs):
    runs = []
    for directory in dict.fromkeys(Path(x).resolve() for x in directories):
        config_path, summary_path = directory / "config.json", directory / "summary.json"
        config = read_json(config_path) if config_path.is_file() else {}
        summary = read_json(summary_path) if summary_path.is_file() else {}
        log, validation = read_jsonl(directory / "train.jsonl"), read_jsonl(directory / "validation.jsonl")
        initial_path = directory / "initial_validation.json"
        if initial_path.is_file():
            initial = read_json(initial_path)
            if initial.get("event") != "initial_validation" or initial.get("step") != 0:
                raise ValueError("Initial validation must identify the actual post-imitation, pre-SAC step-zero measurement")
            if not any(row.get("event") == "initial_validation" for row in validation):
                validation = [initial, *validation]
        if not config:
            config = next((row.get("settings", {}) for row in log if row.get("event") in {"start", "resume"}), {})
        for name in ("config.json", "provenance.json", "summary.json", "train.jsonl", "validation.jsonl", "initial_validation.json", "initial.pt", "lower.pt", "best.pt", "stable_best.pt", "selection.json"):
            if (directory / name).is_file():
                inputs.add((directory / name).resolve())
        runtime = [{key: value for key, value in row.items() if key not in {"settings"}} for row in log if row.get("event") in {"start", "resume"}]
        compact_validation = [{key: value for key, value in row.items() if key != "records"} for row in validation]
        runs.append({"root": str(directory), "seed": config.get("seed"), "baseline": config.get("baseline", "ARBoids"), "config": config, "summary": summary, "runtime_metadata": runtime, "development_history": compact_validation, "log": log, "validation": validation})
    return runs


def measured_plateau(run):
    # Do not import the training module: report generation needs no GPU/torch.
    points = {row.get("step"): row for row in run["validation"] if row.get("event") == "validation" and row.get("final_curriculum") is True and finite(row.get("step"))}
    rows = [points[k] for k in sorted(points) if k is not None]
    if len(rows) < 5:
        return gate("MISSING", "Five distinct final-curriculum validation points are required.", seed=run["seed"], eligible_points=len(rows))
    recent = rows[-5:]
    if any(not all(finite(row.get(key)) for key in ("episodes", "collisions", "safe_completion_rate", "mean_return", "success_mean_completion_s")) or row["episodes"] <= 0 for row in recent):
        return gate("MISSING", "The five-point window lacks measured returns, successful times or complete validation rates.", seed=run["seed"])
    if any(len(row.get("records", [])) != row["episodes"] for row in recent):
        return gate("FAIL", "Validation aggregate counts do not match per-episode evidence.", seed=run["seed"])
    config = run["config"]
    success = np.array([row["safe_completion_rate"] for row in recent])
    collision = np.array([row["collisions"] / row["episodes"] for row in recent])
    returns = np.array([row["mean_return"] for row in recent])
    times = np.array([row["success_mean_completion_s"] for row in recent])
    return_span = float(np.ptp(returns) / max(1.0, abs(float(returns.mean()))))
    time_span = float(np.ptp(times) / max(1.0, float(times.mean())))
    checks = {"success_floor": bool(success.min() >= config.get("plateau_success_threshold", 0.8)),
              "collision_ceiling": bool(collision.max() <= config.get("plateau_max_collision_rate", 0.05)),
              "success_stability": bool(np.ptp(success) <= config.get("plateau_success_span", 0.05)),
              "return_stability": return_span <= config.get("plateau_return_rtol", 0.05),
              "time_stability": time_span <= config.get("plateau_time_rtol", 0.08),
              "actual_SAC_updates": run["summary"].get("SAC_updates", 0) > 0}
    return gate("PASS" if all(checks.values()) else "FAIL", "Observed five-point empirical plateau; not proof of convergence or optimality.", seed=run["seed"], steps=[row["step"] for row in recent], checks=checks, success_span=float(np.ptp(success)), return_relative_span=return_span, time_relative_span=time_span, stopping_reason=run["summary"].get("stopping_reason"))


def training_gate(runs, required_seeds, records):
    evidence = [{**measured_plateau(run), "baseline": run["baseline"]} for run in runs]
    identities = [(run["baseline"], run["seed"]) for run in runs]
    required = {("ARBoids", seed) for seed in required_seeds}
    required.update(("SAC", r["trained_seed"]) for r in records if r.get("controller_role") == "independently_trained_pure_sac")
    missing = sorted(required - set(identities))
    duplicate = len(identities) != len(set(identities))
    main_seeds = {seed for baseline, seed in identities if baseline == "ARBoids" and seed is not None}
    status = "FAIL" if duplicate or any(row["status"] == "FAIL" for row in evidence) else "MISSING" if missing or len(main_seeds) < 3 or any(row["status"] == "MISSING" for row in evidence) else "PASS"
    return gate(status, "Three independent fusion seeds, and any claimed independent SAC seeds, need real updates and five final-curriculum validation points demonstrating the declared plateau.", role_seed=identities, missing_role_seed=missing, duplicate_seed_logs=duplicate, per_seed=evidence)


def check_dataset_schema(directory, kind, inputs):
    if directory is None:
        return gate("MISSING", f"No {kind} real-rollout dataset was supplied.")
    directory = Path(directory).resolve()
    path = directory / "dataset.jsonl"
    schema_path = ROOT / "data" / ("ch4_rollout.schema.json" if kind == "ch4" else "ch5_efficacy.schema.json")
    if not path.is_file() or not schema_path.is_file():
        return gate("MISSING", f"Missing measured dataset or JSON Schema: {path}; {schema_path}")
    try:
        import jsonschema
    except ImportError:
        return gate("MISSING", "jsonschema is unavailable; schema validation was not executed.")
    from data.records import validate_cost_record, validate_efficacy_record
    validate = validate_cost_record if kind == "ch4" else validate_efficacy_record
    validator = jsonschema.Draft202012Validator(read_json(schema_path))
    inputs.update((path, schema_path.resolve()))
    errors, count = [], 0
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            count += 1
            try:
                row = json.loads(line)
                validator.validate(row)
                validate(row)
                snapshot = resolve_record_path(directory, row["snapshot"])
                if not snapshot.is_file():
                    raise ValueError("referenced exact starting snapshot is missing")
                if kind == "ch5":
                    for name in ("trajectory", "warmup_trajectory"):
                        trajectory = resolve_record_path(directory, row[name])
                        if not trajectory.is_file() or sha256(trajectory) != row[name + "_sha256"]:
                            raise ValueError(f"missing or damaged real Ch5 {name}")
                    if row["midtask_reinforcement"]:
                        with np.load(resolve_record_path(directory, row["warmup_trajectory"]), allow_pickle=False) as warm:
                            if len(warm["time"]) < 2 or warm["time"][-1] <= 0:
                                raise ValueError("midtask reinforcement lacks actual warmup trajectory")
            except Exception as exc:
                errors.append(f"line {line_number}: {exc}")
                if len(errors) >= 20:
                    break
    accounting = {}
    summary_path = directory / "collection_summary.json"
    if summary_path.is_file():
        inputs.add(summary_path)
        summary = read_json(summary_path)
        if summary.get("labels") != count or summary.get("dataset_sha256") != sha256(path):
            errors.append("Collection label count or dataset SHA256 disagrees with measured JSONL")
        attempts = summary.get("samples", [])
        unavailable = [marker for marker in attempts if marker.get("status") != "collected"]
        accounting = {"completed_attempts": len(attempts), "unavailable_attempts": len(unavailable),
                      "unavailable_terminal_outcomes": {}, "sampling_protocol": None}
        if summary.get("states") != len(attempts) or summary.get("skipped_states") != len(unavailable):
            errors.append("Collection attempt/unavailable accounting does not match its retained markers")
        for marker in unavailable:
            details = marker.get("details", {})
            reason = details.get("observed_terminal_reason", details.get("terminal_reason", "missing"))
            accounting["unavailable_terminal_outcomes"][reason] = accounting["unavailable_terminal_outcomes"].get(reason, 0) + 1
            field = "trajectory" if kind == "ch5" else "terminal_snapshot"
            evidence = resolve_record_path(directory, details.get(field, "__missing_unavailable_evidence__"))
            if not evidence.is_file() or sha256(evidence) != details.get(field + "_sha256"):
                errors.append("Unavailable attempt has lost its original terminal evidence")
            else:
                inputs.add(evidence.resolve())
        manifest_path = directory / "manifest.json"
        if manifest_path.is_file():
            inputs.add(manifest_path.resolve())
            definition = read_json(manifest_path).get("definition", {})
            accounting["sampling_protocol"] = definition.get("sampling_protocol", "natural" if kind == "ch5" else "legacy")
            if kind == "ch5" and str(accounting["sampling_protocol"]).startswith("pressure-"):
                audit = summary.get("sampling_audit", {})
                accounting["sampling_audit"] = audit
                if (audit.get("all_completed_attempts_accounted_for") is not True or
                        audit.get("all_requested_attempts_completed") is not True or
                        audit.get("labeled_attempts") != count or audit.get("unavailable_attempts") != len(unavailable)):
                    errors.append("Pressure protocol must account for every requested attempt without hiding unavailable landmarks")
                ledger = resolve_record_path(directory, audit.get("unavailable_ledger", "__missing_unavailable_ledger__"))
                if not ledger.is_file() or sha256(ledger) != audit.get("unavailable_ledger_sha256") or len(read_jsonl(ledger)) != len(unavailable):
                    errors.append("Pressure protocol unavailable ledger is absent or damaged")
                else:
                    inputs.add(ledger.resolve())
    else:
        errors.append("Missing completed collection_summary.json")
    return gate(evidence_status(errors, count), "JSON Schema plus semantic real-rollout validation, exact restoration identities, snapshot presence and collection checksum.", dataset=str(path), schema=str(schema_path), records_checked=count, collection_accounting=accounting, errors=errors)


def external_checks(path, inputs):
    document = read_json(path) if path and Path(path).is_file() else {}
    if path and Path(path).is_file():
        inputs.add(Path(path).resolve())
    supplied = document.get("checks", [])
    if isinstance(supplied, dict):
        supplied = [{"name": key, **value} for key, value in supplied.items()]
    result = {}
    for name, aliases in (("pytest", {"pytest"}), ("smoke", {"smoke", "linux_smoke"})):
        rows = [row for row in supplied if row.get("name") in aliases]
        if not rows:
            result[name] = gate("MISSING", "No executed check record supplied; the report generator does not run this check.")
            continue
        errors, missing = [], []
        for row in rows:
            if row.get("executed") is False or row.get("exit_code") is None or not row.get("command"):
                missing.append("Missing command/exit status or explicitly not executed")
                continue
            if row["exit_code"] != 0:
                errors.append(f"{row['command']}: exit code {row['exit_code']}")
            log = resolve_record_path(Path(path).parent, row.get("log", "__missing_log__"))
            if not log.is_file():
                missing.append(f"Missing actual stdout/log: {log}")
            else:
                inputs.add(log.resolve())
                if row.get("log_sha256") and sha256(log) != row["log_sha256"]:
                    errors.append(f"Log hash mismatch: {log}")
                if name == "pytest" and not re.search(r"\b[1-9][0-9]* passed\b", log.read_text(encoding="utf-8", errors="replace")):
                    missing.append(f"No positive pytest pass count in {log}")
        status = "FAIL" if errors else "MISSING" if missing else "PASS"
        result[name] = gate(status, "Status comes only from the supplied actual command exit code and existing log.", records=rows, errors=errors, missing=missing)
    return result


def publication_style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'serif', 'font.serif':['DejaVu Serif'],
                         'font.size':9, 'axes.labelsize':9, 'axes.titlesize':10,
                         'legend.fontsize':8, 'legend.frameon':False,
                         'axes.spines.top':False, 'axes.spines.right':False,
                         'pdf.fonttype':42, 'ps.fonttype':42, 'savefig.dpi':300,
                         'axes.prop_cycle':plt.cycler(color=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#56B4E9','#333333','#882255','#44AA99']),
                         'grid.alpha':.18})


def plot_training(runs, output):
    if not runs or not any(run["log"] or run["validation"] for run in runs):
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    publication_style()
    (output/'png').mkdir(exist_ok=True)
    path = output / "training_curves.pdf"
    with PdfPages(path) as pdf:
        for run in runs:
            fig, axes = plt.subplots(3, 2, figsize=(10.0, 10.2), constrained_layout=True)
            episodes = [r for r in run["log"] if r.get("event") == "episode" and finite(r.get("return"))]
            if episodes:
                axes[0, 0].plot([r["step"] for r in episodes], [r["return"] for r in episodes], ".", ms=2, alpha=0.4, label="Measured episode return")
            validation = run["validation"]
            for key, label, color in (("safe_completion_rate", "Safe completion", "#0072B2"), ("collisions", "Collision", "#D55E00")):
                points = [(r["step"], r[key] / r["episodes"] if key == "collisions" else r[key]) for r in validation if finite(r.get(key)) and r.get("episodes", 0) > 0]
                if points:
                    axes[0, 1].plot(*zip(*points), marker="o", ms=3, label=label, color=color)
            points = [(r["step"], r["success_mean_completion_s"]) for r in validation if finite(r.get("success_mean_completion_s"))]
            if points:
                axes[1, 0].plot(*zip(*points), "o-", ms=3, color="#009E73", label="Successful validation episodes only")
                axes[1, 0].set_ylim(0, max(t for _, t in points) * 1.1)
                axes[1, 0].ticklabel_format(axis="y", style="plain", useOffset=False)
            for key, label in (("critic_loss", "Critic loss"), ("actor_loss", "Actor loss")):
                points = [(r["step"], r[key]) for r in run["log"] if r.get("event") == "progress" and finite(r.get(key))]
                if points:
                    axes[1, 1].plot(*zip(*points), label=label, lw=1)
            for key, label in (("policy_theta_mean", "Replay-state mean lambda"), ("policy_theta_min", "Minimum"), ("policy_theta_max", "Maximum")):
                points = [(r["step"], r[key]) for r in run["log"] if r.get("event") == "progress" and finite(r.get(key))]
                if points:
                    axes[2, 0].plot(*zip(*points), label=label, lw=1)
            for key, label in (("alpha", "Decision temperature"), ("adapter_alpha", "Adapter temperature")):
                points = [(r["step"], r[key]) for r in run["log"] if r.get("event") == "progress" and finite(r.get(key)) and r[key] > 0]
                if points:
                    axes[2, 1].semilogy(*zip(*points), label=label, lw=1)
            for ax, title, ylabel in zip(axes.flat, ("Training episodes", "Development validation", "Validation completion time", "Real SAC updates", "Learned fusion (training samples)", "Separate entropy temperatures"), ("Return", "Rate", "Seconds (success-conditioned)", "Loss", "Lambda", "Temperature (log scale)")):
                ax.set(title=title, xlabel="Executed environment steps", ylabel=ylabel)
                ax.grid(alpha=0.2)
                if ax.lines:
                    ax.legend(fontsize=7)
                else:
                    ax.text(0.5, 0.5, "No recorded values", ha="center", transform=ax.transAxes)
            axes[0, 1].set_ylim(-0.02, 1.02)
            axes[2, 0].set_ylim(-0.02, 1.02)
            fig.suptitle(f"{run['baseline']} training seed {run['seed']} | measured logs; budget is not convergence\nStep 0: after recorded imitation initialization, before SAC updates")
            pdf.savefig(fig)
            fig.savefig(output/'png'/f"training_{run['baseline']}_{run['seed']}.png", dpi=300)
            plt.close(fig)
    return path


def plot_trajectories(records, output, inputs, maximum):
    if not records or maximum == 0:
        return None, []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    publication_style()
    (output/'png').mkdir(exist_ok=True)
    by_cell = defaultdict(list)
    for row in records:
        by_cell[row["mode"], row["group"], row["method"]].append(row)
    selected, failures = [], []
    for key, rows in sorted(by_cell.items()):
        successes = sorted((r for r in rows if r.get("reason") == "safe_success" and finite(r.get("makespan_s"))), key=lambda r: (r["makespan_s"], r["scene_seed"], r["trained_seed"]))
        failed = sorted((r for r in rows if r.get("reason") != "safe_success"), key=lambda r: (r["scene_seed"], r["trained_seed"]))
        if successes:
            selected.append((successes[len(successes) // 2], "median successful time"))
        elif failed:
            selected.append((failed[0], "first failure by scene seed"))
        if successes and failed:
            failures.append((failed[0], "first failure by scene seed"))
    selected = (selected + failures)[:maximum]
    path, evidence = output / "representative_trajectories.pdf", []
    with PdfPages(path) as pdf:
        for record, selection in selected:
            source = resolve_record_path(record["_root"], record["trajectory"])
            if not source.is_file():
                continue
            inputs.add(source.resolve())
            with np.load(source, allow_pickle=False) as data:
                time, boats, targets = data["time"], data["state"], data["target_pos"]
                fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.5), constrained_layout=True)
                for i in range(boats.shape[1]):
                    line, = axes[0, 0].plot(boats[:, i, 0], boats[:, i, 1], lw=0.9, label=f"USV {i}")
                    axes[0, 0].plot(boats[0, i, 0], boats[0, i, 1], "o", ms=2, color=line.get_color())
                for j in range(targets.shape[1]):
                    axes[0, 0].plot(targets[:, j, 0], targets[:, j, 1], "--", lw=1.5, label=f"Target {j}")
                    for ax, key in ((axes[0, 1], "hold"), (axes[1, 0], "gaps"), (axes[1, 1], "valid_counts")):
                        ax.plot(time, data[key][:, j], lw=1, label=f"Target {j}")
                axes[0, 0].set(xlabel="East (m)", ylabel="North (m)", title="Actual integrated trajectories")
                axes[0, 0].set_aspect("equal", adjustable="datalim")
                axes[0, 0].legend(fontsize=7, ncol=3)
                axes[0, 1].axhline(float(data["T_hold"]), color="black", ls=":", label="Required continuous hold")
                axes[0, 1].set(ylabel="Hold (s)", xlabel="Physical time (s)")
                axes[1, 0].axhline(float(data["phi_gap_max"]), color="black", ls=":")
                axes[1, 0].set(ylabel="Maximum angular gap (rad)", xlabel="Physical time (s)")
                axes[1, 0].set_ylim(0, 2*np.pi + .1)
                axes[1, 1].axhline(3, color="black", ls=":")
                axes[1, 1].set(ylabel="Effective members", xlabel="Physical time (s)")
                from matplotlib.ticker import MaxNLocator
                axes[1, 1].yaxis.set_major_locator(MaxNLocator(integer=True))
                for ax in axes.flat:
                    ax.grid(alpha=0.2)
                axes[0, 1].legend(fontsize=7, loc='lower right')
                fig.suptitle(f"{record['group']} | {record['method']} | seed {record['trained_seed']} | {record['reason']}\n{record['scene_id']} | {selection}", fontsize=10)
                pdf.savefig(fig)
                fig.savefig(output/'png'/f"trajectory_{len(evidence):02d}.png", dpi=300)
                plt.close(fig)
            evidence.append({"episode": record["_path"], "trajectory": str(source), "selection": selection})
    return (path if evidence else None), evidence


def parameter_rows(dataset=None):
    from env.world import DEFAULT_CONFIG
    from env.dynamics import MASS, LINEAR_DRAG, QUADRATIC_DRAG, HALF_BEAM, TAU_MIN, TAU_MAX
    from control.constants import EGO_DIM, NEIGHBOR_DIM, BOIDS_FEATURES, MAX_NEIGHBORS, WIDTH
    rows = [{"parameter": key, "value": float(value) if isinstance(value, (float, np.floating)) else value, "source": "env.world.DEFAULT_CONFIG"} for key, value in DEFAULT_CONFIG.items()]
    rows.extend({"parameter": name, "value": value, "source": "env.dynamics"} for name, value in (
        ("M diagonal", MASS.tolist()), ("linear drag", LINEAR_DRAG.tolist()), ("quadratic drag", QUADRATIC_DRAG.tolist()),
        ("half beam (m)", HALF_BEAM), ("individual thrust bounds (N)", [TAU_MIN, TAU_MAX])))
    rows.extend({"parameter": name, "value": value, "source": "control.constants"} for name, value in (
        ("ego features", EGO_DIM), ("neighbor features", NEIGHBOR_DIM), ("Boids features", BOIDS_FEATURES),
        ("maximum same-coalition neighbors", MAX_NEIGHBORS), ("policy/critic hidden width", WIDTH)))
    rows.extend({"parameter": name, "value": value, "source": "env.safety fixed velocity-projection constants"} for name, value in (
        ("velocity probe (s)", "4 × 0.1 = 0.4"), ("half-space projection passes", 3),
        ("nearby projection radius (m)", 24.0), ("USV / target separation gains (1/s)", [.55, .6])))
    # Read numerical fallback values from the executed source instead of
    # repeating an obsolete fixed safety horizon in a prose template.
    safety_source = ast.parse((ROOT / "env/safety.py").read_text(encoding="utf-8"))
    safety_defaults = {}
    for node in ast.walk(safety_source):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get" and len(node.args) >= 2 and isinstance(node.args[0], ast.Constant) and str(node.args[0].value).startswith("safety_"):
            try:
                safety_defaults[node.args[0].value] = ast.literal_eval(node.args[1])
            except (ValueError, TypeError):
                pass
    rows.extend({"parameter": key, "value": value, "source": "env.safety config fallback read from source"} for key, value in sorted(safety_defaults.items()))
    if dataset is not None:
        scenes = [read_json(p) for p in sorted(Path(dataset).glob('*/*.json'))]
        targets = [target for scene in scenes for target in scene['targets']]
        numeric_target_keys = sorted({key for target in targets for key, value in target.items() if key != 'id' and finite(value)})
        for key in numeric_target_keys:
            values = [float(target[key]) for target in targets if key in target]
            if values:
                rows.append({'parameter': 'frozen target '+key, 'value': [min(values), max(values)],
                             'source': 'minimum/maximum across actual supplied frozen JSONs'})
        if targets:
            rows.append({'parameter': 'frozen target modes', 'value': sorted({t['mode'] for t in targets}),
                         'source': 'actual supplied frozen JSONs'})
        if scenes:
            for key in sorted({key for scene in scenes for key in scene['config']}):
                values = [scene['config'][key] for scene in scenes if key in scene['config']]
                if all(finite(v) for v in values):
                    rows.append({'parameter': 'frozen config '+key, 'value': [min(values), max(values)],
                                 'source': 'minimum/maximum across actual supplied frozen JSONs'})
            for key in ('max_speed', 'cruise_speed', 'max_turn_rate', 'acceleration_max', 'sine_frequency'):
                values = [float(scene['config'].get('L_agi', DEFAULT_CONFIG['L_agi'])) * float(target.get('agility', 1.)) * float(target[key])
                          for scene in scenes for target in scene['targets'] if key in target]
                if values:
                    rows.append({'parameter': 'effective frozen target '+key, 'value': [min(values), max(values)],
                                 'source': 'L_agi × target.agility × declared parameter, from supplied JSONs'})
            currents = [float(np.linalg.norm(s['current'])) for s in scenes]
            rows.append({'parameter': 'frozen current speed (m/s)', 'value': [min(currents), max(currents)],
                         'source': 'actual supplied frozen JSONs'})
    return rows


def fmt(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}" if isinstance(value, (int, float)) else str(value)


def markdown_report(result, output):
    gates = result["gates"]
    lines = ["# v1.1-foundation 实测报告", "", f"生成时间：{result['generated_at_utc']}。总门禁：**{result['overall_status']}**。", "",
             "本报告只汇总提供的真实记录。MISSING 表示证据不足或未执行，FAIL 表示已提供证据不满足要求；二者均不能用于发布通过。", "",
             "## 验收门禁", "", "| 门禁 | 状态 | 必需 | 证据说明 |", "|---|---|---|---|"]
    lines.extend(f"| {name} | {item['status']} | {'是' if item['mandatory'] else '附加比较'} | {item['details']} |" for name, item in gates.items())
    lines += ["", "完整错误、缺失单元和校验依据见 [acceptance_gates.json](acceptance_gates.json)。", "", "## 单种子评估", "",
              "| 规模 | 方法 | seed | n | 安全完成率 | 碰撞率 | 超时 | 成功完工均值 ± SD (s) |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in result["per_seed"]:
        times = row["success_makespan_s"]
        lines.append(f"| {row['group']} | {row['method']} | {row['seed']} | {row['episodes']} | {fmt(row['safe_completion_rate'])} | {fmt(row['collision_rate'])} | {row['timeout']} | {fmt(times['mean'])} ± {fmt(times['std'])} |")
    if not result["per_seed"]:
        lines.append("| — | 未提供完整实测 episode | — | — | — | — | — | — |")
    lines += ['', '## 互斥终态与实际耗时分解', '',
              '| 规模/方法/seed | 安全完成% | 队内碰撞% | 跨联盟及空闲艇碰撞% | 艇-目标碰撞% | 超时% | 单目标完成% | 成功时间中位数(s) | 推理均值(ms) | 调度均值(ms) |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in result['per_seed']:
        values=[100*row[key]/row['episodes'] for key in REASONS]
        lines.append(f"| {row['group']}/{row['method']}/{row['seed']} | " + ' | '.join(fmt(x,2) for x in values) +
                     f" | {fmt(100*row['single_target_completion_rate'],2)} | {fmt(row['success_makespan_s']['median'])} | {fmt(row['inference_ms']['mean'])} | {fmt(row['schedule_latency_ms']['mean'])} |")
    lines += ["", "## 跨种子汇总", "", "| 规模 | 方法 | seed数 | 完成率均值 ± SD | 碰撞率均值 ± SD | 成功平均时间跨种子均值 ± SD(s) | pooled成功时间中位数(s) | pooled完成率 | pooled碰撞率 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in result["pooled"]:
        success, collision = row["success_across_seeds"], row["collision_across_seeds"]
        times = row['successful_mean_time_across_seeds']
        lines.append(f"| {row['group']} | {row['method']} | {row['seed_count']} | {fmt(success['mean'])} ± {fmt(success['std'])} | {fmt(collision['mean'])} ± {fmt(collision['std'])} | {fmt(times['mean'])} ± {fmt(times['std'])} | {fmt(row['pooled_success_time_s']['median'])} | {fmt(row['pooled_success_rate'])} | {fmt(row['pooled_collision_rate'])} |")
    lines += ["", "## 实际增援与联盟规模", "", "| 规模/调度/seed | 增援事件 | 增援艇数 | 活跃联盟规模均值 | 3/4/5/6 艇联盟累计时间(s) |", "|---|---:|---:|---:|---|"]
    for row in result["per_seed"]:
        if row["mode"] == "multi":
            sizes = "/".join(fmt(row["coalition_size_seconds"][str(m)], 1) for m in range(3, 7))
            lines.append(f"| {row['group']}/{row['method']}/{row['seed']} | {row['reinforcement_count']} | {row['reinforced_member_count']} | {fmt(row['mean_active_coalition_size']['mean'])} | {sizes} |")
    overlaps = result.get("coincident_multi_methods", [])
    if overlaps:
        lines += ["", "逐场景、逐种子终态与物理结束时间完全重合的调度对照：" +
                  json.dumps(overlaps, ensure_ascii=False) +
                  "。这些行如实保留，但不能算作两个不同执行行为的证据；NoReinforcement 与 Fixed3Parallel 在采用相同三艇初始分配、且都不增援时可产生这一结果。没有人为扰动结果来制造区分。"]
    lines += ["", "ARBoids 自适应融合是主性能门禁，必须每个训练种子分别通过。ArrivalCost+Fusion 的结果独立列出，不用于替换较差的主方法。成功时长只对 safe_success 统计；碰撞和超时保留为单独终态，不填入成功完工时长。", "",
              "Boids 在不同 trained_seed 下的重复运行是同一确定性规则复跑，不代表三个独立训练。SAC 的角色按实测 controller_role 与训练配置判断：independently_trained_pure_sac 表示另行训练的纯策略；shared_actor_lambda_one_ablation 表示共享 actor 的 λ=1 端点消融。端点消融不能声称进行了独立 SAC 训练或公平独立最优比较。", "",
              "这里的纯 SAC 指融合前动作完全由独立学习策略输出（λ=1）。它保留相同 MOE 观测中的 Boids 引导特征，使用单列统计的规则模仿初始化，并与其他方法共用动力学安全筛选；本实验不是去除全部规则信息、预热和安全模块的消融。", "",
              "本次输入的 SAC 角色计数：" + json.dumps(result["interpretation"]["SAC_controller_roles"], ensure_ascii=False), "",
              "## 训练及收敛证据", "",
              "训练预算耗尽、更新次数增加和一轮高完成率均不能证明收敛。本报告检查五个不同 step 的最终课程验证点，报告成功率、碰撞率、回报和成功完工时间的有限样本稳定性；即使 PASS 也只是经验平台期。训练模仿阶段与真正 SAC 更新分开统计。", "",
              "step=0 是 Decision 模仿预热后、SAC 更新前的实际验证，不是随机初始化策略。完整曲线保留早期 RL 性能下降与随后恢复，不宣称单调上升。每轮复用同一开发验证场景池，验证机动倍率始终为 L_agi=1；final_curriculum 指训练所处课程阶段，不代表更换验证难度。重复五轮验证也不构成五倍的独立测试样本。", "",
              "| 训练角色 | seed | RL 环境控制步 | SAC updates | BC 环境步 | BC updates | 所选权重 | 所选 step | 终止原因 | 五点平台期 |", "|---|---|---:|---:|---:|---:|---|---:|---|---|"]
    plateau_by_seed = {(item.get("baseline"), item.get("seed")): item["status"] for item in gates["empirical_training_plateau"].get("per_seed", [])}
    for run in result["training"]:
        summary = run['summary']
        selected_step = (summary.get('stable_selection') or {}).get('validation', {}).get('step', '未记录')
        lines.append(f"| {run['baseline']} | {run['seed']} | {summary.get('step', '—')} | {summary.get('SAC_updates', '—')} | {summary.get('imitation_env_steps', '—')} | {summary.get('imitation_updates', '—')} | {summary.get('selected_checkpoint', '未记录')} | {selected_step} | {summary.get('stopping_reason', '未记录')} | {plateau_by_seed.get((run['baseline'], run['seed']), 'MISSING')} |")
    lines += ['', '权重从已满足平台期的最近五个开发点中按安全成功率、碰撞数和成功时间选择。表中 SAC updates 是整次训练实际更新数，所选较早 checkpoint 的更新数和 SHA256 另见评测 manifest；不能将最终训练预算全部归于较早所选权重。', '',
              'v1.1 的验证快照及 stable_best.pt 使用 checkpoint_kind=inference_only，保存 actor 与种子、步数、分布定义等复现元数据，供控制和评测加载，不含用于续训的完整 Critic/优化器/replay。lower.pt 保留完整 actor、twin Critic、target Critic、优化器、熵温度、replay 和 RNG；融合训练保留 Decision 与 Adapter 两套温度状态，纯 SAC 旁路 Adapter。恢复训练必须使用完整训练快照；进行中的物理回合会重启，不能把续训描述为整条环境轨迹逐位接续。', '',
              '| 开发验证角色/seed | step | 安全完成/回合 | 碰撞 | 成功平均时间(s) | 平均回报 |',
              '|---|---:|---:|---:|---:|---:|']
    for run in result['training']:
        for row in run.get('development_history', []):
            lines.append(f"| {run['baseline']}/{run['seed']} | {row['step']} | {row.get('successes', '—')}/{row.get('episodes', '—')} | {row.get('collisions', '—')} | {fmt(row.get('success_mean_completion_s'))} | {fmt(row.get('mean_return'))} |")
    lines += ['', '## 控制器行为核验', '',
              '| 方法 | episode数 | episode平均学习权重的均值 | 学习权重最大值 | 每回合安全干预均值 | 每回合真实预测候选均值 | 每回合风险触发均值 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for row in result.get('controller_diagnostics', []):
        lines.append(f"| {row['method']} | {row['episodes']} | {row['fusion_weight_episode_mean']} | {row['fusion_weight_max']} | {fmt(row['safety_interventions_episode_mean'])} | {fmt(row.get('safety_predicted_candidates_episode_mean'))} | {fmt(row.get('safety_risk_activations_episode_mean'))} |")
    lines += ['', '| ARBoids 训练seed | episode平均λ的均值 | 回合内λ标准差均值 | 实际安全干预总数 |', '|---|---:|---:|---:|']
    for seed, values in sorted(gates.get('fusion_weight_non_collapse', {}).get('per_seed', {}).items()):
        lines.append(f"| {seed} | {fmt(values['episode_mean_lambda'])} | {fmt(values['within_episode_lambda_std'])} | {values['interventions']} |")
    lines += ['', 'v1.1 在保留 MOE、Decision、动作条件 Adapter 均值层及联合动作 twin-Q 主干的基础上，将融合权重改为条件 squashed-Gaussian 分布，并把 Decision 与 Adapter 的概率密度/Jacobian 和独立熵温度纳入 SAC。测试时将条件高斯潜变量均值经有界变换得到 λ(s)，其可行范围仍为 [0,1]，没有将输出夹到验收区间 [0.15,0.85]，也没有固定常数代替学习权重。旧权重格式的 deterministic/noise 兼容分支不用于本版正式训练。', '',
              '相同成功率或完成时间不能证明 SAC/Adapter 提供增益；是否优于 Boids 由保留的配对实测和反退化门禁判断。纯 SAC 表示安全滤波前的任务控制动作来自独立训练策略，所有方法共享同一动力学安全筛选器。图中的训练λ来自实际 replay-state 采样，表中评测λ来自活跃成员闭环执行，两者统计口径分开。', '']
    quality = gates.get("data_volume_and_informativeness", {})
    cost_quality, efficacy_quality = quality.get("ch4", {}), quality.get("ch5", {})
    lines += ["## 数据实测信息量", "", "| 指标 | 实测值 |", "|---|---:|",
              f"| Ch4 实际样本 / 独立起始快照 | {cost_quality.get('count', 0)} / {cost_quality.get('states', 0)} |",
              f"| Ch4 组内成本差异达标比例 | {fmt(cost_quality.get('informative_state_fraction'))} |",
              f"| Ch4 不可行或高安全成本样本 | {cost_quality.get('infeasible_or_high_safety_cost_count', 0)} |",
              f"| Ch5 实际任务级样本 | {efficacy_quality.get('count', 0)} |",
              f"| Ch5 真实中途增援比例 | {fmt(efficacy_quality.get('midtask_reinforcement_fraction'))} |",
              f"| Ch5 失败或删失总比例 | {fmt(efficacy_quality.get('failure_or_censoring_fraction'))} |",
              f"| Ch5 观测到的碰撞或任务时限失败 | {efficacy_quality.get('observed_failure_count', 0)} |",
              f"| Ch5 窗口截断右删失样本 | {efficacy_quality.get('right_censored_count', 0)} |", "",
              f"Ch4 取样不可用尝试：{gates.get('ch4_schema_and_real_labels', {}).get('collection_accounting', {}).get('unavailable_attempts', '未提供')}；Ch5 取样不可用尝试：{gates.get('ch5_schema_and_real_labels', {}).get('collection_accounting', {}).get('unavailable_attempts', '未提供')}。这类轨迹的真实终局/时间及原始证据单独保留，不冒充可从非终止快照重新执行的标签。", "",
              "label_horizon_censored 表示预先设置的观测窗口结束时仍未确认，不等同于任务最终失败；deadline_failure 与 observed_collision 才是实际观测到的任务失败。各类原始标签保留，组合比例仅用于用户指定的信息量门禁。", ""]
    if result["figures"].get("training_curves"):
        lines += ["", "[训练与验证曲线 PDF](training_curves.pdf)"]
    if result["figures"].get("trajectories"):
        lines += ["", "[代表轨迹、保持时间与覆盖诊断 PDF](representative_trajectories.pdf)。选择规则为每个规模/方法的成功时长中位数，再按场景 seed 选择失败案例；页数上限及所选 episode 在 JSON 中记录，不作为总体性能证据。"]
    lines += ["", "## 物理模型与参数", "",
              f"采用 [Fossen 官方 Marine Craft Model]({FOSSEN_URL}) 的平面动力学结构：Mν̇+C(ν)ν+D(ν)ν=Bτ，地固匀速海流进入运动学。C 为反对称形式，阻尼耗散，双推进器输入限幅。这里是三自由度任务模型。", "",
              "相对归档 ARBoids WAM-V 源码，保留艇体参数与双推进器接口，但修正了源代码的速度旋转/随机艏摇累积语义，采用标准 C(ν) 与水相对体速度。不能宣称新动力学与归档源码逐位等价；历史 source_check 对旧 marine 实现的核验不能替代本版本证据。显式 Euler 子步只近似连续系统，扫掠监测对应每个线性积分段。", "",
              "下表区分源码默认值、场景显式值及物理生效范围；安全预测配置默认值直接读取源码，目标与场景范围直接读取冻结 JSON，实际训练配置由日志和 SHA256 追溯。", "",
              "目标速度单位 m/s、转率 rad/s、加速度 m/s²、时间 s、角度 rad。实际倍率为 L_agi × target.agility，作用于目标速度/转率/加速度及适用模式的机动频率；bearing_amplitude 按模式作用于正弦幅度或方位规避切向增益。真实轨迹敏感性见 no_dead_scenario_parameters 门禁，元数据与物理参数分开列明。", "",
              "| 参数 | 数值或范围 | 来源 |", "|---|---|---|"]
    lines.extend(f"| {r['parameter']} | {r['value']} | {r['source']} |" for r in result["parameters"])
    lines += ["", "## 模块映射与保留边界", "", "| 功能 | 当前入口 | 边界 |", "|---|---|---|",
              "| 统一物理时钟与 FSM | env/world.py | 只有 World.step 推进物理；分配与释放不传送艇体。 |",
              "| 三自由度模型与扫掠覆盖 | env/dynamics.py; env/geometry.py | 连续保持必须满足有效数量、环带和最大角隙；失败立即清零。 |",
              "| 全局安全 | env/safety.py | 全局速度投影结合转向/制动时间风险；批量候选执行真实 3-DoF 推力预测及同一目标/APF运动，再对替代动作检查所有艇/目标。经验性有限视野筛选，不是零碰撞定理。 |",
              "| 原低层结构 | control/sac.py | 保留 MOE、Gaussian Decision、Adapter、联合动作 twin-Q、SAC；观测/奖励按新任务重写。 |",
              "| ARBoids Mean Observation Embedding | control/sac.py:MeanObservationEmbedding | ego、Boids、邻居均值三分支；邻居掩码支持 3–6 艇。 |",
              "| ARBoids Decision / Adapter / Critic | control/sac.py | v2条件高斯融合分布、独立Decision/Adapter熵温度、联合动作双Q；保留512宽主干，不再采用v1独立加噪后裁剪的权重训练语义。 |",
              "| ARBoids Boids / curriculum | control/guidance.py; control/train.py | 分离、对齐、聚合、参考方位与目标速度前馈；目标机动倍率课程。 |",
              "| 融合、匹配与物理 rollout | control/controller.py; control/matching.py; control/rollout.py | 真实积分比较配置；未实现 Transformer/CEM 创新。 |",
              "| 事件调度与四基线 | scheduling/engine.py; scheduling/baselines.py; scheduling/alns.py | 启动/释放/周期/风险事件；GenericALNS 使用随机/最差/相关破坏、贪心/Regret-2 修复、轮盘赌历史评分和退火接受。实际算子及权重更新日志纳入门禁。 |",
              "| 解析调度估计 | scheduling/model_core.py; scheduling/calibration.py | 三个控制器种子的dev实测标定12个规模×机动档位，Beta收缩概率与实测剩余时长估计仅用于规划；所有格子的真实样本量及校准SHA可追溯，绝不推进物理时钟。 |",
              "| HeteroMRTA Attention / REINFORCE / CFM 历史适配 | baselines/archived_rl_scheduler/legacy_marine/attention.py; scheduler.py; upper_train.py; upper.pt | 只读参考归档；不再训练、不再适配 CFM。原始完整源码另保留于 refs/HeteroMRTA。 |",
              "", "## 数据 Schema 与重放", "",
              "Ch4 `usv-ch4-rollout-v1` 保存原状态、候选 π/λ、真实有限视野 rollout J、分项成本、可行性及前后状态身份。Ch5 `usv-ch5-efficacy-v1` 保存任务阶段、成员变化、真实未来确认/剩余时长或删失结果。两者均需要 JSON Schema 与语义校验，不能用解析效能填标签。快照包含六维艇状态、目标状态、时钟、FSM、保持计时、配置、RNG 和安全滤波状态。", "",
              "Ch4 同时保留 Top-K 与未筛选的随机方位匹配以覆盖高安全代价配置；fixed-early-times-v2 使用预先指定的 0/3/6/9/12 秒取样，不将过早终局回退为 C-dt 状态。同状态成本标准差仍按预先声明的 1e-3 相对阈值检验，H20与代价定义不变。Ch5 pressure-v1 在独立 train/development 数据中预注册绝对时限 30/60/120/180 秒和固定 H180，50%请求early、50%请求holding，每完整192设计块预定37.5%中途增援；实际阶段与增援比例按真实轨迹统计。holding等待到首次阈值或 min(30秒,时限/2)，哪项先到就取当前实际状态；过早终局保留unavailable原始轨迹，不回退C-dt，也不删正负标签来满足比例。", "",
              "pressure-v1 是任务时限分层数据设计，其样本频率不是自然任务风险概率。源场景SHA、配置后SHA、时限/阶段/增援arm/设计概率、observed_failure/right_censored/unavailable均可追溯。自然分布解析调度标定保持原dev任务时限和H180，显式拒绝pressure样本。样本量、组内信息量及失败/删失比例仍从实际JSONL自动计算，任何未满足项保持FAIL。", "",
              "pressure-v2 保留四个绝对时限、H180、阶段规则和物理，仅预注册边界加密槽序列 [30,30,30,60,120,180]：30秒层权重1/2，其他各1/6。每allocation block有288个分配槽、仍只有192个独特因子格；30秒格设计概率1/96，其他格1/288，单个分配槽概率1/288。规模/机动/阶段/arm继续平衡，正式数据使用新train种子；开发集的两份pressure-v1失败试验完整保留，不删除正负样本，也不将输入层加密后的频率解释为自然失败概率。实际使用协议和全部未完成取样核账见schema门禁的collection_accounting。", "",
              "评估 episode 为 `usv-foundation-evaluation-v1`；配套 NPZ 保存 time/state/target_pos/target_vel/assignments/hold/gaps/valid_counts/confirmed。`confirmation_checks` 区分 started_at、actual_completion_time 和 hold_required；τ 表示连续保持要求，不能改称预计到达时间。", "",
              "## 已知边界与后续研究", "",
              "v1.0 的简单场景保留为历史回归。v1.1 的 train/dev/eval 单独记录场景身份和冻结 SHA；参数审计自动核验分离性与冻结早于评测的时序，不能仅凭这些文件证明实验者从未使用后续 eval 反馈。实验决策过程以研究计划与运行日志为准。目标 APF 依赖艇的位置，同一初始场景下不同策略的内生目标轨迹可不同。", "",
              "当前基准初始安全，包含非均匀分布、同侧接近与航迹交叉以及不同机动能力/时限，不预设每个场景都可安全完成；没有海浪随机载荷或传感误差。目标完成时由外部接管、停留在完成位置并继续作为障碍。持续条件按每个 dt_sim 线性积分段检测，确认时间量化到积分边界，延迟不超过 dt_sim。预测筛选在有限时域内保持候选推力，实际执行仍按反馈滚动更新；该经验机制不构成真实海试安全保证。", "",
              "若配置模仿初始化，其真实物理采样和更新在日志中单独计数；进入 SAC 后没有教师损失。曲线的 step 0 是模仿初始化后、SAC 更新前的真实测量，不是未训练随机策略；平台期与学习提升门禁仍只使用后续真实 validation 记录。图表保留全部提供的早期和后期记录，不删除表现差的阶段。权重选择仅依据开发验证，冻结评测使用预先选定的同一主权重，不逐场替换 checkpoint。", "",
              "未实现后续两个创新方向：Transformer/CEM 配置学习，以及 Set Transformer 效能模型/三类自定义 ALNS 算子。当前规则和通用 ALNS 是工程基线。经验平台期、有限批次高成功率和安全滤波均不构成最优性或全局安全证明。", "",
              "## 复现与校验", "", "实际输入路径、命令、日志摘要及 SHA256 见下列文件。生成器不会补跑或臆测任何检查。", "",
              "- [完整机器可读报告](report.json)", "- [门禁 JSON](acceptance_gates.json)", "- [SHA256 清单](checksums.json)", "- [SHA256 文本](checksums.sha256)", "",
              "```bash", result["command"], "```", ""]
    (output / "FOUNDATION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def scenario_parameter_gate(audit_path, dev_dataset, eval_dataset, inputs):
    errors = []
    audit = read_json(audit_path) if audit_path and Path(audit_path).is_file() else {}
    if audit_path and Path(audit_path).is_file():
        inputs.add(Path(audit_path).resolve())
    motion = {row.get("parameter"): row for row in audit.get("motion_tests", [])}
    if not audit.get("motion_tests") or any(row.get("pass") is not True for row in audit.get("motion_tests", [])):
        errors.append("Every applicable parameter/mode sensitivity test must pass")
    for key in ("agility", "bearing_amplitude", "mode"):
        value = motion.get(key, {}).get("trajectory_delta_norm")
        if not finite(value) or value <= 1e-8:
            errors.append(f"No measured motion sensitivity for {key}")
    if not audit.get("parameter_consumers") or audit.get("unused_physical_fields") != []:
        errors.append("All physical parameters need an explicit consumed-field audit")
    if audit.get("unknown_fields_rejected") is not True:
        errors.append("Unknown physical fields must be rejected rather than silently unused")
    manifests = {}
    for split, folder in (("dev", dev_dataset), ("eval", eval_dataset)):
        manifest = Path(folder) / "manifest.json" if folder else None
        if manifest is None or not manifest.is_file():
            errors.append(f"Missing independent {split} manifest")
        else:
            inputs.add(manifest.resolve())
            manifests[split] = read_json(manifest)
    overlap = []
    if len(manifests) == 2:
        identities = {}
        for split, manifest in manifests.items():
            rows = [row for group in manifest.get("groups", []) for row in group.get("scenes", [])]
            identities[split] = {row["sha256"] for row in rows}
            if not rows:
                errors.append(f"Empty {split} scene manifest")
        overlap = sorted(identities["dev"] & identities["eval"])
        if overlap:
            errors.append("Dev/eval scene contents overlap")
    if audit.get("dev_eval_disjoint") is not True or audit.get("eval_frozen_before_evaluation") is not True:
        errors.append("Missing verified seed separation and before-evaluation freeze provenance")
    return gate("FAIL" if errors else "PASS", "Measured target-parameter sensitivities, consumed-field contract, rejected unknown fields and independently frozen dev/eval scenes.",
                errors=errors, audit=audit, overlap=overlap)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, action="append", default=[], help="Measured evaluation output directory; repeat for independent runs")
    parser.add_argument("--training", type=Path, action="append", default=[], help="Training directory with config/train/validation/summary; repeat per seed")
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/benchmarks_v11/eval")
    parser.add_argument("--dev-dataset", type=Path, default=ROOT / "data/benchmarks_v11/dev")
    parser.add_argument("--scenario-audit", type=Path, help="Executed target sensitivity/field-consumer audit evidence")
    parser.add_argument("--ch4", type=Path)
    parser.add_argument("--ch5", type=Path)
    parser.add_argument("--checks", type=Path, help="Actual external command records, not requested checks")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-trajectory-pages", type=int, default=48)
    parser.add_argument("--skip-figures", action="store_true")
    parser.add_argument("--hash-all-evidence", action="store_true", help="Also hash every referenced evaluation trajectory and event log")
    parser.add_argument("--fail-on-incomplete", action="store_true", help="Exit 2 unless every mandatory gate passes")
    args = parser.parse_args(argv)
    if args.max_trajectory_pages < 0:
        parser.error("--max-trajectory-pages must be nonnegative")
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    inputs = {Path(__file__).resolve()}
    expected, dataset_errors, dataset_digest = load_dataset(args.dataset, inputs)
    records, errors, manifests = load_evaluations(args.evaluation, inputs)
    gates, cells = inspect_evaluations(records, manifests, expected, dataset_digest, errors, inputs)
    gates["frozen_dataset_manifest"] = gate("FAIL" if dataset_errors and dataset_digest else "MISSING" if dataset_errors else "PASS", "All six groups have 100 frozen scene identities.", errors=dataset_errors, sha256=dataset_digest)
    per_seed, pooled = summarize_cells(cells)
    gates.update(performance_gates(per_seed, gates))
    runs = load_training(args.training, inputs)
    required_seeds = gates["single_complete_grid"].get("seeds", [])
    gates["empirical_training_plateau"] = training_gate(runs, required_seeds, records)
    gates["ch4_schema_and_real_labels"] = check_dataset_schema(args.ch4, "ch4", inputs)
    gates["ch5_schema_and_real_labels"] = check_dataset_schema(args.ch5, "ch5", inputs)
    gates.update(external_checks(args.checks, inputs))
    gates["no_dead_scenario_parameters"] = scenario_parameter_gate(args.scenario_audit, args.dev_dataset, args.dataset, inputs)
    from data.foundation_gates import anti_degeneracy_gates
    ch4_rows = read_jsonl(Path(args.ch4) / "dataset.jsonl") if args.ch4 else []
    ch5_rows = read_jsonl(Path(args.ch5) / "dataset.jsonl") if args.ch5 else []
    gates.update(anti_degeneracy_gates(records, per_seed, runs, gates, ch4_rows, ch5_rows))
    from scripts.audit_release_evidence import audit_release_evidence
    release_audit = audit_release_evidence(args.evaluation, args.training, args.ch5)
    audit_output = output / "release_evidence_audit.json"
    write_json(audit_output, release_audit)
    inputs.add(audit_output.resolve())
    apply_release_audit(gates, release_audit)
    training_pdf, trajectory_pdf, selections = None, None, []
    figure_errors = []
    if not args.skip_figures:
        try:
            training_pdf = plot_training(runs, output)
            trajectory_pdf, selections = plot_trajectories(records, output, inputs, args.max_trajectory_pages)
        except Exception as exc:
            figure_errors.append(f"Figure generation failed: {type(exc).__name__}: {exc}")
    gates["measured_report_figures"] = gate("FAIL" if figure_errors else "PASS" if training_pdf and trajectory_pdf else "MISSING", "Training curves and representative trajectories must come from supplied measured logs.", errors=figure_errors, training_curves=bool(training_pdf), trajectories=bool(trajectory_pdf), skipped=args.skip_figures)
    mandatory_statuses = [value["status"] for value in gates.values() if value["mandatory"]]
    overall = "FAIL" if "FAIL" in mandatory_statuses else "MISSING" if "MISSING" in mandatory_statuses else "PASS"
    diagnostics = []
    for method in sorted({row['method'] for row in records if row['mode'] == 'single'}):
        measured = [row for row in records if row['mode'] == 'single' and row['method'] == method]
        weights = [row['fusion_weight_mean'] for row in measured if finite(row.get('fusion_weight_mean'))]
        maxima = [row['fusion_weight_max'] for row in measured if finite(row.get('fusion_weight_max'))]
        interventions = [row['safety_interventions'] for row in measured if finite(row.get('safety_interventions'))]
        diagnostics.append(dict(method=method, episodes=len(measured),
                                fusion_weight_episode_mean=float(np.mean(weights)) if weights else None,
                                fusion_weight_max=float(max(maxima)) if maxima else None,
                                safety_interventions_episode_mean=float(np.mean(interventions)) if interventions else None,
                                **{key + "_episode_mean": statistics(r.get(key) for r in measured)["mean"] for key in
                                   ("safety_filter_calls", "safety_rejections", "safety_prediction_calls", "safety_predicted_candidates", "safety_risk_activations", "safety_infeasible_predictions")}))
    result = {"schema": "usv-foundation-report-v1", "foundation_version": "v1.1-foundation", "generated_at_utc": datetime.now(timezone.utc).isoformat(),
              "overall_status": overall, "gates": gates, "per_seed": per_seed, "pooled": pooled,
              "coincident_multi_methods": coincident_multi_methods(records),
              "evaluation_manifests": manifests, "training": [{k: v for k, v in run.items() if k not in {"log", "validation"}} for run in runs],
              "controller_diagnostics": diagnostics,
              "parameters": parameter_rows(args.dataset), "figures": {"training_curves": str(training_pdf) if training_pdf else None, "trajectories": str(trajectory_pdf) if trajectory_pdf else None, "selection": selections},
              "command": "python -X utf8 scripts/build_foundation_report.py " + " ".join(str(x) for x in (argv if argv is not None else sys.argv[1:])),
              "interpretation": {"main_control_method": "ARBoids", "performance_gate_each_seed": True, "boids_repeats_are_independent_training": False, "SAC_controller_roles": {role: sum(r.get("controller_role", "unspecified") == role for r in records if r.get("method") == "SAC") for role in sorted({r.get("controller_role", "unspecified") for r in records if r.get("method") == "SAC"})}, "untouched_test_claim": False, "mathematical_convergence_claim": False, "safety_theorem_claim": False, "planning_estimates_are_physical_labels": False}}
    write_json(output / "report.json", result)
    write_json(output / "acceptance_gates.json", {"schema": "usv-foundation-gates-v1", "overall_status": overall, "generated_at_utc": result["generated_at_utc"], "gates": gates})
    markdown_report(result, output)
    for folder in ("env", "control", "scheduling", "baselines", "scripts", "data", "tests", "figures"):
        inputs.update(path.resolve() for path in (ROOT / folder).rglob("*.py"))
    # The root FOUNDATION_REPORT is a publication copy of this output, not an
    # input. Hashing its previous contents would create a stale self-reference.
    for name in ("source_manifest.json", "FOUNDATION_README.md", "foundation.py", "evaluate_foundation.py", "test_data_contracts.py", "requirements.txt"):
        if (ROOT / name).is_file():
            inputs.add((ROOT / name).resolve())
    if args.hash_all_evidence:
        for record in records:
            for field in ("trajectory", "events"):
                if record.get(field):
                    path = resolve_record_path(record["_root"], record[field])
                    if path.is_file():
                        inputs.add(path.resolve())
    inputs.update(path.resolve() for path in output.rglob('*') if path.name not in {"checksums.json", "checksums.sha256"} and path.is_file())
    checksums = [{"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size} for path in sorted(inputs) if path.is_file()]
    write_json(output / "checksums.json", {"algorithm": "SHA256", "scope": "source, supplied metadata/logs/checkpoints, generated outputs and plotted trajectories; all referenced raw evaluation evidence only with --hash-all-evidence", "all_evaluation_evidence_hashed": args.hash_all_evidence, "files": checksums})
    (output / "checksums.sha256").write_text("".join(f"{row['sha256']}  {row['path']}\n" for row in checksums), encoding="utf-8")
    print(json.dumps({"report": str(output / "FOUNDATION_REPORT.md"), "overall_status": overall, "episodes": len(records), "mandatory_failed": [name for name, value in gates.items() if value["mandatory"] and value["status"] == "FAIL"], "mandatory_missing": [name for name, value in gates.items() if value["mandatory"] and value["status"] == "MISSING"]}, ensure_ascii=False))
    return 2 if args.fail_on_incomplete and overall != "PASS" else 0


if __name__ == "__main__":
    raise SystemExit(main())
