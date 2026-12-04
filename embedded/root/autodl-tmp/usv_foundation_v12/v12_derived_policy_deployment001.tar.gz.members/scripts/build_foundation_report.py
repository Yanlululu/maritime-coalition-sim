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
        "fusion": ("fusion_weight_non_collapse", "single_target_goldilocks_zone"),
        "provenance": ("evaluation_provenance", "empirical_training_plateau", "shared_multi_controller"),
        "trajectories": ("evaluation_records", "physical_holding_duration"),
        "reinforcement": ("multi_target_goldilocks_and_separation",),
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


def load_high_subset_library(dataset, inputs):
    """Read actual frozen target tiers; never infer a high-case count."""
    from data.scenarios import benchmark_scenes
    result = {group: {} for group in SINGLE_GROUPS}
    try:
        for entry, scene in benchmark_scenes(dataset, list(SINGLE_GROUPS)):
            group = f"{scene['n_usv']}_{scene['n_targets']}"
            tier = scene['targets'][0]['difficulty']
            if scene['n_targets'] != 1 or scene['design']['difficulty'] != tier:
                raise ValueError('Frozen single-target difficulty disagrees with its actual target')
            if scene['seed'] in result[group]:
                raise ValueError('Duplicate frozen paired target seed within a scale')
            result[group][scene['seed']] = dict(target_tier=tier, sha256=entry['sha256'])
            inputs.add((Path(dataset)/entry['path']).resolve())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result['__errors__'] = [str(exc)]
    return result


def inspect_evaluations(records, manifests, expected, dataset_digest, load_errors, inputs):
    errors, category_errors, hold_errors, provenance_errors, duplicates = list(load_errors), [], [], [], []
    from data.records import implementation_fingerprint
    implementation = implementation_fingerprint(ROOT)
    for manifest in manifests:
        if manifest.get('definition',{}).get('implementation') != implementation:
            provenance_errors.append('Evaluation source implementation differs from the packaged source: '+manifest.get('root','unknown'))
    confirmations = 0
    seen = set()
    checkpoints = {}
    checked_checkpoint_files = {}
    for record in records:
        label = record.get("_path", "episode")
        if record.get('foundation_version') != 'v1.2-foundation': provenance_errors.append(label+': non-v1.2 episode')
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
        from data.records import validate_execution_policy
        try:
            validate_execution_policy(record,definition)
        except ValueError as exc:
            provenance_errors.append(f'{label}: {exc}')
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
                     "common_idle_vessel_steps": sum(r.get('idle_override_vessel_steps',0) for r in episodes),
                     "mean_active_coalition_size": statistics(r.get("mean_active_coalition_size") for r in episodes),
                     "wait_for_crew_count": sum(r.get("wait_for_crew_count", 0) for r in episodes),
                     "wait_for_crew_seconds": sum(r.get("wait_for_crew_seconds", 0.) for r in episodes),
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
                raise ValueError("Initial validation must identify the actual declared initialization, pre-RL step-zero measurement")
            if not any(row.get("event") == "initial_validation" for row in validation):
                validation = [initial, *validation]
        if not config:
            config = next((row.get("settings", {}) for row in log if row.get("event") in {"start", "resume"}), {})
        for name in ("config.json", "provenance.json", "summary.json", "train.jsonl", "validation.jsonl", "initial_validation.json", "initial.pt", "lower.pt", "best.pt", "stable_best.pt", "selection.json"):
            if (directory / name).is_file():
                inputs.add((directory / name).resolve())
        runtime = [{key: value for key, value in row.items() if key not in {"settings"}} for row in log if row.get("event") in {"start", "resume"}]
        compact_validation = [{key: value for key, value in row.items() if key != "records"} for row in validation]
        selection_path = directory / 'selection.json'
        selection = read_json(selection_path) if selection_path.is_file() else None
        selected_step = (selection or {}).get('validation', {}).get('step')
        selection_identity = {}
        if type(selected_step) is int and selected_step >= 0:
            source_checkpoint = directory/'checkpoints'/f'validation_{selected_step:09d}.pt'
            selected_checkpoint = directory/'stable_best.pt'
            for checkpoint in (source_checkpoint, selected_checkpoint):
                if checkpoint.is_file(): inputs.add(checkpoint.resolve())
            selection_identity = dict(step=selected_step,
                validation_checkpoint_sha256=sha256(source_checkpoint) if source_checkpoint.is_file() else None,
                stable_checkpoint_sha256=sha256(selected_checkpoint) if selected_checkpoint.is_file() else None)
        derived_rows, derived_evidence, derived_error = [], None, None
        if config.get('observer_protocol'):
            derived_rows = read_jsonl(directory/'averaged_validation.jsonl')
            for name in ('averaged_validation.jsonl','averaged_policy_summary.json','random_initial_validation.json'):
                if (directory/name).is_file(): inputs.add((directory/name).resolve())
            from scripts.averaged_policy_evidence import verify_final_average
            try:
                derived_evidence = verify_final_average(directory)
                inputs.update(Path(p).resolve() for p in derived_evidence['evidence_files'])
            except (ValueError, KeyError, FileNotFoundError) as exc:
                derived_error = {'status':'MISSING' if isinstance(exc, FileNotFoundError) else 'FAIL', 'error':str(exc)}
        selected_path = (Path(derived_evidence['path']) if derived_evidence else None) if config.get('observer_protocol') else directory/'stable_best.pt'
        runs.append({"root": str(directory), "seed": config.get("seed"), "baseline": config.get("baseline", "ARBoids"), "config": config, "summary": summary, "selection": selection,
                     "selected_policy_path":str(selected_path) if selected_path and selected_path.is_file() else None,
                     "derived_policy_evidence":derived_evidence, "derived_policy_error":derived_error,
                     "derived_development_history":[{k:v for k,v in row.items() if k != 'records'} for row in derived_rows],
                     "random_initial_validation":read_json(directory/'random_initial_validation.json') if (directory/'random_initial_validation.json').is_file() else None,
                     "selection_checkpoint_identity": selection_identity, "runtime_metadata": runtime, "development_history": compact_validation, "log": log, "validation": validation})
    return runs


def measured_plateau(run):
    # Independently reproduce the declared control.train.empirical_plateau
    # receipt and stable-window selection, without importing/running a learner.
    config, summary = run['config'], run['summary']
    if config.get('observer_protocol'):
        error = run.get('derived_policy_error')
        if error:
            return gate(error['status'], 'The fixed final parameter-mean policy is not yet eligible.', seed=run['seed'], error=error['error'])
        verified = run.get('derived_policy_evidence')
        if not verified:
            return gate('MISSING', 'No verified final-average physical evidence.', seed=run['seed'])
        return gate('PASS', 'Fixed final Actor mean: exact tensor provenance and independent physical plateau verified; raw training remains separately reported.',
                    seed=run['seed'], policy_kind=verified['kind'], empirical_plateau=verified['empirical_plateau'],
                    raw_actor_empirical_plateau=verified['raw_actor_empirical_plateau'], mathematical_convergence_claim=False)
    required = ('plateau_window','plateau_min_steps','plateau_min_updates','plateau_success_threshold',
                'plateau_max_collision_rate','plateau_success_span','plateau_return_rtol','plateau_time_rtol')
    if any(not finite(config.get(key)) for key in required):
        return gate('MISSING','Original registered plateau settings are incomplete.',seed=run['seed'])
    if config['plateau_window'] != 5 or any(type(config[key]) is not int or config[key] < 0 for key in ('plateau_min_steps','plateau_min_updates')):
        return gate('FAIL','Require the registered five-point window and nonnegative integer RL minima.',seed=run['seed'])
    all_rows = [r for r in run['validation'] if r.get('event') == 'validation']
    compact = [{key:value for key,value in row.items() if key not in {'records','empirical_plateau'}} for row in all_rows]
    rows = [r for r in all_rows if r.get('final_curriculum') is True]
    if len(rows) < 5:
        return gate('MISSING','Five actual final-curriculum validation points are required.',seed=run['seed'],eligible_points=len(rows))
    if (any(type(r.get('step')) is not int or type(r.get('SAC_updates')) is not int or r['step']<0 or r['SAC_updates']<0 for r in all_rows) or
        any(b['step']<=a['step'] or b['SAC_updates']<a['SAC_updates'] for a,b in zip(all_rows,all_rows[1:]))):
        return gate('FAIL','Actual validation steps/updates are missing, duplicated or nonmonotone.',seed=run['seed'])
    if any(not all(finite(r.get(key)) for key in ('episodes','collisions','safe_completion_rate','mean_return')) or r['episodes']<=0 or
           (r.get('success_mean_completion_s') is not None and not finite(r['success_mean_completion_s'])) or len(r.get('records',[]))!=r['episodes'] for r in rows):
        return gate('FAIL','Validation aggregates, per-episode counts or finite measurements are incomplete.',seed=run['seed'])

    def receipt(eligible):
        window=eligible[-5:]
        success=np.asarray([r['safe_completion_rate'] for r in window])
        collision=np.asarray([r['collisions']/r['episodes'] for r in window])
        returns=np.asarray([r['mean_return'] for r in window])
        times=[r['success_mean_completion_s'] for r in window]
        return_span=float(np.ptp(returns)/max(1.,abs(float(returns.mean()))))
        time_span=None if any(t is None for t in times) else float(np.ptp(times)/max(1.,float(np.mean(times))))
        checks={'success_floor':bool(success.min()>=config['plateau_success_threshold']),
                'collision_ceiling':bool(collision.max()<=config['plateau_max_collision_rate']),
                'success_stability':bool(np.ptp(success)<=config['plateau_success_span']),
                'return_stability':bool(return_span<=config['plateau_return_rtol']),
                'completion_time_stability':bool(time_span is not None and time_span<=config['plateau_time_rtol']),
                'minimum_rl_steps':window[-1]['step']>=config['plateau_min_steps'],
                'minimum_rl_updates':window[-1]['SAC_updates']>=config['plateau_min_updates']}
        met=all(checks.values())
        return dict(met=met,status='empirical_plateau' if met else 'not_stable',window=5,eligible_points=len(eligible),
                    mathematical_convergence_claim=False,checks=checks,first_step=window[0]['step'],last_step=window[-1]['step'],
                    minimum_success_rate=float(success.min()),maximum_collision_rate=float(collision.max()),
                    success_rate_span=float(np.ptp(success)),return_relative_span=return_span,completion_time_relative_span=time_span)

    def rank(row):
        time=row['success_mean_completion_s']
        return row['safe_completion_rate'], -row['collisions']/row['episodes'], -time if time is not None else -math.inf

    expected_selection=None
    for end in range(5,len(rows)+1):
        window_receipt=receipt(rows[:end])
        if window_receipt['met']:
            winner=max(rows[end-5:end],key=rank)
            winner={key:value for key,value in winner.items() if key not in {'records','empirical_plateau'}}
            if expected_selection is None or rank(winner)>rank(expected_selection['validation']):
                expected_selection=dict(checkpoint='stable_best.pt',validation=winner,plateau_window=window_receipt,
                                        criterion='success, fewer collisions, shorter successful time')
    observed=receipt(rows)
    last=all_rows[-1]
    identity=run.get('selection_checkpoint_identity',{})
    consistency={'summary_matches_last_validation':summary.get('step')==last['step'] and summary.get('SAC_updates')==last['SAC_updates'],
                 'summary_validation_history_matches':summary.get('validation_history')==compact,
                 'summary_plateau_matches':summary.get('empirical_plateau')==observed,
                 'last_validation_plateau_matches':last.get('empirical_plateau')==observed,
                 'actual_SAC_updates':last['SAC_updates']>0,
                 'summary_and_selection_match_replayed_choice':expected_selection is not None and summary.get('stable_selection')==expected_selection and run.get('selection')==expected_selection,
                 'selected_checkpoint_name':summary.get('selected_checkpoint')=='stable_best.pt',
                 'selected_snapshot_matches_validation':expected_selection is not None and identity.get('step')==expected_selection['validation']['step'] and
                    bool(identity.get('stable_checkpoint_sha256')) and identity.get('stable_checkpoint_sha256')==identity.get('validation_checkpoint_sha256')}
    checks={**observed['checks'],**consistency}
    return gate('PASS' if all(checks.values()) else 'FAIL','Independently verified five-point plateau, registered RL minima, full validation history and exact stable-window checkpoint choice; not a convergence proof.',
                seed=run['seed'],steps=[r['step'] for r in rows[-5:]],updates=[r['SAC_updates'] for r in rows[-5:]],checks=checks,
                registered_minimum_steps=config['plateau_min_steps'],registered_minimum_updates=config['plateau_min_updates'],
                reconstructed_plateau=observed,reconstructed_selection=expected_selection,stopping_reason=summary.get('stopping_reason'))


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


def validate_formal_data_controller(record, accepted_checkpoint_sha256):
    """Smoke's rule-only labels cannot stand in for main trained-policy data."""
    from data.records import validate_execution_policy
    validate_execution_policy(record)
    if (record.get('baseline') != 'ARBoids' or not record.get('checkpoint_sha256') or
        record['checkpoint_sha256'] not in accepted_checkpoint_sha256):
        raise ValueError('Formal data require a frozen main ARBoids checkpoint, not Boids, a pilot or an old controller')


def check_dataset_schema(directory, kind, inputs, accepted_checkpoint_sha256=()):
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
    from data.records import implementation_fingerprint
    collection_manifest=directory/'manifest.json'
    collection_definition=read_json(collection_manifest).get('definition',{}) if collection_manifest.is_file() else {}
    if collection_definition.get('implementation') != implementation_fingerprint(ROOT):
        errors.append('Collection implementation does not match current packaged source')
    from data.records import validate_execution_policy
    try:
        validate_execution_policy(collection_definition)
    except ValueError as exc:
        errors.append(str(exc))
    design_by_state = {}
    if kind == 'ch5':
        try:
            from data.acquisition import select_natural_design
            from data.scenarios import benchmark_scenes
            from data.records import canonical_json
            collection = read_json(directory/'manifest.json')['definition']
            source_root = Path(collection['scenario_dataset'])
            source_manifest = source_root/'manifest.json'
            if collection.get('split')!='train' or read_json(source_manifest).get('split')!='train': raise ValueError('Final Ch5 requires the declared frozen train source population')
            if sha256(source_manifest)!=collection['source_dataset_manifest_sha256']: raise ValueError('Natural source library identity changed')
            sources=list(benchmark_scenes(source_root,['6_1']))
            proposal=dict(zip(('low','medium','high'),collection['tier_proposal'])) if collection.get('tier_proposal') else None
            selected=select_natural_design(sources,states=collection['states'],seed=collection['design_seed'],tier_proposal=proposal)
            declared=[{key:item[key] for key in ('source_scene_sha256','sampling_design')} for item in selected]
            if hashlib.sha256(canonical_json(declared)).hexdigest()!=collection['acquisition_design_sha256'] or read_json(directory/'acquisition_design.json')!=declared:
                raise ValueError('Predeclared outcome-blind population/proposal design differs from recorded design')
            design_by_state={f'state-{index:06d}':item for index,item in enumerate(selected)}
            inputs.add(source_manifest.resolve())
            for entry,_ in sources: inputs.add((source_root/entry['path']).resolve())
        except (KeyError,ValueError,TypeError,OSError) as exc:
            errors.append('Natural population audit: '+str(exc))
    audited_ch4_states = set()
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            count += 1
            try:
                row = json.loads(line)
                validator.validate(row)
                validate(row)
                validate_execution_policy(row,collection_definition)
                validate_formal_data_controller(row, accepted_checkpoint_sha256)
                snapshot = resolve_record_path(directory, row["snapshot"])
                if not snapshot.is_file():
                    raise ValueError("referenced exact starting snapshot is missing")
                inputs.add(snapshot.resolve())
                if kind == "ch4":
                    if row['state_hash_before'] not in audited_ch4_states:
                        audit_ch4_snapshot(directory, row)
                        audited_ch4_states.add(row['state_hash_before'])
                if kind == "ch5":
                    from data.acquisition import unchanged_natural_scene
                    expected_item=design_by_state[row['state_id']]
                    if row['sampling_design']!=expected_item['sampling_design'] or row['source_scene_sha256']!=expected_item['source_scene_sha256']:
                        raise ValueError('Labeled future differs from its preregistered source/context/probability')
                    unchanged_natural_scene(expected_item['source_scene'],read_json(snapshot)['scene'])
                    for name in ("trajectory", "warmup_trajectory", "events"):
                        trajectory = resolve_record_path(directory, row[name])
                        inputs.add(trajectory.resolve())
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
        inputs.update(path.resolve() for path in directory.rglob("*") if path.is_file())
        summary = read_json(summary_path)
        integrity = None
        try:
            from data.collecting import collection_integrity
            integrity, _ = collection_integrity(directory, require_complete=True, verify_aggregate=True)
        except (KeyError, TypeError, ValueError, OSError) as exc:
            errors.append("Prospective collection completeness: " + str(exc))
        if summary.get("labels") != count or summary.get("dataset_sha256") != sha256(path):
            errors.append("Collection label count or dataset SHA256 disagrees with measured JSONL")
        attempts = summary.get("samples", [])
        unavailable = [marker for marker in attempts if marker.get("status") != "collected"]
        accounting = {"completed_attempts": len(attempts), "unavailable_attempts": len(unavailable),
                      "unavailable_terminal_outcomes": {}, "sampling_protocol": None,
                      "prospective_integrity": integrity}
        if summary.get("states") != len(attempts) or summary.get("skipped_states") != len(unavailable):
            errors.append("Collection attempt/unavailable accounting does not match its retained markers")
        for marker in unavailable:
            details = marker.get("details", {})
            if kind == "ch5":
                expected = design_by_state.get(Path(marker.get("records", "")).stem)
                if (expected is None or details.get("sampling_design") != expected["sampling_design"] or
                        details.get("source_scene_sha256") != expected["source_scene_sha256"]):
                    errors.append("Unavailable Ch5 attempt differs from its preregistered source/context")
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
            if kind == "ch5":
                audit = summary.get("sampling_audit", {})
                accounting["sampling_audit"] = audit
                if (audit.get("all_completed_attempts_accounted_for") is not True or
                        audit.get("all_requested_attempts_completed") is not True or
                        audit.get("labeled_attempts") != count or audit.get("unavailable_attempts") != len(unavailable)):
                    errors.append("Natural protocol must account for every requested attempt without hiding unavailable landmarks")
                ledger = resolve_record_path(directory, audit.get("unavailable_ledger", "__missing_unavailable_ledger__"))
                if not ledger.is_file() or sha256(ledger) != audit.get("unavailable_ledger_sha256") or len(read_jsonl(ledger)) != len(unavailable):
                    errors.append("Natural protocol unavailable ledger is absent or damaged")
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
    from scripts.check_foundation import tested_source_hashes
    current_source = document.get('source_unchanged_during_checks') is True and document.get('tested_source_sha256') == tested_source_hashes()
    inputs.update((ROOT/name).resolve() for name in tested_source_hashes())
    if isinstance(supplied, dict):
        supplied = [{"name": key, **value} for key, value in supplied.items()]
    result = {}
    for name, aliases in (("pytest", {"pytest"}), ("smoke", {"smoke", "linux_smoke"})):
        rows = [row for row in supplied if row.get("name") in aliases]
        if not rows:
            result[name] = gate("MISSING", "No executed check record supplied; the report generator does not run this check.")
            continue
        errors, missing = [], []
        if not current_source: errors.append('Checks are not bound to the unchanged current tested source')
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
                if name == 'pytest':
                    from scripts.check_foundation import junit_counts
                    junit=resolve_record_path(Path(path).parent,row.get('junit','__missing__'))
                    if not junit.is_file() or sha256(junit)!=row.get('junit_sha256'): errors.append('Missing/damaged actual JUnit')
                    else:
                        inputs.add(junit.resolve()); counts=junit_counts(junit)
                        if counts != row.get('test_counts') or not counts['lean_gate_passed']: errors.append('Require 40–60 collected/passed tests and zero skips')
                if name == 'smoke':
                    smoke=resolve_record_path(Path(path).parent,row.get('smoke_json','__missing__'))
                    if not smoke.is_file() or sha256(smoke)!=row.get('smoke_sha256') or read_json(smoke).get('status')!='PASS': errors.append('Missing/damaged actual smoke result')
                    else: inputs.add(smoke.resolve())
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
                    axes[0, 1].plot(*zip(*points), marker="o", ms=3, label='Raw: '+label, color=color)
                derived = [(r['step'], r[key]/r['episodes'] if key == 'collisions' else r[key])
                           for r in run.get('derived_development_history', []) if finite(r.get(key)) and r.get('episodes', 0)>0]
                if derived:
                    axes[0, 1].plot(*zip(*derived), '--', marker='s', ms=2, label='Parameter mean: '+label, color=color)
            random_initial = run.get('random_initial_validation')
            if random_initial:
                axes[0, 1].scatter([0], [random_initial['safe_completion_rate']], marker='D', s=28,
                                  color='black', label='Random, before BC')
            points = [(r["step"], r["success_mean_completion_s"]) for r in validation if finite(r.get("success_mean_completion_s"))]
            if points:
                axes[1, 0].plot(*zip(*points), "o-", ms=3, color="#009E73", label="Successful validation episodes only")
                axes[1, 0].set_ylim(0, max(t for _, t in points) * 1.1)
                axes[1, 0].ticklabel_format(axis="y", style="plain", useOffset=False)
            derived_times = [(r['step'],r['success_mean_completion_s']) for r in run.get('derived_development_history', [])
                             if finite(r.get('success_mean_completion_s'))]
            if derived_times:
                axes[1, 0].plot(*zip(*derived_times), '--', color='#CC79A7', label='Parameter mean, actual successes')
                axes[1, 0].set_ylim(0, max(t for _,t in points+derived_times)*1.1)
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
            initial_phase = next((row.get('initialization_phase', 'unspecified') for row in validation if row.get('event') == 'initial_validation'), 'missing initial receipt')
            fig.suptitle(f"{run['baseline']} training seed {run['seed']} | measured logs; budget is not convergence\nStep 0: {initial_phase}; subsequent points after RL")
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
    full_thrust_speed = (-LINEAR_DRAG[0] + np.sqrt(LINEAR_DRAG[0] ** 2 + 8 * QUADRATIC_DRAG[0] * TAU_MAX)) / (2 * QUADRATIC_DRAG[0])
    rows.append({"parameter": "full-thrust surge equilibrium (m/s)", "value": float(full_thrust_speed),
                 "source": "env.dynamics: zero sway/yaw/current; two equal maximum thrusts, not a policy speed command"})
    rows.extend({"parameter": name, "value": value, "source": "control.constants"} for name, value in (
        ("ego features", EGO_DIM), ("neighbor features", NEIGHBOR_DIM), ("Boids features", BOIDS_FEATURES),
        ("maximum same-coalition neighbors", MAX_NEIGHBORS), ("policy/critic hidden width", WIDTH)))
    rows.extend([{"parameter": "role frame", "value": "target motion front; clockwise k; member-to-role permutation", "source": "control.observations.ROLE_FRAME"},
                 {"parameter": "pure SAC observation", "value": "physical67; no Boids force/action/teacher", "source": "control.features"},
                 {"parameter": "safety prediction model", "value": "current observable states; constant-velocity targets; <=0.5s single reactive projection", "source": "env.safety; audited at runtime"}])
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
    # Expose rule-controller settings separately from the vessel's physical limits.
    guidance_source = ast.parse((ROOT / "control/guidance.py").read_text(encoding="utf-8"))
    guidance_defaults = {}
    for node in ast.walk(guidance_source):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get" and len(node.args) >= 2 and isinstance(node.args[0], ast.Constant) and str(node.args[0].value).startswith("boids_"):
            try:
                value = ast.literal_eval(node.args[1])
            except (ValueError, TypeError):
                value = ast.unparse(node.args[1])
            guidance_defaults[node.args[0].value] = value
    rows.extend({"parameter": key, "value": value, "source": "control.guidance config fallback read from source"}
                for key, value in sorted(guidance_defaults.items()))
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
            for key, default in sorted(guidance_defaults.items()):
                if finite(default):
                    values = [scene['config'].get(key, default) for scene in scenes]
                    if all(finite(value) for value in values):
                        rows.append({'parameter': 'effective frozen controller '+key, 'value': [min(values), max(values)],
                                     'source': 'supplied scene override or control.guidance numeric fallback'})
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


def high_capability_table(value):
    high = value.get('high_tier', {})
    audit = high.get('paired_subset_audit', {})
    lines = ["高机动 ARBoids 自身3→5能力梯度（保留4、6艘边际结果）：", "",
             f"判定：{value.get('status','MISSING')}。冻结共同案例数：{audit.get('frozen_case_count','缺失')}；其中实际高机动独立案例数：{audit.get('independent_high_case_count','缺失')}；训练种子：{high.get('seeds',[])}。配对子集身份校验：{'PASS' if high.get('passed') else 'FAIL'}。", "",
             "每个种子先计算成功条件完成时间，再对三个种子等权取均值与样本标准差；任一种子没有成功时间时，跨种子时间不可估计，不能删去该种子后通过时间门禁。", "",
             "|规模|种子|高机动n|安全完成数|碰撞数|安全率|碰撞率|成功时间n|成功时间均值/中位数/SD(s)|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for row in high.get('per_seed', []):
        lines.append(f"|{row['group']}|{row['seed']}|{row['n']}|{row['safe']}|{row['collisions']}|{fmt(row['safe_rate'])}|{fmt(row['collision_rate'])}|{row['success_time_n']}|{fmt(row['success_time_mean_s'])}/{fmt(row['success_time_median_s'])}/{fmt(row['success_time_std_s'])}|")
    lines += ["", "|规模|独立高机动案例|三种子总回合|安全率均值±SD|碰撞率均值±SD|种子成功时间均值±SD(s)|", "|---|---:|---:|---:|---:|---:|"]
    for size, row in sorted(high.get('equal_seed_by_size',{}).items(), key=lambda item:int(item[0])):
        safe, collision, duration = row['safe_rate'], row['collision_rate'], row['success_time_s']
        lines.append(f"|{size}/1|{row['independent_high_cases']}|{row['n']}|{fmt(safe['mean'])} ± {fmt(safe['std'])}|{fmt(collision['mean'])} ± {fmt(collision['std'])}|{fmt(duration['mean'])} ± {fmt(duration['std'])}|")
    if high.get('errors'):
        lines += ["", "身份/数据错误：" + "; ".join(high['errors'])]
    lines += ["", "完整配对子集scene_seed清单及每单元核账见report.json；按成功回合数加权的pooled_episode_appendix仅作附录，不参与能力梯度判定。", ""]
    return lines


def observed_target_speed_table(observations):
    lines = ["### 目标实际观测航速", "",
             "此表来自通过物理轨迹核账的原始NPZ target_vel，按组与all/high子集合并所提供的方法和训练种子。它与上表的目标cap/cruise参数分别披露。", "",
             "|组|目标子集|贡献回合数|未确认目标控制状态帧数|记录最小航速 m/s|记录最大航速 m/s|缺失/无效难度标签回合数|",
             "|---|---|---:|---:|---:|---:|---:|"]
    for row in observations.get("rows", []):
        lines.append(f"|{row['group']}|{row['subset']}|{row['contributing_episodes']}|{row['unconfirmed_target_control_frames']}|{fmt(row['speed_min_mps'], 6)}|{fmt(row['speed_max_mps'], 6)}|{row['missing_or_invalid_target_difficulties_episodes'] if row['subset'] == 'high' else '—'}|")
    if not observations.get("rows"):
        lines += ["", "尚无通过物理轨迹核账的目标航速记录；不以配置参数填补实测值。"]
    lines += ["", "帧计数包含t=0和每次控制返回的状态记录；每个尚未确认目标在该帧计一次，确认帧及后续帧全部排除。仅至少有一条合格目标帧的回合贡献该子集。high仅采用JSON中逐目标target_difficulties的实际high标志，标签列表缺失或无效的回合不计入high，也不据场景编号推断。", "",
              "这是离散控制状态记录的航速范围，并非连续时间极值，也非全体任务速度分布；帧具有相关性，不能当成独立任务。此描述表不改变任何门禁判定。", ""]
    return lines


def markdown_report(result, output):
    selected_fusion = next((run.get('selected_policy_path') for run in result.get('training', [])
                            if run.get('baseline') == 'ARBoids' and run.get('selected_policy_path')), None)
    smoke_command = ('python -X utf8 scripts/check_foundation.py --out RESULTS/checks --checkpoint "'+selected_fusion+
                     '" --sadcher-source-root EXTERNAL_SADCHER') if selected_fusion else 'python -X utf8 scripts/check_foundation.py --out RESULTS/checks --sadcher-source-root EXTERNAL_SADCHER'
    lines = ["# v1.2-foundation 实测报告", "", f"生成时间：{result['generated_at_utc']}。总门禁：**{result['overall_status']}**。", "",
      "本报告只汇总所列实物证据；FAIL/MISSING 不代表发布完成。任务完成时间、Makespan与任务时钟均来自三自由度双推进器闭环物理积分；控制调用和调度耗时另按实际墙钟计量。规划估计从不替代物理时钟。", "",
      "## 七组封板门禁", "", "|门禁|实测判定|", "|---|---|"]
    for name, row in result['gates'].items(): lines.append(f"|{name}|{row['status']}|")
    lines += ["", "逐项证据、每种子失败单元和置信区间见 report.json 的 detailed_checks；acceptance_gates.json 仅含七组必需门禁。", "",
      "## 架构及研究边界", "", "|来源/模块|本版实现与限制|", "|---|---|",
      "|ARBoids|共享 MOE、Decision、动作条件 Gaussian Adapter、twin Critic；λ(s)真实采样训练，无强制验收区间裁剪|",
      "|纯 SAC|独立随机初始化、零行为克隆、纯物理几何观测，无 Boids 动作/特征/隐式教师|",
      "|共同 IDLE 执行层|fleet-idle-relative-velocity-v1：未经训练的反应式待命规则，所有正式基线与Ch4/Ch5共用；仅当前IDLE艇移交执行权，活跃联盟Actor动作与λ保持原样|",
      "|安全筛选|短于或等于0.5秒的可观测状态/CV紧急投影；不调用目标运动参数或模型，不枚举长期候选轨迹|",
      "|HeteroMRTA/SADCHER|实际上游 Attention 网络包装器、共享硬约束、物理 smoke；untrained_smoke 不作训练性能宣称，SADCHER 源码不随包再分发|",
      "|事件调度|真实确认释放、可等待完整未来初始联盟、实际空闲艇增援、三破坏/二修复通用自适应 ALNS；未实现后续三类定制创新算子|",
      "|状态及角色|确认目标退出物理障碍；艇状态不重置。role0在目标运动前方，顺时针排列；π和λ均保留成员顺序及逆角色映射|", "",
      "## 单目标与多目标完整实测", "", "均值±标准差先按独立训练种子汇总；纯 Boids 的重复评测不是三个独立训练。成功时间只统计安全完成，失败不被解释为快速完成。", "",
      "|组|方法|回合|安全率（种子均值±SD）|碰撞率（种子均值±SD）|成功时间秒（均值±SD）|", "|---|---|---:|---:|---:|---:|"]
    for r in result['pooled']:
        a,b,c=r['success_across_seeds'],r['collision_across_seeds'],r['successful_mean_time_across_seeds']
        lines.append(f"|{r['group']}|{r['method']}|{r['episodes']}|{fmt(a['mean'])} ± {fmt(a['std'])}|{fmt(b['mean'])} ± {fmt(b['std'])}|{fmt(c['mean'])} ± {fmt(c['std'])}|")
    lines += ["", "|组|方法|种子|成功|队内撞|跨联盟撞|艇目标撞|超时|成功时间均值/中位/SD|控制调用ms|调度ms|真实增援|等待次数/秒|共同IDLE艇控制帧数|", "|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|---:|"]
    for r in result['per_seed']:
        t=r['success_makespan_s']
        lines.append(f"|{r['group']}|{r['method']}|{r['seed']}|{r['safe_success']}|{r['intra_collision']}|{r['inter_collision']}|{r['target_collision']}|{r['timeout']}|{fmt(t['mean'])}/{fmt(t['median'])}/{fmt(t['std'])}|{fmt(r['inference_ms']['mean'])}|{fmt(r['schedule_latency_ms']['mean'])}|{r.get('reinforcement_count',0)}|{r.get('wait_for_crew_count',0)}/{fmt(r.get('wait_for_crew_seconds',0))}|{r.get('common_idle_vessel_steps',0)}|")
    lines += ["", "计时口径：控制调用ms来自_TimedController.act的实测墙钟，包含action_details、配置/特征/控制计算、共同IDLE层与本次调用内的数据记录，不含随后World.step中的安全筛选和物理积分；它不是单独神经网络forward耗时。每回合先取控制调用均值，再在该种子单元内等权平均。调度ms只计scheduler.schedule调用，不含随后的硬约束校验。共享远端服务器的并行评测及其他研究负载会影响墙钟结果，这些读数不应解释为独占硬件性能基准。", ""]
    lines += ["", "共同IDLE层不是RL训练结果，也不用于宣称SAC学会待命。idle_override记录执行权移交，即使动作数值恰好未变也计一帧；policy_action保留移交前低层动作，raw_action是提交给统一安全筛选器的系统动作。实物审计核对掩码只含当前IDLE艇，并要求所有活跃联盟动作在该层前后逐位一致。", ""]
    lines += ["", "## 预注册比较与能力梯度", "",
      "主统计单位为100个独立 target scene_seed：每规模先平均三训练种子，再平均四个配对规模；对该100个单位进行固定种子的4000次配对 bootstrap。ARBoids 必须分别优于 Boids 和独立纯 SAC：安全率差下95%界>0，或安全率点差≥0且碰撞不更差且双方均成功的配对完成时间改进下95%界>0。逐规模CI仅报告，不任选显著规模代替主检验。", "",
      "```json", json.dumps(result['detailed_checks'].get('single_target_goldilocks_zone',{}).get('primary_comparisons',[]), ensure_ascii=False, indent=2), "```", "",
    ]
    lines += high_capability_table(result['detailed_checks'].get('arboids_own_capability_gradient',{}))
    lines += ["## 参数与数据 Schema", "", "|参数|实际值|来源|", "|---|---|---|"]
    for r in result['parameters']: lines.append(f"|{r['parameter']}|{r['value']}|{r['source']}|")
    lines += ["", "规则速度设定与物理极限分别报告：boids_max_speed限制Boids分量的期望速度，并非Fossen艇体的满推力平衡航速。纯SAC直接输出推力，不使用这项规则速度限制；ARBoids和ArrivalCost+Fusion只在Boids分量中使用它，融合后仍执行共同推进器边界。方法差异可能同时来自速度使用、方位处理与避碰，不能仅凭总完成率归因于联盟配置学习。该报告披露不改变控制器参数、训练或冻结场景。", ""]
    lines += observed_target_speed_table(result.get("observed_target_speeds", {}))
    lines += ["", "Ch4：usv-ch4-rollout-v1 + foundation_version=v1.2，保存精确物理快照、π/λ成员及角色映射、代价分项、附近仍活跃外部联盟和安全可行标签。采集前声明全部state ID，各状态在首个未来rollout前保存不可覆盖的完整候选计划；缺组、缺候选或尚未完成的分片不得通过。每个同状态配置组必须有真实代价变化；25%以上记录的主/外部联盟最近艇距≤40米。分母包含全部已计划并完成的候选记录，失败配置不得删除。其他联盟继续真实闭环滚动。", "",
      "Ch5：usv-ch5-efficacy-v1 + natural-landmarks-v12。参考总体是冻结train的100个6/1案例×4个最终规模×每规模10个预定义观测/增援上下文，共4000个尝试；并非现实任务发生频率。源任务时限不变，任务一直运行到安全确认、真实碰撞或自然时限失败，窗口删失必须为0。取样前已终止的场景计unavailable，不倒退、不补抽、不按标签过滤。", "",
      "默认完整总体P=Q、sampling_weight=1；可选预注册分层按真实分配概率保存 P(stratum)、Q(stratum)、P(case|stratum)、joint probabilities，sampling_weight=P/Q。所有风险标签条件于观测landmark确实可达；无法观测的尝试单独核账，不能将其静默当成功或失败标签。自然实验权重用于解析估计器标定，不宣称已恢复现实部署先验。", "",
      "Ch5的12–45%门槛仍仅检查raw失败标签数/全部标签数；另列参考条件风险sum(weight×failure)/sum(weight)，归一化分母仅含可观测landmark的标签。weight=1也不代表部署风险。多个landmark是同一源案例的相关上下文，不是独立任务；摘要另列唯一源案例数。", "",
      "```json", json.dumps(result['detailed_checks'].get('data_volume_and_informativeness',{}),ensure_ascii=False,indent=2), "```", "",
      "## 图件、证据与复现", "", "[训练曲线](training_curves.pdf)；[代表轨迹](representative_trajectories.pdf)。step0 的初始化阶段按实际initial_validation.initialization_phase标明；纯SAC为随机初始化，融合BC与后续RL分开披露。曲线及轨迹仅来自保存的真实日志。", "",
      "精确命令与环境路径见 report.json.command、pipeline_manifest.json、pipeline_events.jsonl。训练恢复使用完整lower.pt；选定推理策略路径与SHA见main_checkpoint_manifest.json。固定最终参数平均有独立的真实开发测量与平台判定，保留五份源Actor及全部原始SAC曲线；不改写原始训练平台、不平滑结果、不择优挑选中途窗口。所有证据由checksums.json/SHA256SUMS绑定；仅七组门禁全PASS后打包。", "",
      "```sh", smoke_command, "python -X utf8 scripts/full_foundation.py --skip-training --training-root TRAIN --out RESULTS --sadcher-source-root EXTERNAL_SADCHER", "python -X utf8 scripts/package_foundation.py --evidence-root RESULTS --training-root TRAIN --out ASSETS", "```", "",
      "已知边界：不把有限样本平台期称为理论收敛；安全投影无全局无碰撞证明；目标对艇的反应使不同策略的目标实际轨迹可不同。规划器对释放后的名义位置采用目标CV中心近似，未精确预测整队未来位置、航向或速度；实际再派发始终读取真实物理状态。最终holdout仅有封存配置，不生成、不读取任务结果。若任一难度带、数据分布或性能排序未满足则明确FAIL，不反调冻结题库。"]
    lines += ["", "证据访问限制：RESEARCH_PLAN记录过一次查找历史80k摘要时错误设置负glob的内容搜索，该工具遍历了benchmark JSON并仅返回匹配文件路径，包含eval/9_4/020.json与052.json；没有展示或解析场景字段，没有运行或取得正式eval策略结果，也没有据此调参或选择权重。课程pilot在此次扫描前已登记并启动。因此不声称任何工具从未读过eval文件；准确边界是未用正式eval策略结果或场景值训练、标定或选择权重。report.json保留untouched_test_claim=false；final_holdout仍未生成场景。", ""]
    (output/'FOUNDATION_REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def audit_ch4_snapshot(directory, row):
    from data.records import decode_snapshot, snapshot_hash
    from data.acquisition import active_external_snapshot
    from env.world import World
    item=read_json(directory/row['snapshot'])
    state=decode_snapshot(item['snapshot'])
    if snapshot_hash(state) != row['state_hash_before']: raise ValueError('Ch4 snapshot identity mismatch')
    world=World(item['scene']); world.restore_state(state)
    observed=active_external_snapshot(world,row['target_id'])
    if observed != row['external_context']: raise ValueError('Nearby active external coalition disagrees with exact physical snapshot')


def credential_scan_inputs(paths):
    from scripts.package_foundation import SECRET_PATTERNS, TEXT_SUFFIXES
    violations=[]
    for path in paths:
        if path.is_file() and path.suffix.lower() in TEXT_SUFFIXES:
            with path.open('rb') as stream:
                previous=b''
                for block in iter(lambda:stream.read(1<<20),b''):
                    value=previous+block
                    if any(pattern.search(value) for pattern in SECRET_PATTERNS):
                        violations.append(str(path)); break
                    previous=value[-2048:]
    return {'passed':not violations,'files_checked':len(paths),'violating_paths':violations,'matched_secrets_never_printed':True}


def scenario_parameter_gate(audit_path, train_dataset, dev_dataset, eval_dataset, inputs):
    if not audit_path or not Path(audit_path).is_file(): return gate('MISSING','Executed three-split parameter audit missing')
    path=Path(audit_path).resolve(); inputs.add(path); audit=read_json(path)
    errors=[]
    for split,directory in [('train',train_dataset),('dev',dev_dataset),('eval',eval_dataset)]:
        manifest=Path(directory)/'manifest.json'
        if not manifest.is_file() or audit.get(split+'_dataset',{}).get('manifest_sha256') != sha256(manifest): errors.append(split+' manifest mismatch')
        else: inputs.add(manifest.resolve())
    for name,relative in [('targets.py','env/targets.py'),('scenarios.py','env/scenarios.py'),('audit_scenario_parameters.py','scripts/audit_scenario_parameters.py')]:
        if audit.get('source_sha256',{}).get(name)!=sha256(ROOT/relative): errors.append('Scenario audit source changed: '+relative)
    if audit.get('pass') is not True: errors.append('actual parameter/split/chronology audit did not pass')
    return gate('FAIL' if errors else 'PASS','Actual parameter perturbation, all three frozen splits and freeze-before-training chronology.', errors=errors,audit=audit)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, action="append", default=[], help="Measured evaluation output directory; repeat for independent runs")
    parser.add_argument("--training", type=Path, action="append", default=[], help="Training directory with config/train/validation/summary; repeat per seed")
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/benchmarks_v12/eval")
    parser.add_argument("--dev-dataset", type=Path, default=ROOT / "data/benchmarks_v12/dev")
    parser.add_argument("--train-dataset", type=Path, default=ROOT / "data/benchmarks_v12/train")
    parser.add_argument("--interface-audit", type=Path, required=True)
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
    runs = load_training(args.training, inputs)
    required_seeds = gates["single_complete_grid"].get("seeds", [])
    gates["empirical_training_plateau"] = training_gate(runs, required_seeds, records)
    main_fusion_hashes = {sha256(Path(run['selected_policy_path'])) for run in runs
                          if run['baseline']=='ARBoids' and run['config'].get('experiment_role')=='main'
                          and run.get('selected_policy_path')}
    gates["ch4_schema_and_real_labels"] = check_dataset_schema(args.ch4, "ch4", inputs, main_fusion_hashes)
    gates["ch5_schema_and_real_labels"] = check_dataset_schema(args.ch5, "ch5", inputs, main_fusion_hashes)
    gates.update(external_checks(args.checks, inputs))
    gates["no_dead_scenario_parameters"] = scenario_parameter_gate(args.scenario_audit, args.train_dataset, args.dev_dataset, args.dataset, inputs)
    from data.foundation_gates import anti_degeneracy_gates, grouped_acceptance
    ch4_rows = read_jsonl(Path(args.ch4) / "dataset.jsonl") if args.ch4 else []
    ch5_rows = read_jsonl(Path(args.ch5) / "dataset.jsonl") if args.ch5 else []
    frozen_cases = load_high_subset_library(args.dataset, inputs)
    gates.update(anti_degeneracy_gates(records, per_seed, runs, gates, ch4_rows, ch5_rows, frozen_cases=frozen_cases))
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
    interface_audit = read_json(args.interface_audit) if args.interface_audit.is_file() else {}
    if args.interface_audit.is_file(): inputs.add(args.interface_audit.resolve())
    if not args.checks or not Path(args.checks).is_file() or interface_audit.get('actual_checks_sha256') != sha256(args.checks):
        interface_audit = {**interface_audit, 'passed':False, 'error':'interface audit check receipt mismatch'}
    for folder in ('env','control','scheduling','data','scripts','tests'):
        inputs.update(path.resolve() for path in (ROOT/folder).rglob('*.py'))
    if args.hash_all_evidence:
        for record in records:
            for field in ('trajectory','events'):
                inputs.add(resolve_record_path(record['_root'],record[field]).resolve())
    credential_scan=credential_scan_inputs(inputs)
    write_json(output/'credential_scan.json',credential_scan); inputs.add((output/'credential_scan.json').resolve())
    detailed_checks = gates
    gates=grouped_acceptance(detailed_checks,interface_audit,release_ready=bool(args.hash_all_evidence and credential_scan['passed']))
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
    result = {"schema": "usv-foundation-report-v1", "foundation_version": "v1.2-foundation", "generated_at_utc": datetime.now(timezone.utc).isoformat(),
              "overall_status": overall, "gates": gates, "detailed_checks": detailed_checks, "credential_scan": credential_scan, "interface_audit": interface_audit, "per_seed": per_seed, "pooled": pooled,
              "coincident_multi_methods": coincident_multi_methods(records),
              "evaluation_manifests": manifests, "training": [{k: v for k, v in run.items() if k not in {"log", "validation"}} for run in runs],
              "controller_diagnostics": diagnostics,
              "observed_target_speeds": release_audit["observed_target_speeds"],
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
