"""Small physical diagnostics and adversarial audit mutations, not research data."""
import copy
import hashlib
import json

import numpy as np
import pytest

from data.records import atomic_npz, canonical_json, file_sha256
from env.scenarios import generate_scene
from evaluate_foundation import _run_episode
from scripts.audit_release_evidence import (
    EvidenceReader, SECTION_NAMES, audit_ch5_record, audit_episode_provenance,
    audit_events, audit_fusion, audit_release_evidence, audit_trajectory,
    check_physical_arrays,
)
from scripts.package_foundation import (
    PackageError, REQUIRED_GATES, validate_release_audit, verify_report_inputs,
)


@pytest.fixture
def physical_episode(tmp_path):
    scene = generate_scene(3, 1, 177201, split="dev", difficulty="low")
    scene["config"]["horizon"] = 1.05
    record = _run_episode({"out": str(tmp_path), "scene": scene,
                           "scene_sha256": hashlib.sha256(canonical_json(scene)).hexdigest(),
                           "record_path": "episodes/unit.json", "fingerprint": "unit-only",
                           "mode": "single", "method": "Boids", "group": "3_1",
                           "controller_baseline": "Boids", "checkpoint": None,
                           "checkpoint_sha256": None, "trained_seed": 41,
                           "device": "cpu", "alns_iterations": 2,
                           "controller_role": "untrained_deterministic"})
    reader = EvidenceReader()
    arrays = reader.npz(tmp_path, record["trajectory"], "unit")
    events = reader.jsonl(tmp_path, record["events"], "unit")
    return tmp_path, record, arrays, events


def test_actual_short_physical_evidence_allows_null_failure_times(physical_episode):
    _, row, arrays, events = physical_episode
    assert row["reason"] == "timeout" and row["completion_times"] == [None]
    assert np.isnan(arrays["completion_times"]).all()
    assert audit_trajectory(row, arrays) == row["control_calls"]
    crews, additions = audit_events(row, arrays, events)
    assert additions == 0
    samples, changes = audit_fusion(row, arrays, crews)
    assert samples == row["fusion_weight_samples"] and changes == row["safety_interventions"]


@pytest.mark.parametrize("field,value", [("fusion_weight_mean", None), ("fusion_weight_std", float("nan")),
                                         ("fusion_weight_samples", 1), ("safety_filter_calls", 0),
                                         ("safety_interventions", 999)])
def test_missing_weight_or_fictitious_safety_statistics_cannot_be_averaged_away(physical_episode, field, value):
    _, row, arrays, events = physical_episode
    crews, _ = audit_events(row, arrays, events)
    row[field] = value
    with pytest.raises(ValueError):
        audit_fusion(row, arrays, crews)


@pytest.mark.parametrize("mutation", ["nan_state", "nan_weights", "time_backwards", "false_confirmation", "bad_steps", "bad_action"])
def test_all_raw_npz_frames_and_terminal_state_are_inspected(physical_episode, mutation):
    _, row, arrays, _ = physical_episode
    if mutation == "nan_state":
        arrays["state"][2, 0, 4] = np.nan
    elif mutation == "nan_weights":
        arrays["fusion_weights"][0, 0] = np.nan
    elif mutation == "time_backwards":
        arrays["time"][2] = arrays["time"][1]
    elif mutation == "false_confirmation":
        arrays["confirmed"][-1, 0] = True
    elif mutation == "bad_steps":
        row["physics_steps"] += 1
    else:
        arrays["applied_action"][2, 0, 0] = 1.01
    with pytest.raises(ValueError):
        audit_trajectory(row, arrays)


def test_stationary_completed_target_is_not_a_nonfinite_or_motion_error(physical_episode):
    _, _, arrays, _ = physical_episode
    arrays["target_pos"][1:] = arrays["target_pos"][0]
    arrays["target_vel"][:] = 0.
    assert check_physical_arrays(arrays, evaluation=True)[2] == 1


def test_reinforcement_summary_cannot_count_proposals_without_dispatch(physical_episode):
    _, row, arrays, events = physical_episode
    row["reinforcement_count"] = 1
    row["reinforced_member_count"] = 1
    with pytest.raises(ValueError, match="reinforcement totals"):
        audit_events(row, arrays, events)


def test_weight_reduction_matches_python_list_float64_not_npz_float32(physical_episode):
    _, row, arrays, events = physical_episode
    crews, _ = audit_events(row, arrays, events)
    # Adversarial numeric diagnostic only: no generated research result.
    arrays["fusion_weights"] = np.random.default_rng(17).uniform(.15, .85, arrays["fusion_weights"].shape).astype(np.float32)
    values = arrays["fusion_weights"][crews >= 0].tolist()
    assert float(np.mean(arrays["fusion_weights"])) != float(np.mean(values))
    row["controller_baseline"] = "ARBoids"
    for name, function in (("mean", np.mean), ("std", np.std), ("min", np.min), ("max", np.max)):
        row["fusion_weight_" + name] = float(function(values))
    assert audit_fusion(row, arrays, crews)[0] == len(values)


def test_actual_multi_schedule_is_applied_before_reconstructing_weight_mask(tmp_path):
    scene = generate_scene(6, 3, 177202, split="dev")
    scene["config"]["horizon"] = .45
    row = _run_episode({"out": str(tmp_path), "scene": scene,
                        "scene_sha256": hashlib.sha256(canonical_json(scene)).hexdigest(),
                        "record_path": "episodes/unit-multi.json", "fingerprint": "unit-only",
                        "mode": "multi", "method": "NearestDistance", "group": "6_3",
                        "controller_baseline": "Boids", "checkpoint": None,
                        "checkpoint_sha256": None, "trained_seed": 41,
                        "device": "cpu", "alns_iterations": 2,
                        "controller_role": "untrained_deterministic"})
    reader = EvidenceReader()
    arrays = reader.npz(tmp_path, row["trajectory"], "unit")
    events = reader.jsonl(tmp_path, row["events"], "unit")
    assert np.all(arrays["assignments"][0] == -1)
    crews, _ = audit_events(row, arrays, events)
    assert np.any(crews[0] >= 0)
    assert audit_fusion(row, arrays, crews)[0] == row["fusion_weight_samples"]
    assert audit_trajectory(row, arrays) > 0


def test_endpoint_ablation_and_wrong_main_seed_weight_cannot_be_pure_sac(physical_episode):
    _, row, _, _ = physical_episode
    row.update(method="SAC", controller_baseline="SAC", controller_role="independently_trained_pure_sac", checkpoint_sha256="sac-main-test-sha")
    manifest = {"fingerprint": row["run_fingerprint"], "definition": {
        "mode": "single", "methods": ["SAC"], "trained_seeds": [41], "sac_endpoint_ablation": False,
        "method_checkpoints": {"SAC": {"41": {"sha256": row["checkpoint_sha256"], "saved_seed": 41, "training_baseline": "SAC", "sac_updates": 2}}}}}
    registry = {("sac", 41): row["checkpoint_sha256"], ("fusion", 41): "fusion-main-test-sha"}
    audit_episode_provenance(row, manifest, registry)
    row["controller_role"] = "shared_actor_lambda_one_ablation"
    with pytest.raises(ValueError, match="endpoint ablation"):
        audit_episode_provenance(row, manifest, registry)
    row["controller_role"] = "independently_trained_pure_sac"
    row["checkpoint_sha256"] = registry["fusion", 41]
    with pytest.raises(ValueError, match="independent main"):
        audit_episode_provenance(row, manifest, registry)


@pytest.fixture
def physical_ch5(tmp_path):
    from scripts.collect_ch5_efficacy_data import collect_state
    scene = generate_scene(6, 1, 177205, split="train", difficulty="low")
    marker = collect_state({"out": str(tmp_path), "index": 5, "seed": scene["seed"],
                            "fingerprint": "unit-ch5-only", "checkpoint": None, "checkpoint_sha256": None,
                            "baseline": "Boids", "balanced": True, "source_scene": scene,
                            "horizon": .4, "max_warmup": .4, "hold_phases": [0.],
                            "warmup_times": [.2], "split": "train", "sampling_protocol": "natural"})
    row = json.loads((tmp_path / marker["records"]).read_text())
    assert row["midtask_reinforcement"] and row["label_status"] == "label_horizon_censored"
    return tmp_path, row


def test_real_midtask_idle_reinforcement_and_censor_time_are_reconciled(physical_ch5):
    root, row = physical_ch5
    assert audit_ch5_record(row, root, EvidenceReader(), "unit") == (True, "label_horizon_censored")


@pytest.mark.parametrize("mutation", ["different_added_member", "physical_jump", "false_deadline", "false_elapsed", "wrong_snapshot_hash"])
def test_ch5_reinforcement_requires_actual_same_clock_assignment_difference(physical_ch5, mutation):
    root, row = physical_ch5
    if mutation == "different_added_member":
        row["added_member_ids"] = [next(i for i in range(6) if i not in row["added_member_ids"])]
    elif mutation == "physical_jump":
        reader = EvidenceReader()
        arrays = reader.npz(root, row["trajectory"], "unit")
        arrays["state"][0, 0, 0] += 1.
        atomic_npz(root / row["trajectory"], **arrays)
        row["trajectory_sha256"] = file_sha256(root / row["trajectory"])
    elif mutation == "false_deadline":
        row.update(label_status="deadline_failure", right_censored=False, observed_task_failure=True,
                   future_reason="timeout", stopped_on="terminal")
    elif mutation == "false_elapsed":
        row["future_elapsed_s"] += 1.
    else:
        row["state_hash_before"] = row["state_hash_after"] = "0" * 64
    with pytest.raises(ValueError):
        audit_ch5_record(row, root, EvidenceReader(), "unit")


def test_auditor_fails_closed_on_missing_inputs_and_returns_all_sections(tmp_path):
    result = audit_release_evidence([], [], tmp_path)
    assert not result["passed"] and set(result["sections"]) == set(SECTION_NAMES)
    assert all(part["passed"] is False and part["error_count"] > 0 for part in result["sections"].values())


def test_release_packager_requires_real_audit_and_checksum_coverage(tmp_path):
    assert "release_evidence_integrity" in REQUIRED_GATES
    document = {"schema": "usv-release-evidence-audit-v1", "passed": True, "inspected_files": 1,
                "sections": {name: {"passed": True, "errors": [], "error_count": 0, "counts": {}} for name in SECTION_NAMES}}
    document["sections"]["provenance"]["counts"] = {"main_checkpoints": 6, "episode_records": 7200}
    document["sections"]["fusion"]["counts"] = {"audited_episodes": 7200}
    document["sections"]["trajectories"]["counts"] = {"episode_npz_files": 7200}
    document["sections"]["reinforcement"]["counts"] = {"episode_event_logs": 7200}
    document["sections"]["ch5"]["counts"] = {"rows": 2000, "audited_rows": 2000}
    assert set(validate_release_audit(document)) == set(SECTION_NAMES)
    partial = copy.deepcopy(document)
    partial["sections"]["fusion"]["counts"]["audited_episodes"] = 7199
    with pytest.raises(PackageError, match="every required episode"):
        validate_release_audit(partial)
    for section_name in SECTION_NAMES:
        broken = copy.deepcopy(document)
        broken["sections"][section_name]["passed"] = False
        with pytest.raises(PackageError, match="all five sections"):
            validate_release_audit(broken)
    evidence, training = tmp_path / "evidence", tmp_path / "training"
    (evidence / "report").mkdir(parents=True)
    training.mkdir()
    relatives = ["report/FOUNDATION_REPORT.md", "report/report.json", "report/acceptance_gates.json",
                 "report/training_curves.pdf", "report/representative_trajectories.pdf", "checks/actual_checks.json",
                 "single/evaluation_manifest.json", "multi/evaluation_manifest.json", "ch4/dataset.jsonl", "ch5/dataset.jsonl"]
    checksums = []
    for name in relatives:
        path = evidence / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"unit-checksum-coverage-fixture")
        checksums.append({"path": str(path), "bytes": path.stat().st_size, "sha256": file_sha256(path)})
    (evidence / "report/checksums.json").write_text(json.dumps({"algorithm": "SHA256", "all_evaluation_evidence_hashed": True, "files": checksums}))
    with pytest.raises(PackageError, match="release_evidence_audit"):
        verify_report_inputs(evidence, training)
