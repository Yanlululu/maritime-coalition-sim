"""Pressure-protocol design and real small diagnostic rollouts, not research data."""
from collections import Counter
import copy
import json
from pathlib import Path

import jsonschema
import numpy as np
import pytest

from data.records import atomic_json, file_sha256, validate_efficacy_record
from env.scenarios import generate_scene
from scripts.collect_ch5_efficacy_data import (
    collect_state, main, pressure_collection_case, pressure_sampling_audit,
    pressure_protocol_definition,
)


def test_pressure_design_is_fixed_before_any_outcome_and_balanced():
    cases = [pressure_collection_case(i) for i in range(192)]
    assert Counter(c["final_count"] for c in cases) == {m: 48 for m in range(3, 7)}
    assert Counter(c["difficulty"] for c in cases) == {name: 64 for name in ("low", "medium", "high")}
    assert Counter(c["deadline_s"] for c in cases) == {value: 48 for value in (30., 60., 120., 180.)}
    assert Counter(c["stage"] for c in cases) == {"early": 96, "holding": 96}
    assert Counter(c["reinforcement_arm"] for c in cases) == {0: 96, 1: 96}
    assert sum(c["planned_reinforcement"] for c in cases) == 72
    identities = {(c["final_count"], c["difficulty"], c["deadline_s"], c["stage"], c["reinforcement_arm"]) for c in cases}
    assert len(identities) == 192
    assert all(c["holding_wait_cap_s"] == min(30., .5*c["deadline_s"]) for c in cases)
    assert all(c["warmup_s"] > 0 for c in cases if c["planned_reinforcement"])


def test_pressure_window_cannot_be_shortened_to_manufacture_censoring(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["collector", "--out", str(tmp_path / "not_created"), "--baseline", "Boids",
                                    "--sampling-protocol", "pressure-v1", "--horizon", "20"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert not (tmp_path / "not_created").exists()


def test_pressure_v2_enriches_deadline_boundary_without_claiming_288_unique_cells():
    cases = [pressure_collection_case(i, "pressure-v2") for i in range(288)]
    identities = Counter((c["final_count"], c["difficulty"], c["deadline_s"], c["stage"], c["reinforcement_arm"]) for c in cases)
    assert len(identities) == 192
    assert all(count == (3 if cell[2] == 30. else 1) for cell, count in identities.items())
    assert Counter(c["deadline_s"] for c in cases) == {30.: 144, 60.: 48, 120.: 48, 180.: 48}
    assert Counter(c["final_count"] for c in cases) == {m: 72 for m in range(3, 7)}
    assert Counter(c["difficulty"] for c in cases) == {tier: 96 for tier in ("low", "medium", "high")}
    assert Counter(c["stage"] for c in cases) == {"early": 144, "holding": 144}
    assert sum(c["planned_reinforcement"] for c in cases) == 108
    for case in cases:
        assert case["design_cell_probability"] == (1./96. if case["deadline_s"] == 30. else 1./288.)
        assert case["allocation_slot_probability"] == 1./288.
    definition = pressure_protocol_definition("pressure-v2")
    assert definition["full_factorial_cells"] == 192 and definition["allocation_block_size"] == 288
    assert definition["deadline_allocation_slots_s"] == [30., 30., 30., 60., 120., 180.]


def _job(tmp_path, index):
    scene = generate_scene(6, 1, 60200 + index, split="train", difficulty="low")
    return {"out": str(tmp_path), "index": index, "seed": scene["seed"], "fingerprint": "unit-pressure-only",
            "checkpoint": None, "checkpoint_sha256": None, "baseline": "Boids", "balanced": True,
            "source_scene": scene, "horizon": 180., "max_warmup": 180., "hold_phases": [0., .25, .5, .75],
            "warmup_times": [0., 10., 30., 60.], "split": "train", "sampling_protocol": "pressure-v1"}


@pytest.mark.parametrize("protocol", ["pressure-v1", "pressure-v2"])
def test_pressure_uses_real_deadline_and_preserves_source_scene_and_label_contract(tmp_path, protocol):
    job = _job(tmp_path, 0)
    job["sampling_protocol"] = protocol
    original = copy.deepcopy(job["source_scene"])
    marker = collect_state(job)
    row = json.loads((tmp_path / marker["records"]).read_text().strip())
    assert job["source_scene"] == original
    assert row["target_spec"]["deadline"] == 30.
    assert row["future_horizon_s"] == 180. and row["future_elapsed_s"] <= 30. + 1e-8
    assert row["physics_steps"] > 0 and row["sampling_protocol"] == protocol
    assert row["source_scene_sha256"] != row["configured_scene_sha256"]
    assert row["snapshot_time_s"] == 0. and row["terminal_before_requested_phase"] is None
    assert not row["natural_distribution_calibration_eligible"]
    schema = json.loads((Path(__file__).resolve().parents[1] / "data/ch5_efficacy.schema.json").read_text())
    jsonschema.Draft202012Validator(schema).validate(row)
    validate_efficacy_record(row)
    for key, value in (("future_horizon_s", 20.), ("natural_distribution_calibration_eligible", True),
                       ("terminal_before_requested_phase", "safe_success")):
        altered = copy.deepcopy(row)
        altered[key] = value
        with pytest.raises(ValueError, match=protocol):
            validate_efficacy_record(altered)
    audit = pressure_sampling_audit(tmp_path, [row], {"samples": [marker]}, 1, protocol)
    assert audit["completed_attempts"] == audit["labeled_attempts"] == 1
    assert audit["all_completed_attempts_accounted_for"]
    assert sum(c["labeled"] for c in audit["factor_tables"]["deadline_s"].values()) == 1
    # Reuse these actual tiny diagnostic files to verify report accounting.
    from scripts.build_foundation_report import check_dataset_schema
    (tmp_path / "dataset.jsonl").write_bytes((tmp_path / marker["records"]).read_bytes())
    summary = {"samples": [marker], "states": 1, "labels": 1, "skipped_states": 0,
               "dataset_sha256": file_sha256(tmp_path / "dataset.jsonl"), "sampling_audit": audit}
    atomic_json(tmp_path / "manifest.json", {"definition": {"sampling_protocol": protocol}})
    atomic_json(tmp_path / "collection_summary.json", summary)
    observed = check_dataset_schema(tmp_path, "ch5", set())
    assert observed["status"] == "PASS"
    assert observed["collection_accounting"]["unavailable_attempts"] == 0
    del summary["sampling_audit"]
    atomic_json(tmp_path / "collection_summary.json", summary)
    assert check_dataset_schema(tmp_path, "ch5", set())["status"] == "FAIL"


@pytest.mark.parametrize("protocol", ["pressure-v1", "pressure-v2"])
def test_full_pipeline_does_not_fit_natural_risk_from_pressure_labels(tmp_path, protocol):
    from scripts.full_foundation import fit_calibration
    (tmp_path / "dataset.jsonl").write_text(json.dumps({"split": "dev", "sampling_protocol": protocol}) + "\n")
    with pytest.raises(ValueError, match="Pressure-design"):
        fit_calibration([tmp_path], tmp_path / "must_not_exist.json")
    assert not (tmp_path / "must_not_exist.json").exists()


def test_unavailable_pressure_landmark_retains_collision_without_preterminal_rewind(tmp_path, monkeypatch):
    from env.world import World
    job = _job(tmp_path, 97)  # low tier, size 4, 30 s, early 5 s, reinforcement arm
    scene = job["source_scene"]
    # Valid initial clearance but an unavoidable high-closing-speed boundary
    # case; the bounded 3-DoF thrust cannot stop both boats in one substep.
    scene["usv_state"][0] = [1000., 1000., 0., 4., 0., 0.]
    scene["usv_state"][1] = [1005.1, 1000., float(np.pi), 4., 0., 0.]
    restored = []
    original = World.restore_state

    def capture_restore(self, snapshot):
        restored.append(True)
        return original(self, snapshot)

    monkeypatch.setattr(World, "restore_state", capture_restore)
    marker = collect_state(job)
    assert marker["status"] == "unavailable" and marker["count"] == 0
    assert not restored
    details = marker["details"]
    assert details["observed_terminal_reason"].endswith("collision")
    assert details["observed_physics_steps"] > 0 and not details["rewound_to_preterminal"]
    assert (tmp_path / marker["records"]).read_text() == ""
    with np.load(tmp_path / details["trajectory"], allow_pickle=False) as trajectory:
        assert trajectory["time"][-1] == details["observed_time_s"] > 0
    audit = pressure_sampling_audit(tmp_path, [], {"samples": [marker]}, 1)
    assert audit["unavailable_attempts"] == 1 and audit["all_completed_attempts_accounted_for"]
    assert sum(c["unavailable"] for c in audit["factor_tables"]["stage"].values()) == 1
    ledger = json.loads((tmp_path / audit["unavailable_ledger"]).read_text())
    assert ledger["observed_terminal_reason"] == details["observed_terminal_reason"]
