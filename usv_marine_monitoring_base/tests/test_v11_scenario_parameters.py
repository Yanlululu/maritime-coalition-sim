"""Motion-parameter activation and held-out-scene provenance contracts."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from env.scenarios import (DEV_SEED_START, EVAL_SEED_START, MODES,
                           canonical_bytes, generate_scene, load_scene, validate_scene)
from env.targets import PARAMETER_CONSUMERS, validate_target_parameters
from env.world import World
from scripts.audit_scenario_parameters import (
    COMMON_MOTION_FIELDS, METADATA_FIELDS, MODE_FIELDS, TASK_FIELDS,
    check_dataset_chronology, diagnostic_spec, measure_deadline_effect,
    motion_cases, paired_target_audit, read_dataset_evidence,
    rejection_audit, split_reservation_audit, target_trace)


CASES = list(motion_cases())


@pytest.mark.parametrize("mode,parameter,original,changed", CASES,
                         ids=[f"{mode}-{parameter}" for mode, parameter, _, _ in CASES])
def test_parameter_changes_real_target_trajectory(mode, parameter, original, changed):
    assert validate_target_parameters(original) and validate_target_parameters(changed)
    initial_speed = 2.2 if parameter == "max_speed" else 0.
    first, second = target_trace(original, initial_speed=initial_speed), target_trace(changed, initial_speed=initial_speed)
    assert np.isfinite(first).all() and np.isfinite(second).all()
    assert np.linalg.norm(first[:, :2] - second[:, :2]) > 1e-7
    np.testing.assert_array_equal(first, target_trace(original, initial_speed=initial_speed))


def test_sensitivity_inventory_covers_every_motion_parameter():
    physical_fields = set(PARAMETER_CONSUMERS) - METADATA_FIELDS - TASK_FIELDS
    assert physical_fields == {parameter for _, parameter, _, _ in CASES}
    for mode in MODES:
        assert {key for branch, key, _, _ in CASES if branch == mode} == set(COMMON_MOTION_FIELDS + MODE_FIELDS[mode]) | {"mode"}


def test_deadline_controls_actual_world_terminal_time():
    assert measure_deadline_effect()["pass"]


@pytest.mark.parametrize("mode", MODES)
def test_strict_v2_rejects_unknown_and_inactive_target_fields(mode):
    spec = diagnostic_spec(mode)
    assert validate_target_parameters(spec)
    for bad_field in ("unregistered_motion_gain", "sine_frequency" if mode == "circle" else "turn_sign"):
        bad = {**spec, bad_field: 1.0}
        with pytest.raises(ValueError):
            validate_target_parameters(bad)
    scene = generate_scene(3, 1, 61231, split="train", difficulty="medium")
    scene["targets"][0] = {**spec, "unregistered_motion_gain": 1.0}
    with pytest.raises(ValueError):
        validate_scene(scene)
    with pytest.raises(ValueError):
        World(scene)


def test_all_strict_target_modes_reject_unused_fields():
    result = rejection_audit()
    assert result["unknown_fields_rejected"] and result["inactive_fields_rejected"]


def test_training_development_evaluation_reservations_are_disjoint():
    result = split_reservation_audit()
    assert result["pass"], result["cases"]
    for split, seed in (("train", 10001), ("dev", DEV_SEED_START), ("eval", EVAL_SEED_START)):
        assert generate_scene(3, 1, seed, split=split)["split"] == split


def test_coalition_size_comparisons_preserve_target_conditions():
    assert paired_target_audit()["pass"]


@pytest.mark.parametrize("start,split", [(DEV_SEED_START, "dev"), (EVAL_SEED_START, "eval")])
def test_difficulty_and_geometry_are_crossed_not_confounded(start, split):
    cells = set()
    for index in range(45):
        tier = ("low", "medium", "high")[index % 3]
        scene = generate_scene(3, 1, start + index, split=split, difficulty=tier)
        cells.add((tier, scene["design"]["geometry"]))
    assert len(cells) == 9


def test_v1_archived_scene_still_loads_without_v2_field_rejection():
    root = Path(__file__).resolve().parents[1]
    legacy = load_scene(root / "data/benchmarks/3_1/000.json")
    assert legacy["design"]["generator_version"] == 1
    world = World(legacy)
    world.step(np.full((world.n_usv, 2), -1 / 3))
    assert world.time > 0 and np.isfinite(world.target_pos).all()


def test_missing_manifests_cannot_pass_frozen_eval_claim(tmp_path):
    missing = read_dataset_evidence(tmp_path / "absent", "eval")
    evidence = check_dataset_chronology(missing, missing, [])
    assert not missing["valid"]
    assert not evidence["dev_eval_disjoint"]
    assert not evidence["eval_frozen_before_evaluation"]


def _fixture_dataset(root, split, seed):
    """One-scene provenance fixture; never a benchmark or frozen eval set."""
    root.mkdir()
    scene = generate_scene(3, 1, seed, split=split, difficulty="low")
    raw = canonical_bytes(scene)
    (root / "fixture.json").write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    manifest = {"schema": "unit-test-fixture-only", "count": 1, "split": split,
                "frozen_at_utc": "2026-12-01T10:00:00+00:00", "seed_reservation": [seed, seed + 1],
                "groups": [{"group": "3_1", "scenes": [{"path": "fixture.json", "seed": seed,
                                                           "id": scene["id"], "sha256": digest}]}]}
    (root / "manifest.json").write_bytes(canonical_bytes(manifest))
    return read_dataset_evidence(root, split)


def test_freeze_chronology_uses_actual_times_and_matching_dataset_hash(tmp_path):
    dev = _fixture_dataset(tmp_path / "dev_fixture", "dev", DEV_SEED_START)
    evaluation = _fixture_dataset(tmp_path / "eval_fixture", "eval", EVAL_SEED_START)
    # A fixture is never counted as the full 100-scene suite.
    assert dev["valid"] and not dev["complete_100_scene_sets"]
    path = tmp_path / "evaluation_manifest_fixture.json"
    manifest = {"evaluation_started_at_utc": "2026-12-01T11:00:00+00:00",
                "definition": {"dataset_manifest_sha256": evaluation["manifest_sha256"],
                               "selected_scene_sha256": evaluation["scene_sha256"]}}
    path.write_text(json.dumps(manifest), encoding="utf-8")
    audited = check_dataset_chronology(dev, evaluation, [path])
    assert audited["dev_eval_disjoint"] and audited["eval_frozen_before_evaluation"]
    manifest["evaluation_started_at_utc"] = "2026-12-01T09:59:59+00:00"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert not check_dataset_chronology(dev, evaluation, [path])["eval_frozen_before_evaluation"]
    manifest["evaluation_started_at_utc"] = "2026-12-01T11:00:00+00:00"
    manifest["definition"]["dataset_manifest_sha256"] = "0" * 64
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert not check_dataset_chronology(dev, evaluation, [path])["eval_frozen_before_evaluation"]


def test_changed_scene_bytes_invalidate_manifest_evidence(tmp_path):
    root = tmp_path / "dev_fixture"
    valid = _fixture_dataset(root, "dev", DEV_SEED_START)
    assert valid["valid"]
    path = root / "fixture.json"
    scene = json.loads(path.read_text(encoding="utf-8"))
    scene["targets"][0]["agility"] += 0.01
    path.write_bytes(canonical_bytes(scene))
    assert not read_dataset_evidence(root, "dev")["valid"]
