"""Measured step-zero curves must not become an extra plateau observation."""
import json

import pytest

from scripts.build_foundation_report import load_training, measured_plateau


def test_post_imitation_measurement_is_visible_but_does_not_fill_plateau(tmp_path):
    initial = {"event": "initial_validation", "step": 0,
               "safe_completion_rate": .75, "mean_return": 12., "records": [{"measured": True}]}
    later = [{"event": "validation", "step": 5000 * i, "final_curriculum": True} for i in range(1, 5)]
    (tmp_path / "initial_validation.json").write_text(json.dumps(initial), encoding="utf8")
    (tmp_path / "validation.jsonl").write_text("".join(json.dumps(row) + "\n" for row in later), encoding="utf8")
    inputs = set()
    run = load_training([tmp_path], inputs)[0]
    assert run["validation"] == [initial, *later]
    assert run["development_history"][0]["safe_completion_rate"] == .75
    assert (tmp_path / "initial_validation.json").resolve() in inputs
    plateau = measured_plateau(run)
    assert plateau["status"] == "MISSING"
    assert plateau["eligible_points"] == 4


def test_initial_measurement_cannot_be_mislabeled_as_a_later_update(tmp_path):
    (tmp_path / "initial_validation.json").write_text(
        json.dumps({"event": "validation", "step": 5000}), encoding="utf8")
    with pytest.raises(ValueError, match="step-zero"):
        load_training([tmp_path], set())
