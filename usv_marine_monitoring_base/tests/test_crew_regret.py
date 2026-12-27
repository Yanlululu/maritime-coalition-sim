"""Cohort boundaries and failure handling for the fixed-crew audit."""
from copy import deepcopy

import pytest

from data.thesis_protocol import BATCH
from env.thesis import PROTOCOL
from scheduling.model_core import EfficacyEstimate
from scripts.check_crew_regret import estimator_view, score, summarize, verified


def compare(p, truth_a=True, truth_b=True):
    rows = [dict(candidate="a", members=[0, 1, 2], safe_confirmation=truth_a,
                 conditional_time_s=60. if truth_a else None),
            dict(candidate="b", members=[0, 1, 3], safe_confirmation=truth_b,
                 conditional_time_s=45. if truth_b else None)]
    return score(rows, [EfficacyEstimate(p, 50.), EfficacyEstimate(p-.005, 40.)], floor=.8, epsilon=.01)


def test_zero_first_then_positive_band_and_no_outcome_leakage():
    assert compare(.8)["selected"] == "a"
    assert compare(.8)["regret_s"] == 15.
    assert compare(.78)["selected"] == "b"
    failed, censored = compare(.8, False), compare(.8, None)
    assert failed["selected"] == censored["selected"] == "a"
    assert failed["regret_s"] is censored["regret_s"] is None
    summary = summarize([failed, censored])
    assert summary["failed_with_success"] == summary["censored_with_success"] == 1
    assert summary["labelled"] == 3 and summary["mean_regret_s"] is None


def test_unsupported_probability_still_counts_without_inventing_a_duration():
    rows = [dict(candidate="x", members=[0, 1, 2], safe_confirmation=True, conditional_time_s=32.),
            dict(candidate="y", members=[0, 1, 3], safe_confirmation=False, conditional_time_s=None)]
    estimates = [EfficacyEstimate(.8, None), EfficacyEstimate(.2, None)]
    outcome = score(rows, estimates, floor=.8, epsilon=.01)
    assert outcome["selected"] is None and outcome["regret_s"] is None
    stats = summarize([outcome])
    assert stats["unsupported_successes"] == stats["abstained_with_success"] == 1
    assert stats["failed_with_success"] == 0 and stats["brier"] == pytest.approx(.04)


def test_original_development_derivative_requires_a_verified_common_clock():
    scene = dict(design=dict(deadline_protocol=BATCH), config=dict(horizon=85.),
                 targets=[dict(deadline=85.), dict(deadline=85.)])
    state = dict(config=dict(horizon=85.), targets=deepcopy(scene["targets"]))
    original = deepcopy(state)
    view, source = estimator_view(scene, state)
    assert view["config"]["deadline_protocol"] == PROTOCOL and source == BATCH
    assert state == original
    state["targets"][1]["deadline"] = 80.
    with pytest.raises(ValueError, match="deadline"):
        estimator_view(scene, state)
    scene["design"].clear()
    with pytest.raises(ValueError, match="deadline"):
        estimator_view(scene, original)


def test_digest_mismatch_precedes_snapshot_decoding(tmp_path):
    archive = tmp_path/"record.json"
    archive.write_text("invalid data")
    with pytest.raises(ValueError, match="digest"):
        verified(archive, "0"*64)
