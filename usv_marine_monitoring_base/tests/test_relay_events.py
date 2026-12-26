"""Accounting checks for the separate controlled relay study."""
from itertools import combinations

import pytest

from scripts.collect_relay_events import CASES, SCOPE, crews, reconcile


def test_full_finite_design_includes_single_option():
    assert len(CASES) == 6
    assert sum(len(crews(n)) for n, _ in CASES) == 44
    for n, count in ((3, 1), (4, 5), (5, 16)):
        choices = crews(n)
        assert len(choices) == count
        assert {tuple(c) for c in choices} == {
            c for k in range(3, n+1) for c in combinations(range(n), k)}


def test_unavailable_requires_reason_and_zero_labels():
    source = dict(available=False, n=3, candidates=crews(3), unavailable={"reason": "timeout"})
    assert reconcile(source, [])["reached"] is False
    with pytest.raises(ValueError, match="unavailable"):
        reconcile(source, [{}])
    del source["unavailable"]
    with pytest.raises(ValueError, match="unavailable"):
        reconcile(source, [])


def test_same_size_contrasts_exclude_censoring_and_reject_missing_candidates():
    # Logic-only fixtures, not data for the probe.
    source = dict(available=True, n=4, candidates=crews(4), source_group="fixture", state_id="snapshot",
                  time_s=10., reference_dispatches=[{}, dict(target_id=1, time=10., members=list(range(4)))],
                  reference_stop_s=20., reference_reason="safe_success")
    rows = [dict(scope=SCOPE, source_group="fixture", target_id=1, state_id="snapshot", time_s=10.,
                 members=c, just_released=c, safe_confirmation=True, censored=False,
                 conditional_time_s=10., observation="confirmed", stop_s=20.) for c in crews(4)]
    rows[0].update(safe_confirmation=None, conditional_time_s=None, censored=True, observation="other_collision")
    assert not reconcile(source, rows)["both_outcomes"]
    rows[0].update(safe_confirmation=False, censored=False, observation="deadline_failure")
    assert reconcile(source, rows)["same_size_both"]
    with pytest.raises(ValueError, match="Incomplete"):
        reconcile(source, rows[1:])
    with pytest.raises(ValueError, match="Invalid relay"):
        reconcile(source, [dict(rows[0], conditional_time_s=10.)] + rows[1:])
    with pytest.raises(ValueError, match="Reference continuation"):
        reconcile(source, rows[:-1]+[dict(rows[-1], stop_s=21.)])
