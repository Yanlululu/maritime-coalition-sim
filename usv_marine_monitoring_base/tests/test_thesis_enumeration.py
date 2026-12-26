"""Algebraic fixtures for the finite-grid diagnostic, not physical observations."""

from itertools import product

import pytest

from scripts.enumerate_thesis_configs import (
    GRID, MATCHINGS, REFERENCE, VECTORS, contrasts, summarize,
)


def fixture_rows(interaction=1.):
    result = []
    for i, j in product(range(6), range(9)):
        a, b = int(i == 1), int(j == 4)
        weighted = dict(approach=4.-a, coverage=3.-2*b, hold=1.,
                        safety=1.-interaction*a*b, penalty=0.)
        result.append(dict(pi=MATCHINGS[i], lambdas=VECTORS[j], weighted=weighted,
                           J=sum(weighted.values()), hypothetical_chord_crossings=0,
                           guard_interventions=0, hold_resets=0, recovered=False,
                           target_confirmed=False, reason="running", penalty=0.))
    return result


def test_grid_contains_complete_permutations_and_heterogeneous_member_vectors():
    assert len(GRID) == len(set(GRID)) == 54
    assert len(MATCHINGS) == 6 and all(sorted(pi) == [0, 1, 2] for pi in MATCHINGS)
    assert {v[0] for v in VECTORS if len(set(v)) == 1} == {0., .5, 1.}
    assert sum(len(set(v)) == 3 for v in VECTORS) == 6
    assert REFERENCE == (.5, .5, .5)


def test_restricted_grid_gains_and_interaction_are_distinct():
    rows = fixture_rows()
    result = contrasts(rows, MATCHINGS[0])
    assert result == contrasts(rows[::-1], MATCHINGS[0])
    assert result["arms"]["pi_only"]["gain"] == 1.
    assert result["arms"]["lambda_only"]["gain"] == 2.
    assert result["arms"]["joint"]["gain"] == 4.
    assert result["arms"]["joint"]["rank"] == 1
    assert result["arms"]["joint"]["weighted_gain"]["safety"] == 1.
    assert result["strict_joint_gain"] == 2.
    assert result["max_abs_interaction"] == 1.
    assert result["unpenalized_rectangles"] == 40
    additive = contrasts(fixture_rows(0.), MATCHINGS[0])
    assert additive["max_abs_interaction"] == 0. and additive["strict_joint_gain"] == 1.


def test_reject_duplicate_missing_and_unexplained_grid_results():
    rows = fixture_rows()
    with pytest.raises(ValueError, match="full grid"):
        contrasts(rows[:-1] + rows[:1], MATCHINGS[0])
    with pytest.raises(ValueError, match="full grid"):
        contrasts(rows[:-1], MATCHINGS[0])
    rows[0]["J"] = 0.
    with pytest.raises(ValueError, match="Components"):
        contrasts(rows, MATCHINGS[0])


def test_missing_landmark_is_an_attempt_without_a_rank_or_zero_loss():
    unavailable = dict(phase="mid_hold", key="one", available=False,
                       unavailable_reason="landmark_not_reached_before_termination")
    summary = summarize([unavailable])
    assert summary["all"]["attempts"] == 1 and summary["all"]["observed"] == 0
    assert "joint" not in summary["mid_hold"]
    with pytest.raises(ValueError, match="Duplicate"):
        summarize([unavailable, unavailable])
