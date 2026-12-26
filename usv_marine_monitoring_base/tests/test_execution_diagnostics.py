"""Explicit developmental checks for the controlled execution comparisons."""
from copy import deepcopy
import numpy as np
import pytest

from scripts.diagnose_execution import case_key, classify, design, sensitivity, setup
from scheduling.baselines import Fixed3Parallel


def test_balanced_context_pairs_have_the_same_physical_start():
    cases = list(design())
    assert len(cases) == len({case_key(*c) for c in cases}) == 72
    assert len({c[0]["id"] for c in cases}) == 8
    assert len([c for c in cases if c[2] == "isolated"]) == 20
    for batch, crews, arm, focus, dt in cases:
        if arm != "isolated":
            continue
        original = deepcopy(batch)
        parallel, _, _ = setup(batch, crews, "parallel", None, dt)
        standby, _, _ = setup(batch, crews, "standby", focus, dt)
        isolated, ids, tids = setup(batch, crews, arm, focus, dt)
        rolling, _, _ = setup(batch, crews, "rolling", None, dt)
        rolling.apply_decision(Fixed3Parallel().schedule(rolling.global_state()))
        assert parallel.assignments.tolist() == rolling.assignments.tolist()
        assert np.array_equal(isolated.state, parallel.state[ids])
        assert np.array_equal(standby.state, parallel.state)
        assert np.array_equal(isolated.target_pos, standby.target_pos[tids])
        assert np.array_equal(isolated.target_vel, standby.target_vel[tids])
        assert isolated.horizon == standby.horizon == parallel.horizon
        assert isolated.target_specs[0]["deadline"] == parallel.horizon
        assert np.count_nonzero(standby.assignments >= 0) == 3
        assert standby._crews[focus].tolist() == ids
        assert batch == original


def test_stage_uses_actual_resets_without_treating_them_as_terminal():
    assert classify(False, False, 0, 0, 0, 6, 2) == "pending"
    assert classify(False, True, 2, 0, 0, 6, 2) == "insufficient_in_ring"
    assert classify(False, True, 3, 0, 0, 3, 2) == "gap_excess"
    assert classify(False, True, 3, .4, 0, 2, 2) == "holding_incomplete"
    assert classify(False, True, 2, 0, 1, 6, 2) == "hold_interrupted"
    assert classify(True, True, 3, 8, 4, 2, 2) == "confirmed"


def test_sensitivity_only_interpolates_common_times_and_rejects_unpaired_starts():
    row = dict(scene="example", arm="rolling", reason="timeout", collision=None,
               dt=.05, elapsed_s=.45, tasks={"0": {"resets": 2, "completion_s": None}})
    fine = dict(row, dt=.025, elapsed_s=.6)
    def linear(times):
        xy = np.column_stack((times, 2*np.asarray(times)))[:, None, :]
        return dict(state=xy.copy(), time=np.array(times), target_pos=xy)
    a, b = linear([0., .2, .4, .45]), linear([0., .175, .375, .575, .6])
    summary = sensitivity(row, fine, a, b)
    assert summary["through_s"] == .4 and summary["hull_rmse_m"] < 1e-12
    b["state"][0] += 1
    with pytest.raises(ValueError, match="Unpaired"):
        sensitivity(row, fine, a, b)


def test_exploratory_screen_preserves_discrete_disagreement_even_with_small_errors():
    from scripts.diagnose_execution import numerical_review
    same = dict(terminal="timeout", context=None, t=90., confirmed_s=[None, 35.], resets=[1, 2])
    pair = dict(coarse=same, fine=dict(same), hull_max_m=.01, target_max_m=.03)
    assert numerical_review(pair)["review_required"] is False
    pair["fine"].update(t=90.21, confirmed_s=[80., 35.21], resets=[0, 2])
    assert set(numerical_review(pair)["differences"]) == {
        "stop_time", "resets", "confirmation_0", "completion_time_1"}
    pair.update(fine=dict(same), target_max_m=.51)
    assert numerical_review(pair)["differences"] == ["position"]


def test_one_interval_refinement_replays_departure_and_rejects_state_drift():
    from scripts.diagnose_execution import local_integration
    world, _, _ = setup(*next(c for c in design() if c[2] == "isolated"))
    start = world.state.copy()
    world.step(np.full((world.n_usv, 2), .5))
    raw = dict(time=[0., world.time], state=np.stack([start, world.state]),
               thrust_N=world.last_thrust[None])
    metrics = local_integration(raw, world.current)
    assert metrics["hull_intervals"] == world.n_usv
    assert 0 < metrics["medium_to_fine_rmse_m"] < metrics["coarse_to_medium_rmse_m"]
    raw["state"][1, 1, 0] += .1
    with pytest.raises(AssertionError, match="Coarse hull replay"):
        local_integration(raw, world.current)


def test_transition_accounting_keeps_reward_on_original_assignment_and_checks_release():
    from collections import Counter
    from scripts.diagnose_execution import summarize_controls
    state = np.zeros((3, 1, 6))
    state[:, 0, 0] = [13., 15., 16.]
    target = np.zeros((3, 2, 2))
    target[:, 1, 0] = 100.
    raw = dict(time=np.array([0., .2, .4]), state=state, target_pos=target,
               assignment=np.array([[0], [1]]), hold=np.zeros((3, 2)), reward=np.array([[1.], [-1.]]),
               action=np.zeros((2, 1, 2)), projected_action=np.zeros((2, 1, 2)), guard_infeasible=np.array([False, False]))
    dispatch = dict(time=.2, target_id=1, members=[0], physical_state=state[1].tolist())
    data = dict(scene={"config": {"radius": 16.}}, dispatches=[dispatch])
    totals = Counter()
    assert summarize_controls(raw, data, totals) == [[85., 0., 0., 0.]]
    assert totals["positive_reward"] == 1 and totals["positive_without_hold_or_radial_improvement"] == 0
    dispatch["physical_state"][0][0] = 0.
    with pytest.raises(AssertionError, match="teleported"):
        summarize_controls(raw, data, Counter())


def test_frame_exposure_counts_concurrent_tasks_once_and_excludes_idle_time():
    from scripts.diagnose_execution import frame_exposure
    trace = dict(time=np.array([0., .2, .35]),
                 assignment=np.array([[0, 0, 0, 1, 1, 1], [-1, -1, -1, 1, 1, 1]]),
                 valid_counts=np.array([[3, 2], [3, 3], [3, 3]]),
                 gaps=np.array([[2., 6.], [2., 3.], [2., 2.]]))
    phases = frame_exposure(trace, 2.)
    assert phases == pytest.approx(dict(valid_configuration=.2, insufficient_in_ring=.2, gap_excess=.15))
