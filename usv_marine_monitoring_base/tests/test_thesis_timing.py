"""Explicit thesis timing contracts. Run with pytest tests/test_thesis_timing.py."""

from copy import deepcopy

import numpy as np
import pytest

from env.world import World
from scheduling import (
    BaseEfficacyEstimator, ConstraintViolation, EfficacyEstimate, ScheduleDecision, decode_plan,
    estimate_current_efficacy,
)
from scheduling.model_core import state_maps


class RecordingEstimator(BaseEfficacyEstimator):
    """Clock fixture only, not a fitted predictor or a benchmark result."""

    time_origin = "dispatch"

    def __init__(self):
        self.views = {}

    def estimate(self, global_state, target_id, members, *, start_time, arrival_times):
        self.views[target_id] = deepcopy(global_state)
        return EfficacyEstimate(0.9, 1.0 if target_id == 0 else 35.0)


def at_seven_seconds():
    # Three stationary effective members, one distant reserve, two idle.
    boats = np.zeros((6, 6))
    boats[:, :2] = [[16., 0.], [-8., 14.], [-8., -14.],
                    [316., 0.], [45., 30.], [50., -30.]]
    world = World(dict(
        n_usv=6, n_targets=2, usv_state=boats, initial_assignments=[0, 0, 0, -1, -1, -1],
        target_pos=[[0., 0.], [80., 0.]], target_velocity=[[0., 0.], [0., 0.]],
        target_heading=[0., 0.], targets=[
            dict(id=j, mode="linear", max_speed=0., max_turn_rate=0., deadline=200.)
            for j in range(2)],
    ))
    for _ in range(35):
        world.step(np.full((6, 2), -1. / 3.))
    assert world.hold[0] == pytest.approx(7.)
    return world


def plan():
    return ScheduleDecision(
        reinforcements=[{"target_id": 0, "members": [3]}],
        pending_order=[1], pending_coalitions={1: [5, 3, 4]},
    )


def test_dispatch_duration_matches_real_release_before_reinforcement_arrives():
    world = at_seven_seconds()
    state = world.global_state()
    estimator = RecordingEstimator()
    decoded = decode_plan(state, plan(), estimator)
    active, successor = decoded.timings[0], decoded.timings[1]
    assert active.diagnostics["last_arrival_s"] == pytest.approx(107.)
    assert active.start_time == active.dispatch_time == state["time"]
    assert active.completion_time == active.release_time == successor.dispatch_time
    assert successor.completion_time == pytest.approx(43.)
    assert successor.diagnostics["remaining_deadline_s"] == pytest.approx(192.)
    assert decoded.resource_release[0] == pytest.approx(8.)
    assert decoded.valid_for_selection
    assert decoded.remaining_makespan == pytest.approx(36.)
    assert decoded.batch_makespan == decoded.objective.makespan == pytest.approx(43.)
    # An unreachable reserve must release near its actual pose. It is not
    # moved to the target center or forced onto its assigned reference slot.
    forecast = active.release_states
    assert set(u["role"] for u in forecast.values()) == {0, 1, 2, 3}
    assert len({tuple(u["position"]) for u in forecast.values()}) == 4
    assert np.linalg.norm(forecast[3]["position"]) > 300.
    for uid, member in forecast.items():
        displacement = np.asarray(member["position"]) - world.state[uid, :2]
        assert np.linalg.norm(displacement) <= member["nominal_speed_limit"] + 1e-9
        assert abs(member["heading"]) <= member["nominal_yaw_rate_limit"] + 1e-9
    assert successor.nominal_state["member_positions"][3] == forecast[3]["position"]
    assert decoded.resource_states[3] == successor.release_states[3]
    assert world.global_state() == state

    world.apply_decision(plan())
    for _ in range(5):
        world.step(np.full((6, 2), -1. / 3.))
    assert world.completion_times[0] == pytest.approx(active.completion_time)
    assert world.status[3] == "IDLE"
    assert world.release_time[3] == pytest.approx(8.)
    assert world.state[3, 0] == 316.


def test_candidate_post_dispatch_features_match_world_and_reset_for_new_tasks():
    world = at_seven_seconds()
    state = world.global_state()
    saved = deepcopy(state)
    estimator = RecordingEstimator()
    estimate_current_efficacy(state, 0, [3, 2, 1, 0], estimator)
    risk_view = estimator.views[0]
    decoded = decode_plan(state, plan(), estimator)
    assert estimator.views[0] == risk_view
    assert state == saved
    world.apply_decision(plan())
    predicted, tasks = state_maps(risk_view)
    actual, actual_tasks = state_maps(world.global_state())
    assert predicted == {uid: actual[uid] for uid in (0, 1, 2, 3)}
    for key in ("members", "effective", "max_gap", "hold", "started_at"):
        assert tasks[0][key] == actual_tasks[0][key]
    assert predicted[3]["reinforcement"] and predicted[3]["status"] == "APPROACHING"

    next_crew, next_tasks = state_maps(estimator.views[1])
    assert next_tasks[1]["members"] == [3, 4, 5]
    assert next_tasks[1]["hold"] == 0.0
    assert next_tasks[1]["started_at"] == pytest.approx(8.)
    assert next_crew[3]["release_time"] == pytest.approx(8.)
    for key in ("position", "velocity", "heading", "body_velocity"):
        assert next_crew[3][key] == decoded.timings[0].release_states[3][key]
    assert all(u["target_id"] == 1 and not u["reinforcement"] for u in next_crew.values())


def test_expired_or_insufficient_budget_never_requests_conditional_time():
    state = at_seven_seconds().global_state()
    estimator = RecordingEstimator()
    state["targets"][1]["deadline"] = 7.5
    task = decode_plan(state, plan(), estimator).timings[1]
    assert task.diagnostics["remaining_deadline_s"] == 0.
    assert task.probability == 0. and not task.diagnostics["conditional_time_defined"]
    assert 1 not in estimator.views
    state["targets"][1]["deadline"] = 200.
    state["config"]["horizon"] = 12.
    task = decode_plan(state, plan(), estimator).timings[1]
    assert task.diagnostics["remaining_deadline_s"] == pytest.approx(4.)
    assert task.probability == 0. and task.diagnostics["insufficient_time"]
    assert 1 not in estimator.views


def test_legacy_clock_is_preserved_and_cached_timings_cannot_cross_origins():
    state = at_seven_seconds().global_state()
    estimator = RecordingEstimator()
    estimator.time_origin = BaseEfficacyEstimator.time_origin
    legacy = decode_plan(state, plan(), estimator)
    assert legacy.timings[0].start_time == pytest.approx(107.)
    assert legacy.timings[0].release_time == pytest.approx(108.)
    estimator.time_origin = "dispatch"
    fresh = decode_plan(state, plan(), estimator, previous=legacy, changed_from=1)
    assert fresh.reused_prefix == 0
    assert fresh.timings == decode_plan(state, plan(), estimator).timings
    assert fresh.timings[0].release_time == pytest.approx(8.)
    estimator.time_origin = "unknown"
    with pytest.raises(ValueError, match="time_origin"):
        decode_plan(state, plan(), estimator)


def small_case():
    # At t=7 crew 012 is busy. Crew 678 can start now. There are still
    # three other idle vessels, but the planned crew 0345 requires vessel 0.
    state = at_seven_seconds().global_state()
    state.update(t0=2., n_usv=9, n_targets=3, active_target_ids=[0, 1, 2])
    state["usvs"][3]["position"] = [30., -10.]
    for uid in range(6, 9):
        state["usvs"].append(dict(state["usvs"][4], id=uid, position=[30., 8.*uid]))
    state["targets"].append(dict(state["targets"][1], id=2, position=[50., 65.]))
    decision = ScheduleDecision(pending_order=[1, 2], pending_coalitions={1: [0, 3, 4, 5], 2: [6, 7, 8]})
    return state, decision


class ManualEstimator(RecordingEstimator):
    def estimate(self, global_state, target_id, members, *, start_time, arrival_times):
        self.views[target_id] = deepcopy(global_state)
        duration = {0: 10. if len(members) > 3 else 20., 1: 35., 2: 14.}[target_id]
        return EfficacyEstimate(.9, duration)


def test_manual_parallel_wait_and_reinforcement_propagation():
    state, decision = small_case()
    estimator = ManualEstimator()
    unassisted = decode_plan(state, decision, estimator)
    assert unassisted.timings[0].completion_time == pytest.approx(27.)
    assert unassisted.timings[1].dispatch_time == pytest.approx(27.)
    assert unassisted.timings[2].dispatch_time == pytest.approx(7.)
    assert unassisted.timings[2].completion_time == pytest.approx(21.)
    assert unassisted.batch_makespan == pytest.approx(60.)  # 27 + 35 - 2
    assert unassisted.remaining_makespan == pytest.approx(55.)
    decision.reinforcements = [{"target_id": 0, "members": [3]}]
    assisted = decode_plan(state, decision, estimator, previous=unassisted, changed_from=2)
    assert assisted.valid_for_selection and assisted.reused_prefix == 0
    assert assisted.timings[1].dispatch_time == assisted.timings[0].release_time == pytest.approx(17.)
    assert assisted.timings[2] == unassisted.timings[2]
    assert assisted.batch_makespan == pytest.approx(50.)
    assert assisted.timings == decode_plan(state, decision, estimator).timings
    # A simultaneous new assignment of vessel 3 would be an illegal withdrawal.
    decision.new_coalitions = [{"target_id": 1, "members": [3, 4, 5]}]
    decision.pending_order, decision.pending_coalitions = [2], {2: [6, 7, 8]}
    with pytest.raises(ConstraintViolation, match="CURRENT_MUTEX"):
        decode_plan(state, decision, estimator)


def test_member_forecast_survives_prefix_reuse_and_waiting_for_later_release():
    state, decision = small_case()
    estimator = ManualEstimator()
    first = decode_plan(state, decision, estimator)
    # Task 2 needs member 1 from task 0, and member 3 from the later task 1.
    decision.pending_coalitions[2] = [6, 3, 1]
    cached = decode_plan(state, decision, estimator, previous=first, changed_from=1)
    assert cached.reused_prefix == 1 and cached.recomputed_tasks == 1
    assert cached.timings[2].dispatch_time == pytest.approx(62.)
    early = cached.timings[0].release_states[1]
    late = cached.timings[1].release_states[3]
    usvs, _ = state_maps(estimator.views[2])
    assert usvs[1]["position"] == pytest.approx(np.array(early["position"]) + 35*np.array(early["velocity"]))
    assert usvs[3]["position"] == late["position"]
    assert usvs[1]["heading"] == early["heading"]
    assert usvs[3]["velocity"] == late["velocity"]
    full = decode_plan(state, decision, estimator)
    assert cached.timings == full.timings and cached.objective == full.objective
    assert cached.resource_states == full.resource_states
    assert cached.resource_release == full.resource_release
    assert cached.resource_positions == full.resource_positions
    decision.pending_coalitions[2].reverse()
    shuffled = decode_plan(state, decision, estimator)
    assert shuffled.timings[2].release_states == full.timings[2].release_states


@pytest.mark.parametrize("prediction", [
    EfficacyEstimate(.7, None), EfficacyEstimate(.7, 0.), EfficacyEstimate(.7, float("nan")),
    EfficacyEstimate(.7, 500.), EfficacyEstimate(.7, .1), EfficacyEstimate(0., 20.),
    EfficacyEstimate(.7, 20., {"conditional_time_defined": False}),
])
def test_unsupported_time_has_no_objective_and_blocks_only_dependent_tasks(prediction):
    class Unsupported(ManualEstimator):
        def estimate(self, global_state, target_id, members, **kwargs):
            if target_id == 0:
                return prediction
            return super().estimate(global_state, target_id, members, **kwargs)

    state, decision = small_case()
    estimator = Unsupported()
    result = decode_plan(state, decision, estimator)
    assert not result.valid_for_selection
    assert result.objective is result.remaining_makespan is result.batch_makespan is None
    assert result.timings[0].completion_time is result.timings[0].release_time is None
    assert result.invalid_reasons[1] == "unknown_predecessor_release"
    assert result.timings[1].dispatch_time is None and 1 not in estimator.views
    assert result.resource_release[0] is None and 0 not in result.resource_states
    assert result.timings[2].completion_time == pytest.approx(21.)
