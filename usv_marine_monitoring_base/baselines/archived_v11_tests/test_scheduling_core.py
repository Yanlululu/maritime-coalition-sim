"""Focused scheduler contract and resource-time constraint tests."""

from copy import deepcopy

import pytest

from scheduling import (
    BaseEfficacyEstimator,
    ConstraintViolation,
    EfficacyEstimate,
    Fixed3Parallel,
    GenericALNS,
    NearestDistance,
    NoReinforcement,
    ScheduleDecision,
    check_hard_constraints,
    decode_plan,
    lexicographic_objective,
    validate_decision,
)


def make_state(n_usv=9, n_targets=4, active=False):
    state = {
        "time": 0.0, "n_usv": n_usv, "n_targets": n_targets,
        "config": {"p_min": 0.8, "usv_max_speed": 1.0},
        "usvs": [{"id": i, "position": [0.0, 0.0], "velocity": [0.0, 0.0],
                  "heading": 0.0, "body_velocity": [0.0, 0.0, 0.0],
                  "status": "IDLE", "target_id": -1, "status_since": 0.0,
                  "release_time": None} for i in range(n_usv)],
        "targets": [{"id": j, "position": [0.0, 0.0], "velocity": [0.0, 0.0],
                     "heading": 0.0, "max_speed": 0.0, "max_turn_rate": 0.0,
                     "agility": 0.0, "mode": "straight", "deadline": 1000.0,
                     "confirmed": False, "members": [], "effective": [],
                     "hold": 0.0, "max_gap": 0.0, "radius": 0.0,
                     "T_hold": 10.0, "hold_resets": 0, "started_at": None}
                    for j in range(n_targets)],
    }
    if active:
        state["targets"][0].update(members=[0, 1, 2], effective=[0, 1, 2], started_at=0.0)
        for uid in [0, 1, 2]:
            state["usvs"][uid].update(status="ENGAGED", target_id=0)
    return state


class ConstantEstimator(BaseEfficacyEstimator):
    def __init__(self, probability=0.9, service_time=10.0):
        self.probability = probability
        self.service_time = service_time
        self.calls = 0

    def estimate(self, global_state, target_id, members, *, start_time, arrival_times):
        self.calls += 1
        return EfficacyEstimate(self.probability, self.service_time)


class CardinalityEstimator(BaseEfficacyEstimator):
    def estimate(self, global_state, target_id, members, *, start_time, arrival_times):
        return EfficacyEstimate(min(0.99, 0.3 + 0.1 * len(members)), 10.0)


def issue_codes(state, decision, **kwargs):
    return {issue.code for issue in check_hard_constraints(state, decision, **kwargs)}


@pytest.mark.parametrize("members", [[0, 1], list(range(7))])
def test_new_coalition_requires_three_to_six(members):
    state = make_state()
    d = ScheduleDecision(new_coalitions=[{"target_id": 0, "members": members}])
    assert "COALITION_SIZE" in issue_codes(state, d)


@pytest.mark.parametrize("members", [[0, 1, 2], list(range(6))])
def test_three_and_six_are_legal(members):
    validate_decision(make_state(), ScheduleDecision(new_coalitions=[{"target_id": 0, "members": members}]))


def test_current_coalitions_are_mutually_exclusive():
    d = ScheduleDecision(new_coalitions=[
        {"target_id": 0, "members": [0, 1, 2]},
        {"target_id": 1, "members": [2, 3, 4]},
    ])
    assert "CURRENT_MUTEX" in issue_codes(make_state(), d)


def test_existing_current_overlap_is_rejected():
    state = make_state(active=True)
    state["targets"][1]["members"] = [2, 3, 4]
    assert "CURRENT_MUTEX" in issue_codes(state, ScheduleDecision())


def test_assigned_usv_cannot_be_withdrawn_or_reassigned():
    d = ScheduleDecision(new_coalitions=[{"target_id": 1, "members": [0, 3, 4]}])
    codes = issue_codes(make_state(active=True), d)
    assert {"NOT_IDLE", "NO_WITHDRAWAL"} <= codes


def test_active_coalition_cannot_be_replaced():
    d = ScheduleDecision(new_coalitions=[{"target_id": 0, "members": [3, 4, 5]}])
    assert "NO_WITHDRAWAL" in issue_codes(make_state(active=True), d)


def test_reinforcement_is_append_only_and_capped_at_six():
    state = make_state(active=True)
    legal = ScheduleDecision(reinforcements=[{"target_id": 0, "members": [3, 4, 5]}])
    validate_decision(state, legal)
    illegal = ScheduleDecision(reinforcements=[{"target_id": 0, "members": [3, 4, 5, 6]}])
    assert "COALITION_SIZE" in issue_codes(state, illegal)
    reused = ScheduleDecision(reinforcements=[{"target_id": 0, "members": [0]}])
    assert "NO_WITHDRAWAL" in issue_codes(state, reused)


def test_reinforcement_and_new_task_share_no_idle_member():
    d = ScheduleDecision(
        reinforcements=[{"target_id": 0, "members": [3]}],
        new_coalitions=[{"target_id": 1, "members": [3, 4, 5]}],
    )
    assert "CURRENT_MUTEX" in issue_codes(make_state(active=True), d)


def test_reinforcement_requires_an_active_target():
    d = ScheduleDecision(reinforcements=[{"target_id": 0, "members": [0]}])
    assert "NOT_ACTIVE" in issue_codes(make_state(), d)


def test_released_is_not_idle_for_immediate_assignment():
    state = make_state()
    state["usvs"][0]["status"] = "RELEASED"
    d = ScheduleDecision(new_coalitions=[{"target_id": 0, "members": [0, 1, 2]}])
    assert "NOT_IDLE" in issue_codes(state, d)


def test_future_plan_requires_matching_keys_and_distinct_members():
    d = ScheduleDecision(pending_order=[0], pending_coalitions={0: [0, 0, 1], 1: [3, 4, 5]})
    assert {"PLAN_KEYS", "DUPLICATE_MEMBER"} <= issue_codes(make_state(), d)


def test_complete_plan_covers_all_unstarted_targets_only():
    state = make_state(n_targets=3, active=True)
    d = ScheduleDecision(pending_order=[1], pending_coalitions={1: [0, 1, 2]})
    assert "INCOMPLETE_PLAN" in issue_codes(state, d, require_complete_plan=True)
    d.pending_order.append(2)
    d.pending_coalitions[2] = [0, 1, 2]
    validate_decision(state, d, require_complete_plan=True)


def test_future_plan_cannot_replace_active_members():
    d = ScheduleDecision(pending_order=[0], pending_coalitions={0: [3, 4, 5]})
    assert "NO_WITHDRAWAL" in issue_codes(make_state(active=True), d)


def test_confirmed_target_cannot_be_restarted():
    state = make_state()
    state["targets"][0]["confirmed"] = True
    d = ScheduleDecision(new_coalitions=[{"target_id": 0, "members": [0, 1, 2]}])
    assert "CONFIRMED_TARGET" in issue_codes(state, d)


def test_future_tasks_with_shared_members_never_overlap():
    state = make_state(n_targets=3)
    d = ScheduleDecision(pending_order=[0, 1, 2], pending_coalitions={0: [0, 1, 2], 1: [2, 3, 4], 2: [0, 4, 5]})
    decoded = decode_plan(state, d, ConstantEstimator())
    assert decoded.timings[0].dispatch_time == 0.0
    assert decoded.timings[1].dispatch_time == 10.0
    assert decoded.timings[2].dispatch_time == 20.0
    for first, second in zip(decoded.timings.values(), list(decoded.timings.values())[1:]):
        if set(first.members) & set(second.members):
            assert second.dispatch_time >= first.release_time


def test_disjoint_future_coalitions_run_in_parallel():
    state = make_state(n_targets=2)
    d = ScheduleDecision(pending_order=[0, 1], pending_coalitions={0: [0, 1, 2], 1: [3, 4, 5]})
    decoded = decode_plan(state, d, ConstantEstimator())
    assert decoded.timings[0].start_time == decoded.timings[1].start_time == 0.0
    assert decoded.makespan == 10.0


def test_reinforcement_updates_its_own_successor_release():
    state = make_state(n_targets=2, active=True)
    state["usvs"][3]["position"] = [100.0, 0.0]
    d = ScheduleDecision(
        reinforcements=[{"target_id": 0, "members": [3]}],
        pending_order=[1], pending_coalitions={1: [3, 4, 5]},
    )
    decoded = decode_plan(state, d, ConstantEstimator())
    assert decoded.timings[0].members == (0, 1, 2, 3)
    assert decoded.timings[0].release_time == 110.0
    assert decoded.timings[1].dispatch_time == 110.0
    assert decoded.timings[1].completion_time == 120.0


def test_new_coalition_has_to_finish_before_future_reuse():
    state = make_state(n_targets=2)
    d = ScheduleDecision(new_coalitions=[{"target_id": 0, "members": [0, 1, 2]}], pending_order=[1], pending_coalitions={1: [0, 1, 2]})
    decoded = decode_plan(state, d, ConstantEstimator())
    assert decoded.timings[1].dispatch_time == decoded.timings[0].release_time


def test_lexicographic_objective_never_exchanges_risk_for_speed():
    safer_slow = lexicographic_objective([0.8, 0.8], 100000.0, 0.8)
    risky_fast = lexicographic_objective([0.799999, 0.8], 1.0, 0.8)
    assert safer_slow < risky_fast
    assert lexicographic_objective([0.9], 9.0, 0.8) < lexicographic_objective([0.99], 10.0, 0.8)
    assert lexicographic_objective([0.5, 0.7], 1.0, 0.8).shortfall == pytest.approx(0.4)


def test_incremental_decode_matches_full_and_reuses_only_unchanged_prefix():
    state = make_state(active=True)
    estimator = ConstantEstimator()
    initial = ScheduleDecision(pending_order=[1, 2, 3], pending_coalitions={1: [0, 1, 2], 2: [3, 4, 5], 3: [0, 6, 7]})
    cached = decode_plan(state, initial, estimator)
    revised = deepcopy(initial)
    revised.pending_order = [1, 3, 2]
    revised.pending_coalitions[3] = [1, 6, 8]
    estimator.calls = 0
    incremental = decode_plan(state, revised, estimator, previous=cached, changed_from=1)
    assert estimator.calls == 2
    full = decode_plan(state, revised, estimator)
    assert incremental.timings == full.timings
    assert incremental.resource_release == full.resource_release
    assert incremental.objective == full.objective
    assert incremental.reused_prefix == 1
    assert incremental.recomputed_tasks == 2


def test_incorrect_incremental_hint_cannot_reuse_a_changed_coalition():
    state = make_state(n_targets=2)
    estimator = ConstantEstimator()
    initial = ScheduleDecision(pending_order=[0, 1], pending_coalitions={0: [0, 1, 2], 1: [3, 4, 5]})
    cached = decode_plan(state, initial, estimator)
    initial.pending_coalitions[0] = [0, 3, 6]
    incremental = decode_plan(state, initial, estimator, previous=cached, changed_from=2)
    full = decode_plan(state, initial, estimator)
    assert incremental.reused_prefix == 0
    assert incremental.timings == full.timings


def test_incremental_cache_invalidates_when_physical_snapshot_changes():
    state = make_state(n_targets=2)
    estimator = ConstantEstimator()
    plan = ScheduleDecision(pending_order=[0, 1], pending_coalitions={0: [0, 1, 2], 1: [0, 1, 2]})
    cached = decode_plan(state, plan, estimator)
    state["time"] = 0.2
    incremental = decode_plan(state, plan, estimator, previous=cached, changed_from=2)
    assert incremental.reused_prefix == 0
    assert incremental.recomputed_tasks == 2
    assert incremental.timings == decode_plan(state, plan, estimator).timings


def test_reinforcement_invalidates_cached_active_release():
    state = make_state(n_targets=2, active=True)
    state["usvs"][3]["position"] = [100.0, 0.0]
    estimator = ConstantEstimator()
    plan = ScheduleDecision(pending_order=[1], pending_coalitions={1: [3, 4, 5]})
    cached = decode_plan(state, plan, estimator)
    plan.reinforcements.append({"target_id": 0, "members": [3]})
    updated = decode_plan(state, plan, estimator, previous=cached, changed_from=1)
    assert updated.reused_prefix == 0
    assert updated.timings[1].dispatch_time == 110.0
    assert updated.timings == decode_plan(state, plan, estimator).timings


@pytest.mark.parametrize("probability, duration", [(1.1, 10), (float("nan"), 10), (0.9, -1), (0.9, float("inf"))])
def test_invalid_estimator_results_are_rejected(probability, duration):
    state = make_state(n_targets=1)
    plan = ScheduleDecision(pending_order=[0], pending_coalitions={0: [0, 1, 2]})
    with pytest.raises(ValueError):
        decode_plan(state, plan, ConstantEstimator(probability, duration))


@pytest.mark.parametrize("scheduler_cls", [NearestDistance, Fixed3Parallel, NoReinforcement, GenericALNS])
def test_every_baseline_returns_complete_valid_plan_without_mutating_time(scheduler_cls):
    state = make_state(n_usv=6, n_targets=4)
    original = deepcopy(state)
    scheduler = scheduler_cls(ConstantEstimator(), **({"iterations": 2} if scheduler_cls is GenericALNS else {}))
    decision = scheduler.schedule(state)
    validate_decision(state, decision, require_complete_plan=True)
    decode_plan(state, decision, scheduler.estimator)
    assert state == original
    assert len(decision.new_coalitions) == 2
    assert set(decision.pending_order) == {2, 3}


def test_fixed_three_starts_parallel_triples_and_never_reinforces():
    state = make_state(n_usv=9, n_targets=4, active=True)
    d = Fixed3Parallel(CardinalityEstimator()).schedule(state)
    assert d.reinforcements == []
    assert len(d.new_coalitions) == 2
    assert all(len(item["members"]) == 3 for item in d.new_coalitions)
    assert all(len(members) == 3 for members in d.pending_coalitions.values())


def test_no_reinforcement_baseline_differs_only_in_active_addition_permission():
    state = make_state(n_usv=6, n_targets=2, active=True)
    state["config"]["p_min"] = 0.95
    nearest = NearestDistance(CardinalityEstimator()).schedule(state)
    no_reinforcement = NoReinforcement(CardinalityEstimator()).schedule(state)
    assert nearest.reinforcements == [{"target_id": 0, "members": [3, 4, 5]}]
    assert nearest.new_coalitions == []
    assert no_reinforcement.reinforcements == []
    assert no_reinforcement.new_coalitions == [{"target_id": 1, "members": [3, 4, 5]}]


def test_generic_alns_preserves_reinforcements_and_never_worsens_objective():
    state = make_state(n_usv=6, n_targets=5)
    for tid, target in enumerate(state["targets"]):
        target["position"] = [float(tid * 11), float(tid % 2 * 4)]
    estimator = CardinalityEstimator()
    baseline = NearestDistance(estimator).schedule(state)
    searched = GenericALNS(estimator, iterations=3, seed=123).schedule(state)
    assert searched.reinforcements == baseline.reinforcements
    assert decode_plan(state, searched, estimator).objective <= decode_plan(state, baseline, estimator).objective
    assert set(searched.metadata["operators"]) == {"random_remove", "worst_remove", "related_remove", "greedy_repair", "regret2_repair"}
    assert any(row["weights_before"] != row["weights_after"] for row in searched.metadata["alns_operator_history"])
    replay = GenericALNS(estimator, iterations=3, seed=123).schedule(state)
    assert replay.to_dict() == searched.to_dict()


class DeadlineEstimator(BaseEfficacyEstimator):
    """Target 1 must begin early; service occupies the only available triple."""

    def estimate(self, global_state, target_id, members, *, start_time, arrival_times):
        timely = target_id != 1 or start_time <= 3.0
        return EfficacyEstimate(0.9 if timely else 0.1, 10.0)


def test_generic_search_changes_current_dispatch_when_lexicographically_better():
    state = make_state(n_usv=3, n_targets=2)
    state["targets"][0]["position"] = [1.0, 0.0]
    state["targets"][1]["position"] = [2.0, 0.0]
    original = deepcopy(state)
    estimator = DeadlineEstimator()
    nearest = NearestDistance(estimator).schedule(state)
    optimized = GenericALNS(estimator, iterations=1, seed=7).schedule(state)
    assert nearest.new_coalitions == [{"target_id": 0, "members": [0, 1, 2]}]
    assert optimized.new_coalitions == [{"target_id": 1, "members": [0, 1, 2]}]
    assert optimized.pending_order == [0]
    assert optimized.pending_coalitions == {0: [0, 1, 2]}
    nearest_decode = decode_plan(state, nearest, estimator)
    optimized_decode = decode_plan(state, optimized, estimator)
    assert optimized_decode.objective < nearest_decode.objective
    assert optimized_decode.objective.shortfall == 0.0
    assert nearest_decode.objective.shortfall == pytest.approx(0.7)
    assert optimized_decode.makespan > nearest_decode.makespan  # Risk remains the first objective.
    assert optimized.metadata["objective"] == optimized.metadata["search_objective"]
    assert optimized.metadata["search_scope"] == "all_unstarted_tasks"
    assert optimized.metadata["adaptive_operator_weights"] is True
    assert optimized.metadata["initial_operator_weights"] != optimized.metadata["final_operator_weights"]
    validate_decision(state, optimized, require_complete_plan=True)
    assert state == original


def test_generic_search_keeps_existing_active_members_and_reinforcements_fixed():
    state = make_state(n_usv=6, n_targets=3, active=True)
    state["config"]["p_min"] = 0.95
    decision = GenericALNS(CardinalityEstimator(), iterations=2, seed=7).schedule(state)
    assert decision.reinforcements == [{"target_id": 0, "members": [3, 4, 5]}]
    assert decision.new_coalitions == []
    assert set(decision.pending_order) == {1, 2}
    assert state["targets"][0]["members"] == [0, 1, 2]
    decoded = decode_plan(state, decision, CardinalityEstimator())
    assert decoded.timings[0].members == (0, 1, 2, 3, 4, 5)
    for tid in decision.pending_order:
        assert decoded.timings[tid].dispatch_time >= decoded.timings[0].release_time


def test_generic_dispatch_respects_waiting_predecessor_resource_order():
    state = make_state(n_usv=6, n_targets=3, active=True)
    scheduler = GenericALNS(ConstantEstimator(), iterations=0)
    plan = ScheduleDecision(pending_order=[1, 2], pending_coalitions={1: [0, 3, 4], 2: [3, 4, 5]})
    decoded = decode_plan(state, plan, scheduler.estimator)
    decision = scheduler._dispatch_ready(state, plan, decoded)
    assert decision.new_coalitions == []
    assert decision.pending_order == [1, 2]
    assert decode_plan(state, decision, scheduler.estimator).timings == decoded.timings


def test_decision_roundtrip_owns_nested_data():
    original = ScheduleDecision(new_coalitions=[{"target_id": 0, "members": [0, 1, 2]}], pending_order=[1], pending_coalitions={1: [0, 1, 2]})
    payload = original.to_dict()
    restored = ScheduleDecision.from_dict(payload)
    restored.new_coalitions[0]["members"].append(3)
    assert original.new_coalitions[0]["members"] == [0, 1, 2]
    assert payload["new_coalitions"][0]["members"] == [0, 1, 2]
