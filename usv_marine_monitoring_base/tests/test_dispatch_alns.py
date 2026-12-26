"""Complete-plan ALNS checks on the common dispatch clock."""
from copy import deepcopy

import pytest

from env.thesis import generate_batch
from env.world import COURSE_FRAME, World
from scheduling.base import ScheduleDecision
from scheduling.dispatch_alns import DispatchALNS
from scheduling.model_core import (AnalyticEfficacyEstimator, BaseEfficacyEstimator,
                                   EfficacyEstimate, decode_plan, validate_decision)


class Table(BaseEfficacyEstimator):
    time_origin = "dispatch"

    def __init__(self, values):
        self.values = values

    def estimate(self, global_state, target_id, members, *, start_time, arrival_times):
        return EfficacyEstimate(*self.values.get((target_id, len(members)), (.9, None)))


def scene(*, busy=False, targets=2):
    batch = generate_batch(6, targets, 0, split="dev", deadline=210.)
    if busy:
        batch["initial_assignments"] = [0, 0, 0, -1, -1, -1]
    return World(batch, config=dict(integrator="midpoint", role_frame=COURSE_FRAME))


def plan_from_log(key):
    additions, pending = key
    return ScheduleDecision(
        reinforcements=[dict(target_id=j, members=list(m)) for j, m in additions],
        pending_order=[j for j, m in pending], pending_coalitions={j: list(m) for j, m in pending})


def test_wait_for_all_six_instead_of_starting_a_partial_team():
    world = scene(busy=True)
    state = world.global_state()
    # Full crew available at t=10, finishing at t=24. A ready triple
    # is faster but below the probability floor. No other team is supported.
    estimator = Table({(0, 3): (.9, 10.), (1, 3): (.4, 12.), (1, 6): (.9, 14.)})
    scheduler = DispatchALNS(estimator=estimator)
    decision = scheduler.schedule(state)
    assert not decision.new_coalitions and not decision.reinforcements
    assert decision.pending_coalitions == {1: list(range(6))}
    assert decision.metadata["wait_for_crew"][0]["wait_despite_idle_triple"]
    timing = scheduler.last_decode.timings[1]
    assert timing.dispatch_time == 10. and timing.completion_time == 24.
    assert timing.dispatch_time < max(timing.arrival_times.values())
    assert decision.metadata["unsupported"]
    assert scheduler.last_decode.timings == decode_plan(state, decision, estimator).timings
    world.apply_decision(decision)
    assert world.time == 0. and list(world.assignments) == [0]*3 + [-1]*3
    assert not world.confirmed.any()


def test_reinforcement_occupies_one_idle_member_until_revised_completion():
    world = scene(busy=True)
    state = world.global_state()
    scheduler = DispatchALNS(estimator=Table({(0, 3): (.7, 38.), (0, 4): (.91, 18.),
                                              (1, 3): (.95, 12.), (1, 6): (.95, 9.)}))
    result = scheduler.schedule(state)
    assert len(result.reinforcements) == 1 and not result.new_coalitions
    assert result.pending_coalitions == {1: list(range(6))}
    assert scheduler.last_decode.timings[1].dispatch_time == 18.
    assert scheduler.last_decode.timings[1].completion_time == 27.
    assert scheduler.last_decode.timings[0].members[:3] == (0, 1, 2)
    new_id, = result.reinforcements[0]["members"]
    world.apply_decision(result)
    assert all(world.assignments[i] == 0 for i in (0, 1, 2, new_id))
    assert world.time == 0. and (world.release_time < 0.).all()


@pytest.mark.parametrize("p,optimal_size", [(.8, 3), (.78, 4)])
def test_strict_search_then_zero_or_fixed_minimum_band(p, optimal_size):
    state = scene().global_state()
    state["targets"][1]["confirmed"] = True
    scheduler = DispatchALNS(estimator=Table({
        (0, 3): (p, 100.), (0, 4): (p-.005, 80.), (0, 5): (p-.015, 50.)}))
    result = scheduler.schedule(state)
    meta = result.metadata
    assert len(result.new_coalitions[0]["members"]) == optimal_size
    assert meta["strict_best"] == pytest.approx((.8-p, 100.))
    assert meta["selected"][1] == (100. if optimal_size == 3 else 80.)
    for row in meta["alns_operator_history"]:
        assert row["best_before"] == row["best_after"] == row["current_after"] == meta["strict_best"]
        assert not row["accepted"]


def test_full_decode_of_every_logged_insertion_matches_incremental_search():
    state = scene(targets=3).global_state()
    untouched = deepcopy(state)
    scheduler = DispatchALNS(seed=41, iterations=7)
    decision = scheduler.schedule(state)
    meta = decision.metadata
    assert state == untouched
    assert decision == DispatchALNS(seed=41, iterations=7).schedule(state)
    log = meta["candidate_log"]
    assert len(log) == len({row["key"] for row in log})
    assert any(r["reused_prefix"] > 0 for r in log)
    objectives = []
    for row in log:
        plan = plan_from_log(row["key"])
        whole = decode_plan(state, plan, scheduler.estimator)
        assert set(whole.timings) == {0, 1, 2}
        assert whole.valid_for_selection == row["valid"]
        assert whole.invalid_reasons == row["invalid_reasons"]
        if row["valid"]:
            assert whole.objective.as_tuple() == row["objective"]
            objectives.append(row["objective"])
        else:
            assert row["objective"] is None
    assert min(objectives) == meta["strict_best"]
    assert decode_plan(state, decision, scheduler.estimator).timings == scheduler.last_decode.timings
    history = meta["alns_operator_history"]
    assert len(history) == 7
    assert {row["destroy"] for row in history} == {"random_remove", "related_remove"}
    assert {row["repair"] for row in history} == {"greedy_repair", "regret2_repair"}
    assert history[-1]["weights_after"] != meta["initial_operator_weights"]
    for row in history:
        assert row["best_after"] <= row["best_before"]
        assert row["accepted"] == (row["candidate"] is not None and row["candidate"] < row["current_before"])
        assert row["current_after"] == (row["candidate"] if row["accepted"] else row["current_before"])
        for step in row["repair_trace"]:
            opts = step["options"]
            if row["repair"] == "greedy_repair":
                assert step["objective"] == min(v["best"] for v in opts.values())
            else:
                def priority(j):
                    x, y = opts[j]["best"], opts[j]["second"]
                    return (y is None, y[0]-x[0] if y else 0., y[1]-x[1] if y else 0., -j)
                assert step["target_id"] == max(opts, key=priority)
    second = scheduler.schedule(state)
    assert second.metadata["initial_operator_weights"] == history[-1]["weights_after"]


def test_unavailable_duration_is_never_compared_and_cache_is_event_local():
    world = scene(targets=3)
    state = world.global_state()
    estimator = Table({(j, 3): (.9, 10.) for j in range(3)})
    scheduler = DispatchALNS(estimator=estimator, iterations=2)
    scheduler.schedule(state)
    assert scheduler.last_decode is not None
    estimator.values.clear()
    result = scheduler.schedule(state)
    validate_decision(state, result, require_complete_plan=True)
    meta = result.metadata
    assert scheduler.last_decode is None and meta["valid"] == 0
    assert meta["local_fallback"] and "selected" not in meta and "strict_best" not in meta
    assert all(r["objective"] is None and r["invalid_reasons"] for r in meta["candidate_log"])
    assert all(r["current_after"] is None and r["best_after"] is None for r in meta["alns_operator_history"])
    assert len(result.new_coalitions) == 2 and len(result.pending_order) == 1
    assert sorted(i for item in result.new_coalitions for i in item["members"]) == list(range(6))


def test_no_unstarted_tasks_and_untrusted_clock_contracts():
    state = scene(busy=True).global_state()
    state["targets"][1]["confirmed"] = True
    result = DispatchALNS().schedule(state)
    assert not result.metadata["alns_operator_history"]
    assert not result.new_coalitions and not result.pending_order
    with pytest.raises(ValueError, match="dispatch"):
        DispatchALNS(estimator=AnalyticEfficacyEstimator())
    with pytest.raises(ValueError, match="iteration"):
        DispatchALNS(iterations=-1)
    state["targets"][0]["deadline"] -= 1.
    with pytest.raises(ValueError, match="deadline"):
        DispatchALNS().schedule(state)


def test_repair_recovers_a_supported_mixed_size_plan_when_no_seed_is_supported():
    state = scene().global_state()
    scheduler = DispatchALNS(estimator=Table({(0, 4): (.9, 11.), (1, 3): (.9, 12.)}),
                             max_removal=1, iterations=8)
    result = scheduler.schedule(state)
    meta = result.metadata
    assert all(not row["valid"] for row in meta["candidate_log"] if row["origin"] == "seed")
    assert meta["valid"] and not meta["local_fallback"]
    assert [len(scheduler.last_decode.timings[j].members) for j in range(2)] == [4, 3]
    assert any(row["accepted"] and row["current_before"] is None for row in meta["alns_operator_history"])


def test_actual_risk_boundary_replans_using_new_state_without_assuming_a_release():
    import numpy as np
    from env.scenarios import generate_scene
    from scheduling.engine import mission_boundaries

    class Changing(BaseEfficacyEstimator):
        time_origin = "dispatch"

        def estimate(self, global_state, target_id, members, *, start_time, arrival_times):
            if len(members) == 3:
                return EfficacyEstimate(.95, 9.) if start_time < .9 else EfficacyEstimate(.3, None)
            return EfficacyEstimate(.95, 12.)

    source = generate_scene(6, 1, 29130000, split="dev")
    source["initial_assignments"] = [0]*3 + [-1]*3
    w = World(source, config={"integrator": "midpoint", "role_frame": COURSE_FRAME})
    scheduler = DispatchALNS(estimator=Changing())
    driver = mission_boundaries(w, scheduler, max_steps=7)
    boundary = next(driver)
    assert scheduler.last_decode.timings[0].completion_time == 9.
    while not boundary.done:
        boundary = driver.send(np.zeros((6, 2)))
    events = boundary.result.events
    calls = [e for e in events if e["kind"] == "schedule"]
    assert len(calls) == 2 and calls[1]["triggers"] == ["risk"]
    assert not calls[0]["decision"]["reinforcements"]
    assert len(calls[1]["decision"]["reinforcements"]) == 1
    assert calls[1]["time"] == pytest.approx(1.)
    assert scheduler.last_decode.timings[0].completion_time == pytest.approx(13.)
    assert len(w._crews[0]) == 4 and (w.release_time < 0.).all()
    assert w.time == pytest.approx(1.4)
