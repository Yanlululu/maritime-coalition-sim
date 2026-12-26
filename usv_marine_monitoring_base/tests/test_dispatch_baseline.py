"""Dispatch-time scheduler, including unsupported and single-vessel help cases."""
from copy import deepcopy
from math import dist, hypot

import numpy as np
import pytest

from env.thesis import generate_batch
from env.world import World
from scheduling import BaseEfficacyEstimator, EfficacyEstimate, decode_plan
from scheduling.dispatch_baseline import DispatchBaseline
from scheduling.model_core import state_maps, validate_decision


def _batch():
    return World(generate_batch(9, 4, 0, split="dev", deadline=300.))


def _struggling():
    # A and B are on the ring, C is still approaching. D is already in a
    # position to complete angular coverage but currently idle.
    hull = np.zeros((6, 6))
    hull[:, :2] = [[16., 0.], [-8., 14.], [110., 0.], [-8., -14.], [50., 30.], [50., -30.]]
    world = World(dict(
        n_usv=6, n_targets=1, usv_state=hull, initial_assignments=[0, 0, 0, -1, -1, -1],
        target_pos=[[0., 0.]], target_velocity=[[0., 0.]], target_heading=[0.],
        targets=[dict(id=0, mode="linear", max_speed=0., max_turn_rate=0., deadline=200.)],
        config={"horizon": 200.},
    ))
    state = world.global_state()
    state["time"] = 20.
    assert state["targets"][0]["effective"] == [0, 1]
    return state


class _Fixture(BaseEfficacyEstimator):
    time_origin = "dispatch"

    def __init__(self, base, reinforced):
        self.times = {3: base, 4: reinforced}

    def estimate(self, global_state, target_id, members, *, start_time, arrival_times):
        return EfficacyEstimate(.9, self.times[len(members)])


def test_speed_nearest_dispatches_parallel_and_reuses_only_released_members():
    world = _batch()
    state = world.global_state()
    boats, targets = state_maps(state)
    scheduler = DispatchBaseline(strategy="speed_nearest")
    decision = scheduler.schedule(state)
    meta = decision.metadata
    assert meta["valid"] == meta["proposals"] == 1
    assert not meta["allow_reinforcement"]
    by_speed = sorted(targets, key=lambda j: (-hypot(*targets[j]["velocity"]), j))
    assert [c["target_id"] for c in decision.new_coalitions] == by_speed[:3]
    assert decision.pending_order == by_speed[3:]
    free = set(boats)
    for crew in decision.new_coalitions:
        target = targets[crew["target_id"]]
        nearest = sorted(free, key=lambda i: (dist(boats[i]["position"], target["position"]), i))
        assert set(crew["members"]) == set(nearest[:3])
        free.difference_update(crew["members"])
    assert not free
    decoded = scheduler.last_decode
    first = min((decoded.timings[j] for j in by_speed[:3]), key=lambda x: x.release_time)
    successor = decoded.timings[by_speed[-1]]
    assert successor.dispatch_time == first.release_time > 0.
    assert set(successor.members) == set(first.members)
    for i in first.members:
        assert successor.nominal_state["member_positions"][i] == first.release_states[i]["position"]
    t = targets[by_speed[-1]]
    assert successor.nominal_state["target_position"] == pytest.approx(
        [x + first.release_time*v for x, v in zip(t["position"], t["velocity"])])
    assert decode_plan(state, decision, scheduler.estimator).timings == decoded.timings
    assert world.global_state() == state
    world.apply_decision(decision)
    assert world.time == 0. and not any(world.confirmed)
    assert set(world.assignments) == set(by_speed[:3])


def test_hidden_motion_specs_are_irrelevant_and_strict_selection_is_auditable():
    state = _batch().global_state()
    state["targets"][3].update(position=[75., 0.], velocity=[2.2, 0.])
    for t in state["targets"][:3]:
        t["velocity"] = [.15, .2]
    hidden = deepcopy(state)
    for t in hidden["targets"]:
        for key in ("mode", "difficulty", "agility", "max_speed", "max_turn_rate",
                    "cruise_speed", "cruise_heading", "response_time", "acceleration_max"):
            t.pop(key, None)
    original = deepcopy(state)
    choice = DispatchBaseline().schedule(state)
    assert state == original
    assert choice == DispatchBaseline().schedule(hidden)
    assert choice.new_coalitions[0]["target_id"] == 3
    meta = choice.metadata
    log = meta["candidate_log"]
    assert meta["proposals"] == len(log) == len({c["key"] for c in log}) > 1
    values = [c["objective"] for c in log if c["valid"]]
    assert min(values) == meta["strict_best"]
    minimum = min(values)[0]
    band = minimum + meta["epsilon"] if minimum > 0. else 0.
    assert meta["selected"] == min((v for v in values if v[0] <= band), key=lambda v: v[::-1])


@pytest.mark.parametrize("reason", ["missing_duration", "no_intercept", "insufficient_hold_budget"])
def test_unsupported_forecast_dispatches_idle_triples_without_fake_times(reason):
    world = _batch()
    state = world.global_state()
    scheduler = DispatchBaseline()
    scheduler.schedule(state)
    assert scheduler.last_decode is not None
    if reason == "missing_duration":
        scheduler.estimator = _Fixture(None, None)
    elif reason == "no_intercept":
        state["targets"][0].update(position=[100., 0.], velocity=[5., 0.])
    else:
        state["time"] = state["config"]["horizon"] - .5
    decision = scheduler.schedule(state)
    meta = decision.metadata
    assert meta["local_fallback"] and not meta["valid"] and meta["unsupported"]
    assert all(v["objective"] is None and v["invalid_reasons"] for v in meta["candidate_log"])
    assert not {"batch_makespan", "remaining_makespan", "selected", "strict_best"} & meta.keys()
    assert scheduler.last_decode is None
    assert len(decision.new_coalitions) == 3 and len(decision.pending_order) == 1
    assert not decision.reinforcements
    validate_decision(state, decision, require_complete_plan=True)
    if reason == "missing_duration":
        world.apply_decision(decision)
        waiting = scheduler.schedule(world.global_state())
        assert not waiting.new_coalitions and not waiting.reinforcements
        assert waiting.pending_order == decision.pending_order
        assert waiting.metadata["local_fallback"]


@pytest.mark.parametrize("base, reserve, add", [(20., 9., True), (20., 20., False),
                                                (20., 40., False), (20., None, False),
                                                (None, 12., True), (None, None, False)])
def test_help_is_compared_to_maintenance_and_ties_do_not_reinforce(base, reserve, add):
    state = _struggling()
    scheduler = DispatchBaseline(estimator=_Fixture(base, reserve))
    decision = scheduler.schedule(state)
    log = decision.metadata["candidate_log"]
    assert len(log) == 2 and log[0]["key"][0] == ()
    assert log[1]["reserve_eta_s"] == 0.
    assert decision.reinforcements == ([dict(target_id=0, members=[3])] if add else [])
    assert decision.metadata["local_fallback"] == (base is None and reserve is None)
    if add:
        assert set(scheduler.last_decode.timings[0].members) == {0, 1, 2, 3}


@pytest.mark.parametrize("case", ["early", "no_service", "progress", "late", "already_added",
                                  "disabled", "speed_nearest"])
def test_do_not_fill_every_team_just_because_time_has_elapsed(case):
    state = _struggling()
    target = state["targets"][0]
    opts = {}
    if case == "early":
        state["time"] = 5.
    elif case == "no_service":
        target["effective"] = []
    elif case == "progress":
        target["hold"] = 2.
    elif case == "late":
        for u in state["usvs"][3:]:
            u["position"] = [200., 100.]
    elif case == "already_added":
        target["members"].append(3)
        state["usvs"][3].update(status="ENGAGED", target_id=0)
    elif case == "disabled":
        opts["allow_reinforcement"] = False
    else:
        opts["strategy"] = "speed_nearest"
    decision = DispatchBaseline(estimator=_Fixture(20., 9.), **opts).schedule(state)
    assert not decision.reinforcements and decision.metadata["proposals"] == 1


def test_invalid_protocol_is_rejected():
    state = _batch().global_state()
    state["targets"][0]["deadline"] -= 1.
    with pytest.raises(ValueError, match="batch deadline"):
        DispatchBaseline().schedule(state)
    with pytest.raises(ValueError, match="strategy"):
        DispatchBaseline(strategy="unknown")
    est = _Fixture(None, None)
    est.time_origin = "last_arrival"
    with pytest.raises(ValueError, match="dispatch"):
        DispatchBaseline(estimator=est)
