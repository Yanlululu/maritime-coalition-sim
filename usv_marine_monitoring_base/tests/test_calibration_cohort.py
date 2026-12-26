"""Physical calibration labels follow real release, timeout and crew-change events."""
from collections import Counter

import numpy as np
import pytest

from env.thesis import generate_batch
from env.world import World
from scheduling.base import ScheduleDecision
from scheduling.dispatch_baseline import DispatchBaseline, MotionProxy
from scheduling.model_core import validate_decision
from scripts.collect_calibration_cohort import BUDGETS, _Recorder, collect, design


def test_train_sources_cross_orientation_fleet_and_budget_with_distinct_seeds():
    sources = list(design())
    assert len({s["seed"] for s, _ in sources}) == len(sources) == 128
    assert len({s["design"]["source_group"] for s, _ in sources}) == 128
    crossed = Counter((s["n_usv"], s["seed"] % 4, s["config"]["horizon"]) for s, _ in sources)
    assert len(crossed) == 2*4*len(BUDGETS) and set(crossed.values()) == {4}
    exposure = Counter((s["n_usv"], s["config"]["horizon"], arm) for s, arm in sources)
    for size in (6, 9):
        for horizon in BUDGETS:
            assert exposure[size, horizon, "baseline"] == 8
            for arm in ("initial_4", "initial_5", "initial_6", "first_reserve"):
                assert exposure[size, horizon, arm] == 2
    with pytest.raises(ValueError):
        list(design(split="eval"))


@pytest.mark.parametrize("k", [4, 5, 6])
def test_first_dispatch_expands_a_single_whole_team_and_defers_one_triple(k):
    world = World(generate_batch(9, 4, 0, split="train", deadline=85.))
    state = world.global_state()
    monitor = _Recorder(DispatchBaseline(), f"initial_{k}")
    proposal = monitor.schedule(state)
    validate_decision(state, proposal, require_complete_plan=True)
    assert monitor.used and [len(g["members"]) for g in proposal.new_coalitions] == [k, 3]
    assert len(proposal.pending_order) == 2
    world.apply_decision(proposal)
    assert sum(boat["status"] == "IDLE" for boat in world.global_state()["usvs"]) == 6-k
    assert all(boat["status"] == "IDLE" for boat in monitor.before["usvs"])


class Idle:
    def act(self, world):
        return np.full((world.n_usv, 2), -1./3.)


class DelayedReserve:
    estimator = MotionProxy()

    def schedule(self, state):
        plan = ScheduleDecision(pending_order=[1], pending_coalitions={1:[3, 4, 5]})
        if state["time"] == 0.:
            plan.new_coalitions = [dict(target_id=0, members=[0, 1, 2])]
        elif state["time"] >= 1.-1e-8 and len(state["targets"][0]["members"]) == 3:
            plan.reinforcements = [dict(target_id=0, members=[3])]
        return plan


def fixture(budget):
    scene = generate_batch(6, 2, 5, split="train", deadline=budget)
    scene["config"]["scheduling_period"] = 1.
    scene["current"] = [0., 0.]
    scene["target_pos"] = [[-50., 0.], [50., 0.]]
    scene["target_heading"] = [0., 0.]
    scene["target_velocity"] = [[0., 0.], [0., 0.]]
    for target in scene["targets"]:
        target.update(cruise_speed=0., max_speed=0., max_turn_rate=0.)
    state = np.zeros((6, 6))
    for j, xy in enumerate(scene["target_pos"]):
        state[j*3:j*3+3,:2] = np.asarray(xy) + [[16., 0.], [-8., 14.], [-8., -14.]]
    scene["usv_state"] = state.tolist()
    return scene


@pytest.mark.parametrize("budget,confirms", [(7.99, False), (8.0, True), (8.1, True)])
def test_pre_dispatch_input_and_member_specific_release_stay_separate_from_batch(budget, confirms):
    scene = fixture(budget)
    measured = collect(scene, Idle(), DelayedReserve())
    assert measured["reason"] == "timeout" and measured["unstarted"] == [1]
    rows = {v["event"]: v for v in measured["rows"]}
    assert rows["start"]["members_before"] == []
    assert not rows["start"]["active"] and rows["first_hold"]["active"]
    for key in ("start", "first_hold"):
        old = rows[key]
        assert old["censored"] and old["observation"] == "crew_changed"
        assert old["safe_confirmation"] is old["conditional_time_s"] is old["release_states"] is None
        assert old["observed_s"]+old["time_s"] == pytest.approx(1.)
    added = rows["reinforce"]
    assert added["members"] == [0, 1, 2, 3]
    assert added["members_before"] == added["state"]["targets"][0]["members"] == [0, 1, 2]
    assert added["state"]["usvs"][3]["status"] == "IDLE"
    assert added["state"]["time"] == pytest.approx(1.)
    assert added["safe_confirmation"] is confirms
    if confirms:
        assert added["completion_s"] == pytest.approx(8.)
        assert added["conditional_time_s"] == pytest.approx(7.)
        assert added["final_target_pos"] == scene["target_pos"][0]
        assert set(added["release_states"]) == {"0","1","2","3"}
        np.testing.assert_allclose(added["release_states"]["3"], scene["usv_state"][3])
    else:
        assert added["observation"] == "deadline_failure" and not added["censored"]
        assert added["completion_s"] is added["conditional_time_s"] is None
        assert added["release_states"] is added["final_target_pos"] is added["final_target_vel"] is None
