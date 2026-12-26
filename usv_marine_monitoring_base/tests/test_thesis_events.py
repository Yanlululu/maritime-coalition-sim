"""Short physical fixtures for the event probe. Never used as benchmark cases."""
from copy import deepcopy

import numpy as np
import pytest

from data.records import decode_snapshot, snapshot_hash
from data.thesis_protocol import with_batch_deadline
from env.scenarios import generate_scene
from env.world import World
from scheduling.execution import ensure_fleet_execution_controller
from scripts.collect_thesis_events import candidates, collect_scene, paired_event, summarize


class Coasting:
    def __init__(self):
        self.steps = 0

    def act(self, world):
        self.steps += 1
        return np.full((world.n_usv, 2), -1/3)

    def save_state(self):
        return {"steps": self.steps}

    def restore_state(self, state):
        self.steps = state["steps"]


def fixture():
    source = generate_scene(6, 3, 29_140_000, split="dev")
    source["config"].update(horizon=1.8, scheduling_period=.4, T_hold=.6)
    source["target_pos"] = [[0., 0.], [100., 0.], [200., 0.]]
    source["current"] = [0., 0.]
    source["target_velocity"] = [[0., 0.]]*3
    for i, target in enumerate(source["targets"]):
        target.update(deadline=1.8-.1*i, cruise_speed=0.)
    state = np.zeros((6, 6))
    angles = 2*np.pi*np.arange(3)/3
    for i in range(2):
        state[i*3:i*3+3, :2] = [100*i, 0.] + (15+i*2)*np.column_stack((np.cos(angles), np.sin(angles)))
    state[:, 2] = np.arange(6)*.4
    state[:, 3] = np.arange(6)*.05
    source["usv_state"] = state.tolist()
    return source


def test_physical_wait_and_grouped_trials():
    source = fixture()
    batch = collect_scene(source, Coasting(), split="dev", controller_version="fixture")
    indexed = {event["event"]: event for event in batch["events"]}
    assert batch["initial_plan"]["pending_order"][0] == batch["waiting_target"]
    waiting = indexed["full_crew_ready"]
    snap = decode_snapshot(waiting["snapshot"])
    assert snapshot_hash(snap) == waiting["state_id"]
    state = snap["world"]["payload"]
    full = next(r for r in waiting["rows"] if r["candidate"] == "waited_full_crew")
    assert full["time_s"] == pytest.approx(.6)
    assert full["members"] == batch["promised"] == list(range(6))
    assert full["just_released"] == [0, 1, 2]
    assert state["completion_times"][0] == full["time_s"]
    np.testing.assert_array_equal(full["member_states"], state["state"])
    assert not np.array_equal(source["usv_state"], full["member_states"])
    assert full["safe_confirmation"] is True
    assert full["conditional_time_s"] == pytest.approx(.6)
    report = summarize([batch])
    assert set(report["crew_sizes"]) == {3, 4, 5, 6}
    assert report["actions"]["maintain"] == 2 and report["actions"]["reinforce"] > 0
    assert report["non_nearest"] == 4 and report["waited_full_crew"] == 1
    assert not report["unavailable"]
    with pytest.raises(ValueError):
        summarize([batch, batch])


def test_restore_and_competing_collision():
    source = fixture()
    # Only an unrelated standby boat hits the unassigned third target.
    source["usv_state"][5] = [194.99, 0., 0., 2., 0., 0.]
    world = World(with_batch_deadline(source))
    control = ensure_fleet_execution_controller(Coasting())
    event = paired_event(world, control, "start", 0)
    assert world.time == 0 and control.save_state() == {"steps": 0}
    failures = {r["observation"] for r in event["rows"]}
    assert failures == {"other_collision", "involved_collision"}
    for row in event["rows"]:
        assert row["conditional_time_s"] is None
        if 5 in row["members"]:
            assert row["safe_confirmation"] is False and not row["censored"]
        else:
            assert row["safe_confirmation"] is None and row["censored"]
    batch = collect_scene(source, Coasting(), split="dev", controller_version="fixture")
    assert len(batch["unavailable"]) == 3
    assert summarize([batch])["attempts"] == 4


def test_no_cross_split_no_early_or_partial_dispatch():
    source = fixture()
    for split in ("train", "eval", "final_holdout"):
        with pytest.raises(ValueError):
            collect_scene(source, Coasting(), split=split, controller_version="fixture")
    forged = deepcopy(source)
    forged["seed"] = 30_140_000
    with pytest.raises(ValueError):
        collect_scene(forged, Coasting(), split="dev", controller_version="fixture")
    source["initial_assignments"][:3] = [0, 0, 0]
    world = World(with_batch_deadline(source))
    with pytest.raises(ValueError):
        list(candidates(world, 1, promised=[0, 3, 4, 5]))


def test_timeout_has_no_completion_and_cannot_be_relabelled():
    source = fixture()
    source["config"]["T_hold"] = 3.0
    batch = collect_scene(source, Coasting(), split="dev", controller_version="fixture")
    report = summarize([batch])
    assert report["outcomes"] == {"deadline_failure": report["candidate_rows"]}
    assert report["unavailable"] == {"full_crew_ready": 1}
    row = batch["events"][0]["rows"][0]
    assert row["conditional_time_s"] is None and row["safe_confirmation"] is False
    row["conditional_time_s"] = row["stop_s"]
    with pytest.raises(ValueError, match="conditional time"):
        summarize([batch])
