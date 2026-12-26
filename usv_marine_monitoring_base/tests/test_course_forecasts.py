"""Small release-alignment fixtures. No controller or trajectory replay."""
from math import pi

import numpy as np
import pytest

from env.thesis import generate_batch
from env.world import COURSE_FRAME, World
from scheduling.dispatch_baseline import DispatchBaseline
from scripts.audit_course_forecasts import audit_case, member_error, summarize


def test_wrap_yaw_convert_body_to_ground_and_distinguish_speed_from_velocity():
    pred = dict(position=[3., 4.], heading=pi-.1, velocity=[1., 0.])
    # Yaw -pi, forward 2, eastward current 1 -> ground velocity (-1,0).
    errors = member_error(pred, np.array([0., 0., -pi, 2., 0., 0.]), [1., 0.])
    assert errors == pytest.approx(dict(position_m=5., heading_deg=np.degrees(.1),
                                       velocity_mps=2., speed_mps=0.))


def _fixture():
    scene = generate_batch(6, 3, 0, split="dev", deadline=210.)
    world = World(scene, config=dict(integrator="midpoint", role_frame=COURSE_FRAME))
    policy = DispatchBaseline()
    decision = policy.schedule(world.global_state())
    a, b = decision.new_coalitions
    j, ids = a["target_id"], a["members"]
    future = decision.pending_order[0]
    world.apply_decision(decision)
    release = dict(time=20., members=ids, state=world.state[ids].tolist())
    # At t=20 the released crew immediately starts a different assignment.
    after = world.assignments.copy()
    after[ids] = future
    trace = dict(time=np.array([0., 20.]), state=np.stack([world.state, world.state]),
                 assignments=np.stack([world.assignments, after]),
                 confirmed=np.zeros((2, 3), bool), release_time=np.full((2, 6), -1.))
    trace["confirmed"][1, j] = True
    trace["release_time"][1, ids] = 20.
    record = dict(scene=scene, config=world.config, dispatches=world.dispatch_log,
                  decisions=[dict(t=0., fallback=False, selected=list(decision.metadata["selected"]))],
                  releases={str(j): release})
    return record, trace, b, policy.last_decode.timings[j].release_time


def test_release_precedes_same_time_reassignment_and_clock_is_counted_once(monkeypatch):
    record, trace, other, predicted = _fixture()
    monkeypatch.setattr(World, "step", lambda *_: pytest.fail("Audit advanced physical time"))
    record["dispatches"].append(dict(kind="reinforcement", time=28., target_id=other["target_id"], members=[1]))
    case = audit_case(record, trace, "test")
    report = summarize([case])
    assert report["status"] == {"scored": 1, "future": 1, "reinforced": 1}
    assert report["release_time_abs_s"]["n"] == 1
    assert report["release_time_bias_s"] == pytest.approx(predicted-20.)
    assert report["member_errors"]["position_m"]["n"] == 3


def test_inconsistent_recorded_time_and_selected_objective_are_rejected():
    record, trace, _, _ = _fixture()
    trace["time"][1] += .05
    with pytest.raises(ValueError, match="confirmation frame"):
        audit_case(record, trace, "test")
    record["decisions"][0]["selected"][1] += .1
    with pytest.raises(ValueError, match="objective"):
        audit_case(record, trace, "test")
