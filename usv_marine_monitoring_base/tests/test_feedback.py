"""Check continuity locally while holding the event state and assigned roles fixed."""
from copy import deepcopy

import numpy as np

from baselines.continuous_feedback import ContinuousFeedback, _avoidance, _servo
from env.world import World
from scheduling import Fixed3Parallel, ensure_fleet_execution_controller
from scripts.check_feedback import scenes, totals
from scripts.validate_relay import relay


def assigned(n=3):
    w = World(relay(n, .7))
    w.apply_decision(Fixed3Parallel().schedule(w.global_state()))
    return w


def test_no_angle_jump_at_opposite_slot_or_reverse_bearing():
    w = assigned()
    policy = ContinuousFeedback()
    ref = (w.references(0)[0] - w.target_pos[0])/w.radius
    commands, thrust = [], []
    for side in (-1., 1.):
        offset = side*1e-8
        w.state[0, :2] = w.target_pos[0] - w.radius*ref + offset*np.array([-ref[1], ref[0]])
        commands.append(policy.act(w)[0])
        w.state[0, 2] = np.pi
        thrust.append(_servo(w, np.tile([1., offset], (w.n_usv, 1)))[0])
    np.testing.assert_allclose(*commands, atol=1e-6)
    np.testing.assert_allclose(*thrust, atol=1e-6)
    assert abs(thrust[0][0] - thrust[0][1]) > .01


def test_all_obstacles_contribute_across_equal_distances_and_confirmed_targets_leave():
    w = assigned()
    w.state[:, :2] = [[30., 0.], [30., 8.], [30., -8.]]
    before = _avoidance(w)[0]
    np.testing.assert_allclose(before, [0., 0.], atol=1e-12)
    for delta in (-1e-8, 1e-8):
        w.state[2, 1] = -8. + delta
        np.testing.assert_allclose(_avoidance(w)[0], before, atol=1e-7)
    w.target_pos[1] = [38., 0.]
    assert _avoidance(w)[0, 0] < 0.
    w.confirmed[1] = True
    np.testing.assert_allclose(_avoidance(w)[0], before, atol=1e-7)


def test_stateless_active_feedback_and_unchanged_common_standby():
    w = assigned(5)
    state, roles = w.state.copy(), deepcopy(w.coalition_configs)
    policy = ContinuousFeedback()
    command = policy.act(w)
    assert np.isfinite(command).all() and np.max(np.abs(command)) <= 1.
    w.target_specs = None
    np.testing.assert_array_equal(policy.act(w), command)
    details = ensure_fleet_execution_controller(policy).action_details(w)
    np.testing.assert_array_equal(details["idle_override"], w.assignments == -1)
    active = w.assignments >= 0
    np.testing.assert_array_equal(details["action"][active], command[active])
    assert w.time == 0. and w.coalition_configs == roles and np.array_equal(w.state, state)


def test_fixed_dev_cases_and_censored_completion_accounting():
    cases = list(scenes())
    assert [g for g, _ in cases] == ["dev"]*8 + ["relay"]*6
    assert len({s["id"] for _, s in cases if s["split"] == "dev"}) == 14
    end = dict(dt_s=.05, terminal="target_collision", context="own_target",
               confirmed_s=[30., None], resets=[2, 1])
    fine = dict(end, dt_s=.025, terminal="timeout", context=None)
    records = totals([dict(coarse=end, fine=fine, review_required=True)])
    assert records["coarse"]["confirmations"] == 1 and records["fine"]["targets"] == 2
    assert records["coarse"]["collisions"] == {"own_target": 1}
    assert records["fine"]["hold_resets"] == 3 and records["review_required"] == 1
