"""Geometry, isolation and actual bounded commands for the encounter protocol."""
from types import SimpleNamespace

import numpy as np
import pytest

from env.dynamics import TAU_MAX, TAU_MIN, to_thrust
from env.encounter_guard import EncounterGuard, EncounterWorld, VERSION, nearest
from env.safety import SafetyFilter
from env.thesis import generate_batch
from env.world import COURSE_FRAME, World


def test_two_encounters_share_one_pair_of_actuators():
    # Each obstacle allows either side. The nearest valid solution must be
    # in BOTH unions, not an average of two mutually incompatible turns.
    lines = [([1., 0.], .6), ([-1., 0.], .8),
             ([0., 1.], .4), ([0., -1.], .9)]
    result, feasible = nearest(np.zeros(2), lines)
    assert feasible
    np.testing.assert_allclose(result, [.6, .4])
    # Opposing constraints have no common solution in the actuator box.
    # Return the minimum worst slack to bisection tolerance and flag it.
    result, feasible = nearest(np.array([.3, .2]), [([1., 0.], .8)]*2 + [([-1., 0.], .8)]*2)
    assert not feasible and abs(result[0]) < .002
    assert result[1] == pytest.approx(.2)


def test_broadside_requires_differential_thrust_before_last_moment():
    # Only measured state is exposed. No target mode, scene, clock, dispatch
    # plan or target simulator is available to the projection.
    w = SimpleNamespace(n_usv=1, current=np.zeros(2), r_safe=5.,
                        state=np.array([[0., 0., 0., 0., 0., 0.]]),
                        active_target_ids=[0], target_pos=np.array([[0., 6.1]]),
                        target_vel=np.array([[0., -1.5]]))
    raw = np.full((1, 2), -1./3.)
    guard = EncounterGuard({})
    np.testing.assert_array_equal(SafetyFilter({}).apply(w, raw), raw)
    out = guard.apply(w, raw)
    assert out[0, 0] < out[0, 1] and guard.last_mask[0]
    thrust = to_thrust(out)
    assert np.all((thrust >= TAU_MIN) & (thrust <= TAU_MAX))
    assert guard.last_prediction_feasible is False
    w.active_target_ids = []
    np.testing.assert_array_equal(guard.apply(w, raw), raw)
    assert not guard.last_mask.any()


def test_hull_pair_is_guarded_even_after_all_targets_exit():
    state = np.array([[0., 0., 0., 1., 0., 0.], [7., 0., np.pi, 1., 0., 0.]])
    w = SimpleNamespace(n_usv=2, current=np.zeros(2), r_safe=5., state=state,
                        active_target_ids=[], target_pos=np.empty((0, 2)), target_vel=np.empty((0, 2)))
    raw = np.ones((2, 2))
    guarded = EncounterGuard({}).apply(w, raw)
    assert np.all(guarded < 1.) and np.all(guarded >= -1.)
    np.testing.assert_allclose(guarded[0], guarded[1])
    np.testing.assert_array_equal(raw, np.ones_like(raw))


def test_encounter_guard_changes_commands_only_and_replays_exactly():
    scene = generate_batch(6, 3, 2082, split="train", deadline=65.)
    config = dict(role_frame=COURSE_FRAME, integrator="midpoint")
    w = EncounterWorld(scene, config)
    old = World(scene, config)
    assert w.config["safety_projection"] == VERSION and "safety_projection" not in old.config
    assert w.r_safe == old.r_safe and w.dt_sim == old.dt_sim and w.horizon == old.horizon
    np.testing.assert_array_equal(w.state, old.state)
    w.target_pos[0] = w.state[0, :2] + [7., 0.]
    w.target_vel[0] = w.current + [-1.7, 0.]
    initial = w.save_state()
    raw = np.zeros((6, 2))
    actual = w.safety_filter.apply(w, raw)
    np.testing.assert_array_equal(w.state, initial["payload"]["state"])
    np.testing.assert_array_equal(w.target_pos, initial["payload"]["target_pos"])
    assert not w.done and w.time == 0.
    w.restore_state(initial)
    replay = w.safety_filter.apply(w, raw)
    np.testing.assert_array_equal(replay, actual)
    with pytest.raises(ValueError):
        EncounterWorld(scene, dict(config, safety_enabled=False))
    with pytest.raises(ValueError):
        EncounterWorld(scene, dict(config, integrator="legacy"))
    with pytest.raises(ValueError):
        w.safety_filter.apply(w, np.full_like(raw, np.nan))


def test_stationary_pivot_does_not_count_as_translation():
    # At 0.75 rad/s a point 2 m ahead is moving away at 1.5 m/s. The hull
    # centre is stationary and the available common thrust is orthogonal
    # to the required motion. The turn alone cannot certify clearance.
    w = SimpleNamespace(n_usv=1, current=np.zeros(2), r_safe=5.,
                        state=np.array([[0., 0., 0., 0., 0., -.75]]),
                        active_target_ids=[0], target_pos=np.array([[0., 6.1]]),
                        target_vel=np.array([[0., -1.]]))
    guard = EncounterGuard({})
    guard.apply(w, np.full((1, 2), -1./3.))
    assert guard.last_prediction_feasible is False and guard.infeasible_predictions == 1


def test_unavoidable_contact_still_terminates_physical_run():
    scene = generate_batch(6, 3, 2082, split="train", deadline=65.)
    w = EncounterWorld(scene, dict(role_frame=COURSE_FRAME, integrator="midpoint"))
    w.state[0] = [200., 200., 0., 2., 0., 0.]
    w.state[1] = [205.05, 200., np.pi, 2., 0., 0.]
    w.step(np.ones((6, 2)))
    assert w.safety_filter.infeasible_predictions == 1
    assert w.done and w.reason == "inter_collision" and w.time == w.dt_sim
    assert w.minimum_separation < w.r_safe and not w.confirmed.any()
