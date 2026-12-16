"""Dynamics-aware early warning and globally screened escape regressions."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest

from env.dynamics import advance_hulls, to_thrust
from env.geometry import swept_distance_sq
from env.scenarios import generate_scene
from env.targets import advance_targets
from env.world import World


def encounter(trapped=False, distance=14.0):
    scene = generate_scene(3, 1, 10020, split='train', difficulty='low')
    scene['target_pos'] = [[0., 0.]]
    scene['target_velocity'] = [[0., 2.0]]
    scene['target_heading'] = [np.pi / 2]
    scene['targets'][0] = {'id': 0, 'difficulty': 'high', 'deadline': 180., 'mode': 'linear',
        'max_speed': 2.1, 'max_turn_rate': .3, 'agility': 1., 'cruise_heading': np.pi / 2,
        'cruise_speed': 2., 'acceleration_max': .6, 'response_time': .8}
    scene['current'] = [0., 0.]
    scene['usv_state'] = [[0., distance, -np.pi / 2, 0., 0., 0.],
        [0. if trapped else 35., distance + 8., -np.pi / 2, 0., 0., 0.],
        [-35., distance + 20., -np.pi / 2, 0., 0., 0.]]
    return World(scene)


def serial_prediction(world, action, horizon):
    ghost = SimpleNamespace(**copy.deepcopy(world.__dict__))
    ii, jj = np.triu_indices(world.n_usv, 1)
    minimum = float('inf')
    for _ in range(round(horizon / .1)):
        old, old_targets = ghost.state[:, :2].copy(), ghost.target_pos.copy()
        advance_targets(ghost, .1)
        advance_hulls(ghost.state, to_thrust(action), world.current, .1)
        minimum = min(minimum,
            float(np.sqrt(swept_distance_sq(old[ii] - old[jj], ghost.state[ii, :2] - ghost.state[jj, :2])).min()),
            float(np.sqrt(swept_distance_sq(old[:, None] - old_targets[None],
                                            ghost.state[:, None, :2] - ghost.target_pos[None])).min()))
        ghost.time += .1
    return minimum


@pytest.mark.parametrize('seed', range(10020, 10025))
def test_batched_prediction_matches_true_integrator_for_each_target_mode(seed):
    world = World(generate_scene(4, 1, seed, split='train', difficulty='high'))
    snapshot = world.save_state()
    rng = np.random.default_rng(17)
    actions = rng.uniform(-1., 1., (5, world.n_usv, 2))
    predicted = world.safety_filter.predict_actions(world, actions, .6)
    measured = np.array([serial_prediction(world, action, .6) for action in actions])
    np.testing.assert_allclose(predicted['clearance'], measured, atol=1e-12, rtol=0.)
    np.testing.assert_array_equal(world.state, snapshot['payload']['state'])
    np.testing.assert_array_equal(world.target_pos, snapshot['payload']['target_pos'])
    assert world.time == snapshot['payload']['time']


def test_fast_moving_target_triggers_warning_before_old_nine_meter_gate():
    world = encounter()
    raw = np.full((3, 2), -1 / 3)
    assert np.linalg.norm(world.state[0, :2] - world.target_pos[0]) > 9.
    filtered = world.safety_filter.apply(world, raw)
    safety = world.safety_filter
    assert safety.risk_activations == 1 and safety.last_prediction_horizon > 3.
    assert safety.last_candidate_count > 3
    assert safety.last_prediction_feasible
    assert safety.last_predicted_clearance >= world.r_safe + .8
    assert np.any(filtered != raw)
    assert np.all(to_thrust(filtered) >= -500.) and np.all(to_thrust(filtered) <= 1000.)


def test_joint_screening_accounts_for_hull_behind_endangered_vessel():
    world = encounter(trapped=True)
    raw = np.full((3, 2), -1 / 3)
    candidate = raw.copy()
    candidate[0] = [-1., -1.]
    unsafe = world.safety_filter.predict_actions(world, candidate, 4.5)['clearance'][0]
    assert unsafe < world.r_safe
    filtered = world.safety_filter.apply(world, raw)
    assert world.safety_filter.last_prediction_feasible
    assert world.safety_filter.last_candidate_count > 3
    verified = world.safety_filter.predict_actions(world, filtered, world.safety_filter.last_prediction_horizon)
    assert verified['clearance'][0] >= world.r_safe + .8
    # The tested response is actually executed through bounded thrust dynamics.
    original = world.state.copy()
    for _ in range(25):
        world.step(raw)
        assert not world.reason.endswith('collision')
    assert not np.array_equal(original, world.state)


def test_no_feasible_candidate_is_reported_without_false_certificate():
    world = encounter(distance=5.1)
    world.safety_filter.apply(world, np.full((3, 2), -1 / 3))
    assert world.safety_filter.last_prediction_feasible is False
    assert world.safety_filter.infeasible_predictions == 1
    assert world.safety_filter.last_predicted_clearance < world.r_safe


def test_distant_stationary_scene_keeps_fast_unmodified_path():
    world = encounter(distance=80.)
    raw = np.full((3, 2), -1 / 3)
    np.testing.assert_array_equal(world.safety_filter.apply(world, raw), raw)
    assert world.safety_filter.prediction_calls == 0
