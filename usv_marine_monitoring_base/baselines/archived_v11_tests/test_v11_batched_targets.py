"""Bitwise comparison against the archived pre-batch target implementation.

The scalar reference below is intentionally frozen test evidence, never an
alternate production motion model. It captures the exact pre-batch operation
order, including scalar dot norms, to detect silent floating-point changes.
"""
import copy
from types import SimpleNamespace
import numpy as np
import pytest
from env.dynamics import advance_hulls, to_thrust, wrap
from env.targets import advance_targets
from scripts.audit_scenario_parameters import diagnostic_spec

PRE_BATCH_SOURCE_SHA256 = '96ab229a24ffca8785a5fc29dbdfa6d353b17a4412577074cf7196c8c9bb4566'

def scalar_reference(world, h):
    for j, spec in enumerate(world.target_specs):
        # External takeover removes a confirmed object from the moving task
        # process, but its last position stays a global static obstacle.
        if world.confirmed[j]:
            world.target_vel[j] = 0.
            continue
        scale = float(world.config.get('L_agi', 1.)) * float(spec.get('agility', 1.))
        speed_max = float(spec['max_speed']) * scale
        turn_max = float(spec['max_turn_rate']) * scale
        mode = spec.get('mode', 'apf')
        cruise = float(spec.get('cruise_heading', world.initial_target_heading[j]))
        phase = float(spec.get('phase', 0.))
        frequency = float(spec.get('sine_frequency', spec.get('frequency', .025)))
        if mode == 'circle':
            desired_heading = cruise + float(spec.get('turn_sign', spec.get('turn_direction', 1.))) * .55 * turn_max * world.time
        elif mode == 'sine':
            desired_heading = cruise + float(spec.get('bearing_amplitude', .8)) * np.sin(frequency * scale * world.time + phase)
        else:
            desired_heading = cruise
        desired_direction = np.array([np.cos(desired_heading), np.sin(desired_heading)])
        if mode in {'apf', 'bearing'}:
            relative = world.target_pos[j] - world.state[:, :2]
            distance = np.linalg.norm(relative, axis=1)
            rho = float(spec.get('rho_target', 25.))
            proximity = np.clip(1. - distance / rho, 0., 1.)
            smooth = proximity ** 2 * (3. - 2. * proximity)
            repulsion = (relative / np.maximum(distance[:, None], 1.e-9) * smooth[:, None]).sum(axis=0)
            if mode == 'bearing':
                # Bearing-reactive tangent plus outward APF, bounded turn.
                repulsion += float(spec.get('bearing_amplitude', .35)) * np.array([-repulsion[1], repulsion[0]])
            desired_direction += float(spec.get('apf_gain', spec.get('avoidance_gain', 1.25))) * repulsion
            if np.linalg.norm(desired_direction) > 1.e-10:
                desired_heading = np.arctan2(desired_direction[1], desired_direction[0])
        rate = np.clip(wrap(desired_heading - world.target_heading[j]) /
                       (float(spec.get('response_time', 1.8)) / max(scale, 1.e-9)), -turn_max, turn_max)
        world.target_heading[j] = wrap(world.target_heading[j] + h * rate)
        desired_speed = min(speed_max, float(spec.get('cruise_speed', float(spec['max_speed']) * spec.get('cruise_fraction', .85))) * scale)
        old_speed = float(np.linalg.norm(world.target_vel[j]))
        acceleration = float(spec.get('acceleration_max', .45)) * scale
        speed = np.clip(old_speed + np.clip(desired_speed - old_speed, -acceleration * h, acceleration * h), 0., speed_max)
        world.target_vel[j] = speed * np.array([np.cos(world.target_heading[j]), np.sin(world.target_heading[j])])
        world.target_pos[j] += h * world.target_vel[j]


def worlds(n, m, mode, override=None, count=7):
    rng = np.random.default_rng(917 + n + m)
    specifications = []
    for j in range(m):
        spec = diagnostic_spec(mode if j == 0 else ('linear','circle','sine','apf','bearing')[j % 5])
        spec['id'] = j
        if j == 0 and override:
            spec.update(override)
        specifications.append(spec)
    hulls = rng.normal(size=(count, n, 6))
    hulls[..., :2] *= 13.
    hulls[..., 2] *= 2.
    hulls[..., 3:] *= .4
    target_pos = rng.normal(size=(count, m, 2)) * 4.
    target_vel = rng.normal(size=(count, m, 2)) * .8
    headings = rng.uniform(-np.pi, np.pi, size=(count, m))
    initial = headings.copy()
    confirmed = np.zeros(m, bool)
    if m > 2:
        confirmed[-1] = True
    batch = SimpleNamespace(state=hulls.copy(), target_pos=target_pos.copy(),
        target_vel=target_vel.copy(), target_heading=headings.copy(),
        initial_target_heading=initial.copy(), confirmed=confirmed,
        target_specs=specifications, config={'L_agi': .93}, time=1.27)
    scalar = [SimpleNamespace(state=hulls[k].copy(), target_pos=target_pos[k].copy(),
        target_vel=target_vel[k].copy(), target_heading=headings[k].copy(),
        initial_target_heading=initial[k].copy(), confirmed=confirmed.copy(),
        target_specs=copy.deepcopy(specifications), config={'L_agi': .93}, time=1.27)
        for k in range(count)]
    return batch, scalar


MODE_PARAMETERS = [
    ('agility', .61), ('max_speed', 1.9), ('max_turn_rate', .11),
    ('cruise_heading', -1.4), ('cruise_speed', .9),
    ('acceleration_max', .17), ('response_time', 2.3),
    ('rho_target', 20.), ('apf_gain', 3.7),
]
SIZES = [(3, 1), (4, 1), (5, 1), (6, 1), (6, 3), (9, 4), (12, 5)]


def compare_steps(batch, scalars, steps=20):
    rng = np.random.default_rng(571)
    currents = np.array([.03, -.02])
    for _ in range(steps):
        h = .05
        # A different candidate command changes that candidate's entire hull
        # field and therefore its own APF feedback, without cross-candidate mix.
        thrust = to_thrust(rng.uniform(-1., 1., (len(scalars), len(scalars[0].state), 2)))
        advance_targets(batch, h)
        for k, scalar in enumerate(scalars):
            scalar_reference(scalar, h)
            for field in ('target_pos', 'target_vel', 'target_heading'):
                np.testing.assert_array_equal(getattr(batch, field)[k], getattr(scalar, field))
            advance_hulls(scalar.state, thrust[k], currents, h)
            scalar.time += h
        advance_hulls(batch.state, thrust, currents, h)
        batch.time += h
        np.testing.assert_array_equal(batch.state, np.stack([scalar.state for scalar in scalars]))


@pytest.mark.parametrize('n,m', SIZES)
@pytest.mark.parametrize('mode', ['linear','circle','sine','apf','bearing'])
def test_single_and_multi_target_batches_are_stepwise_bitwise_equal(n, m, mode):
    compare_steps(*worlds(n, m, mode))


@pytest.mark.parametrize('n,m', [(3,1), (6,1), (9,4), (12,5)])
@pytest.mark.parametrize('mode', ['apf','bearing'])
@pytest.mark.parametrize('parameter,value', MODE_PARAMETERS)
def test_all_reactive_parameters_preserve_stepwise_bitwise_equivalence(n, m, mode, parameter, value):
    compare_steps(*worlds(n, m, mode, {parameter:value}), steps=12)


@pytest.mark.parametrize('n,m', [(3,1), (6,3), (12,5)])
def test_bearing_tangent_amplitude_batch_is_stepwise_bitwise_equal(n, m):
    compare_steps(*worlds(n, m, 'bearing', {'bearing_amplitude':1.35}), steps=25)


@pytest.mark.parametrize('mode', ['linear','circle','sine','apf','bearing'])
def test_original_single_world_interface_is_unchanged_bitwise(mode):
    _, scalar = worlds(6, 1, mode, count=1)
    actual = copy.deepcopy(scalar[0]); reference = copy.deepcopy(scalar[0])
    for _ in range(80):
        advance_targets(actual, .05)
        scalar_reference(reference, .05)
        for field in ('target_pos', 'target_vel', 'target_heading'):
            np.testing.assert_array_equal(getattr(actual, field), getattr(reference, field))
        actual.time += .05; reference.time += .05


def test_missing_cruise_heading_uses_each_candidate_initial_heading():
    batch, scalar = worlds(4, 1, 'linear')
    batch.target_specs[0].pop('cruise_heading')
    for item in scalar:
        item.target_specs[0].pop('cruise_heading')
    compare_steps(batch, scalar)
