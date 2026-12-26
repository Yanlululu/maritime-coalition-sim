"""Observable heterogeneous autonomous marine target motion."""
import numpy as np
from .dynamics import wrap

# Provenance fields are explicitly separate from physical/task parameters.
# Mode-specific fields are emitted only for a mode that consumes them.
PARAMETER_CONSUMERS = {
    'id': 'validated target array index (identifier)', 'deadline': 'World terminal deadline',
    'difficulty': 'evaluation/calibration stratum (metadata)',
    'mode': 'advance_targets maneuver branch',
    'agility': 'speed/turn/acceleration/frequency time scale',
    'max_speed': 'speed saturation', 'max_turn_rate': 'turn-rate saturation',
    'cruise_heading': 'nominal heading', 'cruise_speed': 'speed feedback setpoint',
    'acceleration_max': 'acceleration saturation', 'response_time': 'heading response',
    'phase': 'sine maneuver phase', 'sine_frequency': 'sine maneuver frequency',
    'bearing_amplitude': 'sine amplitude or bearing-reactive tangent gain',
    'turn_sign': 'circle direction', 'rho_target': 'APF perception radius',
    'apf_gain': 'reactive repulsion gain',
}


def validate_target_parameters(spec):
    unknown = set(spec) - set(PARAMETER_CONSUMERS)
    if unknown:
        raise ValueError(f'Unconsumed target parameters: {sorted(unknown)}')
    common = {'id', 'deadline', 'mode', 'agility', 'max_speed', 'max_turn_rate',
              'cruise_heading', 'cruise_speed', 'acceleration_max', 'response_time', 'difficulty'}
    mode = spec['mode']
    if mode not in {'linear', 'circle', 'sine', 'apf', 'bearing'}:
        raise ValueError('Unknown autonomous target mode')
    specific = {'linear': set(), 'circle': {'turn_sign'},
                'sine': {'phase', 'sine_frequency', 'bearing_amplitude'},
                'apf': {'rho_target', 'apf_gain'},
                'bearing': {'rho_target', 'apf_gain', 'bearing_amplitude'}}[mode]
    if set(spec) != common | specific:
        raise ValueError('Missing or inactive mode-specific target parameter')
    for name, value in spec.items():
        if name not in {'mode', 'difficulty'} and not np.isfinite(value):
            raise ValueError(f'Nonfinite target field: {name}')
    for name in ('deadline', 'agility', 'acceleration_max',
                 'response_time', 'rho_target', 'sine_frequency'):
        if name in spec and spec[name] <= 0:
            raise ValueError(f'Target parameter must be positive: {name}')
    for name in ('max_speed', 'max_turn_rate', 'cruise_speed', 'apf_gain', 'bearing_amplitude'):
        if name in spec and spec[name] < 0:
            raise ValueError(f'Target parameter must be nonnegative: {name}')
    if spec['cruise_speed'] > spec['max_speed'] or spec.get('turn_sign', 1) not in (-1, 1):
        raise ValueError('Invalid target speed or turn direction')
    return True


def _scalar_norm_compatible(vectors):
    """Batch the scalar two-vector dot norm without changing its rounding.

    The old scalar integrator calls np.linalg.norm(two_vector), which uses a
    dot product. np.linalg.norm(batch, axis=-1) instead reduces squared values
    and differs by up to one ULP on some NumPy/BLAS builds. Batched matmul keeps
    the scalar dot-product path for both shapes, preserving legacy trajectories.
    """
    vectors = np.asarray(vectors)
    return np.sqrt(np.matmul(vectors[..., None, :], vectors[..., :, None])[..., 0, 0])


def _turn_rate(world, j, spec, scale, time, hulls, position, heading):
    """Same instantaneous turn law at the accepted or predicted joint state."""
    turn_max = float(spec['max_turn_rate']) * scale
    mode = spec.get('mode', 'apf')
    cruise = (float(spec['cruise_heading']) if 'cruise_heading' in spec
              else np.asarray(world.initial_target_heading)[..., j])
    phase = float(spec.get('phase', 0.))
    frequency = float(spec.get('sine_frequency', spec.get('frequency', .025)))
    if mode == 'circle':
        desired_heading = cruise + float(spec.get('turn_sign', spec.get('turn_direction', 1.))) * .55 * turn_max * time
    elif mode == 'sine':
        desired_heading = cruise + float(spec.get('bearing_amplitude', .8)) * np.sin(frequency * scale * time + phase)
    else:
        desired_heading = cruise
    desired_direction = np.stack((np.cos(desired_heading), np.sin(desired_heading)), axis=-1)
    if mode in {'apf', 'bearing'}:
        relative = position[..., None, :] - hulls[..., :, :2]
        distance = np.linalg.norm(relative, axis=-1)
        rho = float(spec.get('rho_target', 25.))
        proximity = np.clip(1. - distance / rho, 0., 1.)
        smooth = proximity ** 2 * (3. - 2. * proximity)
        repulsion = (relative / np.maximum(distance[..., None], 1.e-9) * smooth[..., None]).sum(axis=-2)
        if mode == 'bearing':
            # Bearing-reactive tangent plus outward APF, bounded turn.
            repulsion += float(spec.get('bearing_amplitude', .35)) * np.stack((-repulsion[..., 1], repulsion[..., 0]), axis=-1)
        desired_direction = desired_direction + float(spec.get('apf_gain', spec.get('avoidance_gain', 1.25))) * repulsion
        desired_heading = np.where(_scalar_norm_compatible(desired_direction) > 1.e-10,
                                   np.arctan2(desired_direction[..., 1], desired_direction[..., 0]), desired_heading)
    return np.clip(wrap(desired_heading - heading) /
                   (float(spec.get('response_time', 1.8)) / max(scale, 1.e-9)), -turn_max, turn_max)


def advance_targets(world, h, *, midpoint_hulls=None):
    """Advance one world or a leading batch of same-scene counterfactuals.

    Hulls/target states may be (..., n, 6), (..., m, 2), and (..., m).
    Time, target specifications, configuration and confirmation flags are
    shared across the batch. This execution model is never used by the
    reactive safety guard. APF sees the actual current full hull set.
    """
    for j, spec in enumerate(world.target_specs):
        # External takeover removes the object from tasks AND obstacles.
        # Retained arrays are historical records, masked by active_target_ids.
        if world.confirmed[j]:
            world.target_vel[..., j, :] = 0.
            continue
        scale = float(world.config.get('L_agi', 1.)) * float(spec.get('agility', 1.))
        speed_max = float(spec['max_speed']) * scale
        position, heading = world.target_pos[..., j, :], world.target_heading[..., j]
        rate = _turn_rate(world, j, spec, scale, world.time, world.state, position, heading)
        if midpoint_hulls is not None:
            # All first slopes use the accepted joint state. Maneuver response
            # and APF/bearing interactions see the same physical half-time.
            half_heading = wrap(heading + .5*h*rate)
            half_position = position + .5*h*world.target_vel[..., j, :]
            rate = _turn_rate(world, j, spec, scale, world.time + .5*h, midpoint_hulls,
                              half_position, half_heading)
        world.target_heading[..., j] = wrap(world.target_heading[..., j] + h * rate)
        desired_speed = min(speed_max, float(spec.get('cruise_speed', float(spec['max_speed']) * spec.get('cruise_fraction', .85))) * scale)
        old_speed = _scalar_norm_compatible(world.target_vel[..., j, :])
        acceleration = float(spec.get('acceleration_max', .45)) * scale
        speed = np.clip(old_speed + np.clip(desired_speed - old_speed, -acceleration * h, acceleration * h), 0., speed_max)
        world.target_vel[..., j, :] = speed[..., None] * np.stack((np.cos(world.target_heading[..., j]), np.sin(world.target_heading[..., j])), axis=-1)
        if midpoint_hulls is None:
            world.target_pos[..., j, :] += h * world.target_vel[..., j, :]
        else:
            # Speed slews to a constant setpoint. Evaluate this bounded ramp
            # at both half-time (translation) and end-time (reported velocity).
            half_speed = np.clip(old_speed + np.clip(desired_speed - old_speed,
                                 -.5*h*acceleration, .5*h*acceleration), 0., speed_max)
            direction = np.stack((np.cos(half_heading), np.sin(half_heading)), axis=-1)
            world.target_pos[..., j, :] += h * half_speed[..., None] * direction
