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


def advance_targets(world, h):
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
