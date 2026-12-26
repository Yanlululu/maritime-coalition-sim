"""Fossen planar vessel model: M nu_dot + C(nu) nu + D(nu) nu = B thrust.

Constant irrotational earth-frame current affects kinematics. Body velocities
are water-relative. SI units throughout. Identical parameters for all hulls.
Mass/drag/thruster parameters derive from the archived ARBoids WAM-V model;
the skew-symmetric Coriolis form replaces source-order velocity rotation and
random yaw accumulation. This change is explicit, not a bitwise reproduction.
"""
import numpy as np

MASS = np.array([380., 400., 1430.])
LINEAR_DRAG = np.array([100., 100., 980.])
QUADRATIC_DRAG = np.array([150., 150., 950.])
HALF_BEAM = 1.25
TAU_MIN, TAU_MAX = -500., 1000.


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def to_thrust(action):
    return np.clip(750. * np.asarray(action, dtype=np.float64) + 250., TAU_MIN, TAU_MAX)


def to_action(thrust):
    return np.clip((np.asarray(thrust, dtype=np.float64) - 250.) / 750., -1., 1.)


def rotation_vectors(yaw):
    return np.column_stack((np.cos(yaw), np.sin(yaw)))


def earth_velocity(state, current=None):
    c, s = np.cos(state[..., 2]), np.sin(state[..., 2])
    vel = np.stack((c * state[..., 3] - s * state[..., 4],
                    s * state[..., 3] + c * state[..., 4]), axis=-1)
    return vel if current is None else vel + current


def body_velocity(vector, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack((c * vector[..., 0] + s * vector[..., 1],
                    -s * vector[..., 0] + c * vector[..., 1]), axis=-1)


def derivative(state, thrust, current=None):
    thrust = np.clip(np.asarray(thrust), TAU_MIN, TAU_MAX)
    u, v, r = state[..., 3], state[..., 4], state[..., 5]
    forcing = np.stack((thrust[..., 0] + thrust[..., 1], np.zeros_like(u),
                        HALF_BEAM * (thrust[..., 0] - thrust[..., 1])), axis=-1)
    # C = [[0,0,-m22*v],[0,0,m11*u],[m22*v,-m11*u,0]].
    coriolis = np.stack((-MASS[1] * v * r, MASS[0] * u * r,
                         (MASS[1] - MASS[0]) * u * v), axis=-1)
    nu = state[..., 3:6]
    acceleration = (forcing - coriolis - (LINEAR_DRAG + QUADRATIC_DRAG * np.abs(nu)) * nu) / MASS
    return np.concatenate((earth_velocity(state, current), r[..., None], acceleration), axis=-1)


def hull_midpoint(state, thrust, current, h):
    """Predict the joint half-step without changing the accepted hull state."""
    return state + (.5*float(h))*derivative(state, thrust, current)


def advance_hulls(state, thrust, current, h, *, midpoint=None):
    """Euler by default. A supplied stage evaluates the explicit midpoint slope.

    The continuous linear pose segment is also used by swept collision/hold
    monitors. Finer dt_sim is available for integration sensitivity checks.
    """
    state += float(h) * derivative(state if midpoint is None else midpoint, thrust, current)
    state[..., 2] = wrap(state[..., 2])
    if not np.isfinite(state).all():
        raise FloatingPointError("Nonfinite vessel state")
    return state


def velocity_thrust(state, desired_earth_velocity, current=None, speed_gain=1.4, yaw_gain=1.7):
    """Dynamic velocity servo used by rules and emergency safety projection."""
    target = np.asarray(desired_earth_velocity) - (np.zeros(2) if current is None else current)
    speed = np.linalg.norm(target, axis=-1)
    heading = np.arctan2(target[..., 1], target[..., 0])
    error = wrap(heading - state[..., 2])
    desired_u = np.minimum(speed, 2.15) * np.maximum(0., np.cos(error)) ** 2
    desired_r = np.clip(yaw_gain * error, -.65, .65)
    desired_r = np.where(speed < .035, 0., desired_r)
    u, v, r = state[..., 3], state[..., 4], state[..., 5]
    force = MASS[0] * speed_gain * (desired_u - u) - MASS[1] * v * r + (100 + 150 * abs(u)) * u
    moment = MASS[2] * 2.5 * (desired_r - r) + (MASS[1] - MASS[0]) * u * v + (980 + 950 * abs(r)) * r
    return np.clip(np.stack(((force + moment / HALF_BEAM) / 2,
                             (force - moment / HALF_BEAM) / 2), axis=-1), TAU_MIN, TAU_MAX)
