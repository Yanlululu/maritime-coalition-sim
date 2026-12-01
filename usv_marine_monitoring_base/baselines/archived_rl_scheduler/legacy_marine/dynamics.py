"""Vectorized WAM-V 16 hull from ARBoids train/envs/modules.py (Apache-2.0).

States are (north, east, yaw, u_relative, v_relative, r_relative), with
meters, radians and seconds. A positive yaw turns starboard in these axes.
The source holds each action/current sample for four 0.05 s Euler steps and
advances pose before recomputing body-frame velocity and acceleration.
"""
import numpy as np


SUBSTEP = 0.05
SUBSTEPS = 4
TAU_MIN = -500.0
TAU_MAX = 1000.0
HALF_BEAM = 1.25


def to_thrust(action):
    return np.clip(750.0 * np.asarray(action) + 250.0, TAU_MIN, TAU_MAX)


def to_action(thrust):
    return (np.clip(thrust, TAU_MIN, TAU_MAX) - 250.0) / 750.0


def body_components(vectors, heading):
    c, s = np.cos(heading), np.sin(heading)
    return np.stack((c * vectors[..., 0] + s * vectors[..., 1],
                     -s * vectors[..., 0] + c * vectors[..., 1]), axis=-1)


def over_ground(state, current):
    yaw, u, v = state[:, 2], state[:, 3], state[:, 4]
    c, s = np.cos(yaw), np.sin(yaw)
    return np.column_stack((c * u - s * v, s * u + c * v)) + current[:, :2]


def advance_hulls(state, thrust, current, h=SUBSTEP):
    """One source-order integration step in place, for all boats in a batch.

    ``current`` is N x 3 in earth coordinates, including the source's yaw
    disturbance. ``thrust`` is N x 2 in N. Left/right thruster angles are 0
    throughout the original planar maneuvering model. A diagonal mass solve
    is exactly equivalent to the upstream normal-equations solve.
    """
    left, right = np.clip(thrust, TAU_MIN, TAU_MAX).T
    yaw = state[:, 2]
    u0, v0 = state[:, 3], state[:, 4]
    r = state[:, 5] + current[:, 2]
    c, s = np.cos(yaw), np.sin(yaw)
    state[:, 0] += h * (c * u0 - s * v0 + current[:, 0])
    state[:, 1] += h * (s * u0 + c * v0 + current[:, 1])
    angle = r * h
    yaw[:] = (yaw + angle) % (2.0 * np.pi)

    # Upstream projects the *old* earth-frame velocity at the new heading.
    c, s = np.cos(angle), np.sin(angle)
    u, v = c * u0 + s * v0, -s * u0 + c * v0
    water = body_components(current[:, :2], yaw)
    ug, vg = u + water[:, 0], v + water[:, 1]
    surge = 400.0 * r * vg - (100.0 + 150.0 * np.abs(u)) * u + left + right
    sway = -400.0 * r * ug + 20.0 * u * r - (100.0 + 150.0 * np.abs(v)) * v
    yaw_moment = HALF_BEAM * (left - right) - 20.0 * u * v - (980.0 + 950.0 * np.abs(r)) * r
    state[:, 3] = u + h * surge / 380.0
    state[:, 4] = v + h * sway / 400.0
    state[:, 5] = r + h * yaw_moment / 1430.0


def braking_thrust(state):
    """Damp surge and yaw using the same two saturated thrusters as sampling."""
    total = -430.0 * state[:, 3]
    differential = -850.0 * state[:, 5] / HALF_BEAM
    return np.clip(0.5 * np.column_stack((total + differential, total - differential)),
                   TAU_MIN, TAU_MAX)
