"""Stable observation and actuator contracts, independent of the old marine package."""

import numpy as np

EGO_DIM = 27
NEIGHBOR_DIM = 7
BOIDS_FEATURES = 8
MAX_NEIGHBORS = 5
WIDTH = 512
TAU_MIN = -500.0
TAU_MAX = 1000.0
HALF_BEAM = 1.25
TWO_PI = 2.0 * np.pi


def thrust_to_action(thrust):
    return (np.clip(np.asarray(thrust), TAU_MIN, TAU_MAX) - 250.0) / 750.0


def action_to_thrust(action):
    return np.clip(750.0 * np.asarray(action) + 250.0, TAU_MIN, TAU_MAX)


def body_components(vectors, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack((c * vectors[..., 0] + s * vectors[..., 1],
                     -s * vectors[..., 0] + c * vectors[..., 1]), axis=-1)


def wrap_angle(angle):
    return (np.asarray(angle) + np.pi) % TWO_PI - np.pi
