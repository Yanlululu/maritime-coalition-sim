"""Shared 69-value observation contract for active and idle USVs."""

import numpy as np

from .constants import BOIDS_FEATURES, EGO_DIM, MAX_NEIGHBORS, NEIGHBOR_DIM, TWO_PI, body_components
from .guidance import fields


def observe(world):
    values = fields(world)
    n = world.n_usv
    pos, yaw = world.state[:, :2], world.state[:, 2]
    velocities = world.boat_velocities()
    neighbors = np.zeros((n, MAX_NEIGHBORS, NEIGHBOR_DIM), dtype=np.float32)
    mask = np.zeros((n, MAX_NEIGHBORS), dtype=bool)
    for ids in world._crews:
        ids = np.asarray(ids, dtype=int)
        count = len(ids)
        if not count:
            continue
        if not 3 <= count <= 6:
            raise ValueError("Only complete 3..6-member coalitions may enter the controller")
        others = np.broadcast_to(ids, (count, count))[~np.eye(count, dtype=bool)].reshape(count, count - 1)
        relative = pos[others] - pos[ids, None, :]
        relative_velocity = velocities[others] - velocities[ids, None, :]
        heading = yaw[others] - yaw[ids, None]
        neighbors[ids, :count - 1, :2] = body_components(relative, yaw[ids, None]) / world.radius
        neighbors[ids, :count - 1, 2:4] = body_components(relative_velocity, yaw[ids, None]) / 3.0
        neighbors[ids, :count - 1, 4] = np.sin(heading)
        neighbors[ids, :count - 1, 5] = np.cos(heading)
        neighbors[ids, :count - 1, 6] = np.linalg.norm(relative, axis=2) / world.radius
        mask[ids, :count - 1] = True

    active = values["active"]
    tid = np.maximum(world.assignments, 0)
    ego = np.zeros((n, EGO_DIM), dtype=np.float32)
    ego[:, 0] = (values["target_distance"] - world.radius) / world.radius
    ego[:, 1:3] = body_components(-values["target_normal"], yaw)
    ego[:, 3:5] = body_components(values["target_velocity"], yaw) / 3.0
    ego[:, 5:8] = world.state[:, 3:] / (3.0, 3.0, 1.0)
    ego[:, 8] = np.abs(values["phase_error"]) / np.pi
    ego[:, 9:11] = body_components(values["reference_error"], yaw) / world.radius
    ego[:, 11] = world.gaps[tid] / TWO_PI
    ego[:, 12] = world.valid_counts[tid] / 6.0
    ego[:, 13] = world.hold[tid] / world.T_hold
    ego[:, 14] = active
    ego[:, 15] = values["boat_distances"].min(axis=1) / world.radius
    ego[:, 16] = values["target_distances"].min(axis=1) / world.radius
    ego[:, 17] = values["crew_sizes"] / 6.0
    ego[:, 18] = max(0.0, 1.0 - world.time / world.horizon)
    ego[:, 19:21] = body_components(values["separation"], yaw)
    ego[:, 21:23] = body_components(values["alignment"], yaw) / 3.0
    ego[:, 23:25] = body_components(values["cohesion"], yaw) / world.radius
    ego[:, 25:27] = body_components(values["guide"], yaw) / 3.0
    ego[~active, :5] = 0.0
    ego[~active, 8:15] = 0.0
    ego[~active, 21:27] = 0.0
    return {"ego": np.clip(ego, -8.0, 8.0), "neighbors": neighbors,
            "mask": mask, "boids": values["boids"]}
