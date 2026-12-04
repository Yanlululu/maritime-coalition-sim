"""Physical-only SAC and rule-guided fusion observations, with exited targets omitted."""
import numpy as np

from .constants import EGO_DIM, MAX_NEIGHBORS, NEIGHBOR_DIM, TWO_PI, body_components
from .observations import FUSION_SCHEMA, NEAREST_FUSION_SCHEMA, observation_spec


def _physical_neighbors(world):
    pos, yaw = world.state[:, :2], world.state[:, 2]
    velocity = world.boat_velocities()
    neighbors = np.zeros((world.n_usv, MAX_NEIGHBORS, NEIGHBOR_DIM), dtype=np.float32)
    mask = np.zeros((world.n_usv, MAX_NEIGHBORS), dtype=bool)
    for j, members in enumerate(world._crews):
        ids = np.asarray(members, dtype=int)
        count = len(ids)
        if not count or world.confirmed[j]:
            continue
        if not 3 <= count <= 6:
            raise ValueError("Only complete 3..6-member coalitions may enter the controller")
        others = np.broadcast_to(ids, (count, count))[~np.eye(count, dtype=bool)].reshape(count, count - 1)
        relative = pos[others] - pos[ids, None, :]
        relative_velocity = velocity[others] - velocity[ids, None, :]
        heading = yaw[others] - yaw[ids, None]
        neighbors[ids, :count - 1, :2] = body_components(relative, yaw[ids, None]) / world.radius
        neighbors[ids, :count - 1, 2:4] = body_components(relative_velocity, yaw[ids, None]) / 3.0
        neighbors[ids, :count - 1, 4] = np.sin(heading)
        neighbors[ids, :count - 1, 5] = np.cos(heading)
        neighbors[ids, :count - 1, 6] = np.linalg.norm(relative, axis=2) / world.radius
        mask[ids, :count - 1] = True
    return np.clip(neighbors, -8.0, 8.0), mask


def observable_obstacle_kinematics(world):
    """Shared nearest-hull/unfinished-target physics; no rule or policy call.

    The nearest hull may be a teammate and the nearest target may be the
    assigned target. This preserves the original pure-SAC selection exactly;
    it does not provide every external obstacle or a future motion forecast.
    Returns the eight context values and the two normalized nearest ranges.
    """
    pos, yaw = world.state[:, :2], world.state[:, 2]
    velocity = world.boat_velocities()
    n = world.n_usv
    active_targets = np.flatnonzero(~np.asarray(world.confirmed, dtype=bool))
    context = np.zeros((n, 8), dtype=np.float32)
    nearest_ranges = np.full((n, 2), 8.0, dtype=np.float32)
    delta = pos[None, :, :] - pos[:, None, :]
    distance = np.linalg.norm(delta, axis=-1)
    np.fill_diagonal(distance, np.inf)
    if n > 1:
        nearest = np.argmin(distance, axis=1)
        nearest_ranges[:, 0] = distance[np.arange(n), nearest] / world.radius
        context[:, :2] = body_components(delta[np.arange(n), nearest], yaw) / world.radius
        context[:, 2:4] = body_components(velocity[nearest] - velocity, yaw) / 3.0
    if len(active_targets):
        target_delta = world.target_pos[active_targets][None, :, :] - pos[:, None, :]
        target_distance = np.linalg.norm(target_delta, axis=-1)
        nearest_local = np.argmin(target_distance, axis=1)
        nearest_target = active_targets[nearest_local]
        nearest_ranges[:, 1] = target_distance[np.arange(n), nearest_local] / world.radius
        context[:, 4:6] = body_components(target_delta[np.arange(n), nearest_local], yaw) / world.radius
        context[:, 6:8] = body_components(world.target_vel[nearest_target] - velocity, yaw) / 3.0
    return np.clip(context, -8.0, 8.0), nearest_ranges


def observable_external_kinematics(world):
    """Current nearest external hull and unassigned unfinished target only.

    Teammates are already represented by the complete masked coalition MOE,
    and the assigned target by ego geometry/velocity. An idle vessel regards
    every other hull and unfinished target as external. Zero context denotes
    absence; IDs are diagnostic metadata and do not enter the neural vector.
    No motion forecast or target-internal dynamics are used.
    """
    pos, yaw = world.state[:, :2], world.state[:, 2]
    velocity = world.boat_velocities()
    assigned = np.asarray(world.assignments, dtype=int)
    active_targets = np.flatnonzero(~np.asarray(world.confirmed, dtype=bool))
    context = np.zeros((world.n_usv, 8), dtype=np.float32)
    boat_ids = np.full(world.n_usv, -1, dtype=int)
    target_ids = np.full(world.n_usv, -1, dtype=int)
    for i in range(world.n_usv):
        others = np.flatnonzero((np.arange(world.n_usv) != i) &
            ((assigned != assigned[i]) if assigned[i] >= 0 else np.ones(world.n_usv, dtype=bool)))
        if len(others):
            k = int(others[np.argmin(np.linalg.norm(pos[others] - pos[i], axis=1))])
            boat_ids[i] = k
            context[i, :2] = body_components(pos[k] - pos[i], yaw[i]) / world.radius
            context[i, 2:4] = body_components(velocity[k] - velocity[i], yaw[i]) / 3.0
        targets = active_targets[active_targets != assigned[i]]
        if len(targets):
            j = int(targets[np.argmin(np.linalg.norm(world.target_pos[targets] - pos[i], axis=1))])
            target_ids[i] = j
            context[i, 4:6] = body_components(world.target_pos[j] - pos[i], yaw[i]) / world.radius
            context[i, 6:8] = body_components(world.target_vel[j] - velocity[i], yaw[i]) / 3.0
    return np.clip(context, -8.0, 8.0), {'boat_ids': boat_ids, 'target_ids': target_ids}


LOCAL_ANGULAR_FEATURES_ENABLED = False

def observe_pure(world, schema=None):
    """67 physical values; no rule routine, role slot, desired force or action.

    Ego contains observed target relative position/velocity, body u/v/r,
    target velocity, range, coverage/hold, participation, nearest ranges,
    team size, time remaining and actual target bearing. Context contains
    the nearest other hull and nearest active target position/velocity.
    """
    spec = observation_spec("sac", schema)
    pos, yaw = world.state[:, :2], world.state[:, 2]
    velocity = world.boat_velocities()
    n = world.n_usv
    active_targets = np.flatnonzero(~np.asarray(world.confirmed, dtype=bool))
    assigned = np.asarray(world.assignments, dtype=int)
    active = (assigned >= 0) & np.isin(assigned, active_targets)
    ego = np.zeros((n, spec.ego_dim), dtype=np.float32)
    context, nearest_ranges = observable_obstacle_kinematics(world)
    ego[:, 4:7] = world.state[:, 3:] / (3.0, 3.0, 1.0)
    ego[:, 13] = active
    ego[:, 17] = max(0.0, 1.0 - world.time / world.horizon)
    ego[:, 14:16] = nearest_ranges
    for j, members in enumerate(world._crews):
        ids = np.asarray(members, dtype=int)
        if not len(ids) or world.confirmed[j]:
            continue
        relative = world.target_pos[j] - pos[ids]
        local = body_components(relative, yaw[ids])
        ego[ids, :2] = local / world.radius
        ego[ids, 2:4] = body_components(world.target_vel[j] - velocity[ids], yaw[ids]) / 3.0
        ego[ids, 7:9] = body_components(np.broadcast_to(world.target_vel[j], (len(ids), 2)), yaw[ids]) / 3.0
        ego[ids, 9] = np.linalg.norm(relative, axis=1) / world.radius
        ego[ids, 10] = world.gaps[j] / TWO_PI
        ego[ids, 11] = world.valid_counts[j] / 6.0
        ego[ids, 12] = world.hold[j] / world.T_hold
        ego[ids, 16] = len(ids) / 6.0
        ego[ids, 18] = np.arctan2(local[:, 1], local[:, 0]) / np.pi
        if spec.ego_dim == 21 and LOCAL_ANGULAR_FEATURES_ENABLED:
            # Current coalition geometry only: no reference role, force,
            # rule action, velocity forecast, or target-internal parameter.
            angle = np.arctan2(-relative[:, 1], -relative[:, 0])
            offsets = (angle[None, :] - angle[:, None]) % TWO_PI
            diagonal = np.eye(len(ids), dtype=bool)
            ego[ids, 19] = np.where(diagonal, np.inf, (-offsets) % TWO_PI).min(axis=1) / TWO_PI
            ego[ids, 20] = np.where(diagonal, np.inf, offsets).min(axis=1) / TWO_PI
    neighbors, mask = _physical_neighbors(world)
    return {"ego": np.clip(ego, -8.0, 8.0), "context": np.clip(context, -8.0, 8.0),
            "neighbors": neighbors, "mask": mask, "policy_mode": "sac", "schema": spec.schema}


def observe(world, mode="fusion", schema=None):
    spec = observation_spec(mode, schema)
    if spec.policy_mode == "sac":
        return observe_pure(world, schema)
    from .guidance import fields  # not imported or called by the pure path
    values = fields(world)
    n, yaw = world.n_usv, world.state[:, 2]
    neighbors, mask = _physical_neighbors(world)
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
    observation = {"ego": np.clip(ego, -8.0, 8.0), "neighbors": neighbors,
                   "mask": mask, "boids": values["boids"],
                   "policy_mode": "fusion", "schema": spec.schema}
    if spec.schema == NEAREST_FUSION_SCHEMA:
        observation["physical_context"] = observable_obstacle_kinematics(world)[0]
    elif spec.schema == FUSION_SCHEMA:
        observation["physical_context"] = observable_external_kinematics(world)[0]
    return observation
