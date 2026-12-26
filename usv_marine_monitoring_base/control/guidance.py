"""Boids fields and underactuated twin-thruster tracking for moving rings.

The fields are recomputed from current state. Slots are target-relative
references; this module never sets vessel positions, headings, or velocities.
All thrusts subsequently pass through World.step's common safety filter.
"""

from __future__ import annotations

import numpy as np

from .constants import HALF_BEAM, body_components, thrust_to_action, wrap_angle


def _limit_vectors(value, limit):
    return value * np.minimum(1.0, limit / np.maximum(np.linalg.norm(value, axis=-1), 1e-12))[..., None]


def _reference_positions(world, target_id, members):
    references = np.asarray(world.references(target_id), dtype=np.float64)
    if references.shape != (len(members), 2):
        raise ValueError("World.references must return positions in sorted coalition-member order")
    return references


def fields(world):
    """Return physical state feedback and a Boids action for every vessel.

    Separation retains the inverse-square-clearance field. Alignment and
    cohesion remain distinct coalition terms. Ring guidance uses radial and
    tangential corrections, so an opposite-side slot does not request a chord
    through the target. Idle vessels use the same thrust servo with zero
    desired ground velocity and global repulsion.
    """
    pos = np.asarray(world.state[:, :2], dtype=np.float64)
    yaw = np.asarray(world.state[:, 2], dtype=np.float64)
    velocity = np.asarray(world.boat_velocities(), dtype=np.float64)
    n = len(pos)
    assigned = np.asarray(world.assignments)
    active = (assigned >= 0) & ~np.asarray(world.confirmed)[np.maximum(assigned, 0)]
    config = world.config
    radius = float(world.radius)
    r_safe = float(getattr(world, "r_safe", config.get("r_safe", 5.0)))

    delta = pos[:, None, :] - pos[None, :, :]
    distances = np.linalg.norm(delta, axis=2)
    np.fill_diagonal(distances, np.inf)
    separation_range = float(config.get("boids_separation_range", max(15.0, r_safe + 8.0)))
    clearance = r_safe + float(config.get("boids_clearance_margin", 0.75))
    coefficient = (distances < separation_range) / np.maximum(distances - clearance, 0.1)**2
    separation = np.einsum("ij,ijd->id", coefficient, delta)

    relative = pos[:, None, :] - np.asarray(world.target_pos)[None, :, :]
    target_distances = np.linalg.norm(relative, axis=2)
    target_distances[:, np.asarray(world.confirmed, dtype=bool)] = np.inf
    outward = relative / np.maximum(target_distances[..., None], 1e-9)
    target_margin = r_safe + float(config.get("boids_target_margin", 3.0))
    target_strength = np.maximum(target_margin - target_distances, 0.0)**2
    target_repulsion = np.einsum("ij,ijd->id", target_strength, outward)

    guide = np.zeros((n, 2))
    alignment = np.zeros((n, 2))
    cohesion = np.zeros((n, 2))
    reference_error = np.zeros((n, 2))
    phase_error = np.zeros(n)
    target_velocity = np.zeros((n, 2))
    target_distance = np.zeros(n)
    target_normal = np.zeros((n, 2))
    crew_sizes = np.zeros(n)
    for j, members in enumerate(world._crews):
        ids = np.asarray(members, dtype=int)
        if not len(ids) or world.confirmed[j]:
            continue
        rel = relative[ids, j]
        distance = target_distances[ids, j]
        normal = rel / np.maximum(distance[:, None], 1e-9)
        tangent = np.column_stack((-normal[:, 1], normal[:, 0]))
        references = _reference_positions(world, j, ids)
        reference_relative = references - world.target_pos[j]
        angle_error = wrap_angle(np.arctan2(reference_relative[:, 1], reference_relative[:, 0]) -
                                 np.arctan2(rel[:, 1], rel[:, 0]))
        # Speed commands, not kinematic position updates. Near the ring,
        # radial convergence slows to avoid persistent inertial overshoot.
        radial_speed = np.clip(float(config.get("boids_radial_gain", 0.65)) * (radius - distance), -1.7, 1.7)
        tangent_speed = np.clip(float(config.get("boids_phase_gain", 0.55)) * radius * angle_error, -1.8, 1.8)
        guide[ids] = radial_speed[:, None] * normal + tangent_speed[:, None] * tangent
        alignment[ids] = velocity[ids].mean(axis=0) - velocity[ids]
        cohesion[ids] = pos[ids].mean(axis=0) - pos[ids]
        reference_error[ids] = references - pos[ids]
        phase_error[ids] = angle_error
        target_velocity[ids] = world.target_vel[j]
        target_distance[ids] = distance
        target_normal[ids] = normal
        crew_sizes[ids] = len(ids)

    separation_velocity = _limit_vectors(float(config.get("boids_separation_gain", 2.0)) * separation, 2.4)
    avoidance_velocity = _limit_vectors(float(config.get("boids_target_gain", 0.6)) * target_repulsion, 2.4)
    desired_ground = (target_velocity + guide + separation_velocity + avoidance_velocity +
                      float(config.get("boids_alignment_gain", 0.15)) * alignment +
                      float(config.get("boids_cohesion_gain", 0.025)) * cohesion)
    # Explicit task-adapted variant. The historical Boids field is unchanged
    # unless the new profile requests closing-speed anticipation. This belongs
    # to the rule controller, NOT the shared <=0.5 s emergency safety guard.
    # Only present relative positions/velocities are used; no target model.
    if config.get("boids_closing_avoidance", False):
        normal = delta / np.maximum(distances[..., None], 1e-12)
        relative_velocity = velocity[:, None, :] - velocity[None, :, :]
        closing = np.maximum(0., -np.einsum("ijk,ijk->ij", normal, relative_velocity))
        perception = float(config.get("boids_anticipation_range", 32.0))
        boat_strength = r_safe * closing / np.maximum(distances-r_safe, .25*r_safe)
        boat_strength *= distances < perception
        anticipated = np.einsum("ij,ijd->id", boat_strength, normal)
        target_relative_velocity = velocity[:, None, :] - np.asarray(world.target_vel)[None, :, :]
        target_closing = np.maximum(0., -np.einsum("ijk,ijk->ij", outward, target_relative_velocity))
        target_strength = r_safe * target_closing / np.maximum(target_distances-r_safe, .25*r_safe)
        target_strength *= target_distances < perception
        anticipated += np.einsum("ij,ijd->id", target_strength, outward)
        if config.get("boids_tangent_avoidance", False):
            # Radial repulsion alone cannot resolve a symmetric head-on
            # encounter with an independently moving external target. Use a
            # deterministic tangential steering field for a measured closing
            # encounter; this is ordinary rule feedback, not trajectory search.
            lookahead = float(config.get("boids_encounter_lookahead", 5.0))
            def circulation(relative, rel_velocity, normals, distances):
                squared = np.sum(rel_velocity**2, axis=-1)
                tca = -np.sum(relative*rel_velocity, axis=-1) / np.maximum(squared, 1e-12)
                endpoint = relative + np.clip(tca, 0., lookahead)[..., None]*rel_velocity
                miss = np.linalg.norm(endpoint, axis=-1)
                risk = np.clip((r_safe+3.-miss)/(r_safe+3.), 0., 1.)
                risk *= (tca > 0.) & (tca < lookahead) & (distances < perception)
                magnitude = .6*np.sqrt(squared)*risk
                tangent = np.stack((normals[..., 1], -normals[..., 0]), axis=-1)
                return np.einsum("ij,ijd->id", magnitude, tangent)
            anticipated += circulation(delta, relative_velocity, normal, distances)
            anticipated += circulation(relative, target_relative_velocity, outward, target_distances)
        desired_ground[active] += _limit_vectors(anticipated, 2.4)[active]
    desired_ground[~active] = separation_velocity[~active] + avoidance_velocity[~active]
    desired_ground = _limit_vectors(desired_ground, float(config.get("boids_max_speed", 2.2)))
    thrust = velocity_to_thrust(world, desired_ground)
    return {"separation": separation, "alignment": alignment, "cohesion": cohesion,
            "guide": guide, "phase_error": phase_error, "reference_error": reference_error,
            "target_velocity": target_velocity, "target_distance": target_distance,
            "target_normal": target_normal, "crew_sizes": crew_sizes, "active": active,
            "boat_distances": distances, "target_distances": target_distances,
            "desired_velocity": desired_ground, "boids": thrust_to_action(thrust).astype(np.float32)}


def velocity_to_thrust(world, desired_ground):
    """Feedback-linearized surge/yaw servo using the same Fossen coefficients.

    Sway remains uncontrolled and is integrated by the environment. Large
    heading errors reduce surge demand; the twin thrusters can turn in place.
    This is an explicit task-adapted Boids-to-thrust map, not the original
    ARBoids unit-force normalization.
    """
    state = np.asarray(world.state)
    yaw, u, v, r = state[:, 2], state[:, 3], state[:, 4], state[:, 5]
    desired_water = np.asarray(desired_ground) - np.asarray(world.current)[None, :]
    local = body_components(desired_water, yaw)
    speed = np.linalg.norm(local, axis=1)
    heading_error = np.arctan2(local[:, 1], local[:, 0])
    heading_error = np.where(speed > 0.06, heading_error, 0.0)
    u_desired = speed * np.maximum(np.cos(heading_error), 0.0)**2
    r_desired = np.clip(float(world.config.get("boids_heading_gain", 1.35)) * heading_error, -0.55, 0.55)
    force = (380.0 * float(world.config.get("boids_surge_gain", 1.1)) * (u_desired - u)
             - 400.0 * v * r + (100.0 + 150.0 * np.abs(u)) * u)
    moment = (1430.0 * float(world.config.get("boids_yaw_gain", 1.4)) * (r_desired - r)
              + 20.0 * u * v + (980.0 + 950.0 * np.abs(r)) * r)
    differential = moment / HALF_BEAM
    return np.column_stack((0.5 * (force + differential), 0.5 * (force - differential)))
