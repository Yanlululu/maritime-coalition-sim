"""Deterministic geometric candidate assignments; no learned future costs."""

from __future__ import annotations

import itertools

import numpy as np
from scipy.optimize import linear_sum_assignment

from .constants import wrap_angle
from .observations import ROLE_FRAME


def reference_slots(world, target_id=0):
    if hasattr(world, "reference_slots"):
        return np.asarray(world.reference_slots(target_id), dtype=float)
    members = np.asarray(world._crews[target_id], dtype=int)
    velocity = np.asarray(world.target_vel[target_id], dtype=float)
    heading = float(np.arctan2(velocity[1], velocity[0])) if np.linalg.norm(velocity) > 1e-8 else float(world.target_heading[target_id])
    angles = heading - 2.0 * np.pi * np.arange(len(members)) / len(members)
    return world.target_pos[target_id] + world.radius * np.column_stack((np.cos(angles), np.sin(angles)))


def coalition_role_map(world, target_id=0, lambdas=None, pi=None):
    """Explicit member-index→role, inverse index/ID and role-aligned weights."""
    members = np.asarray(world._crews[target_id], dtype=int)
    config = world.coalition_configs[target_id]
    permutation = np.asarray(config["pi"] if pi is None else pi)
    if (permutation.shape != (len(members),) or not np.issubdtype(permutation.dtype, np.integer)
            or sorted(permutation.tolist()) != list(range(len(members)))):
        raise ValueError("pi must map each coalition member index to a distinct role")
    inverse = np.argsort(permutation, kind="stable")
    values = config.get("lambdas") if lambdas is None else lambdas
    if values is not None:
        values = np.asarray(values, dtype=float)
        if values.shape != (len(members),) or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
            raise ValueError("lambdas must be finite [0,1] weights in member order")
    return {"target_id": int(target_id), "role_frame": getattr(world, "config", {}).get("role_frame", ROLE_FRAME),
            "member_ids": members.tolist(), "pi": permutation.tolist(),
            "role_to_member_index": inverse.tolist(), "role_to_member_id": members[inverse].tolist(),
            "lambdas_member": None if values is None else values.tolist(),
            "lambdas_role": None if values is None else values[inverse].tolist()}


def arrival_cost_matrix(world, target_id=0):
    """Heuristic ETA matrix used only to choose slots, never advance world time.

    The matrix combines actual range, current heading and relative speed.
    All reported completion times still come exclusively from World.step.
    """
    members = np.asarray(world._crews[target_id], dtype=int)
    slots = reference_slots(world, target_id)
    delta = slots[None, :, :] - world.state[members, None, :2]
    distance = np.linalg.norm(delta, axis=2)
    bearing = np.arctan2(delta[..., 1], delta[..., 0])
    turn = np.abs(wrap_angle(bearing - world.state[members, None, 2]))
    relative_speed = np.linalg.norm(world.boat_velocities()[members] - world.target_vel[target_id], axis=1)
    nominal = float(world.config.get("matching_nominal_speed", 1.8))
    speed = np.maximum(0.5, 0.75 * nominal + 0.25 * relative_speed)
    return distance / speed[:, None] + turn / float(world.config.get("matching_yaw_rate", 0.55))


def hungarian_assignment(world, target_id=0):
    matrix = arrival_cost_matrix(world, target_id)
    rows, columns = linear_sum_assignment(matrix)
    pi = np.empty(len(rows), dtype=int)
    pi[rows] = columns
    return pi.tolist()


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def crossing_count(positions, destinations):
    """Count proper straight-segment crossings as a candidate-ranking feature.

    These hypothetical chords are not executed trajectories and are not a
    collision certificate; candidates are evaluated by physical rollouts.
    """
    total = 0
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            a, b, c, d = positions[i], destinations[i], positions[j], destinations[j]
            ab, cd = b - a, d - c
            if (_cross(ab, c - a) * _cross(ab, d - a) < -1e-10 and
                    _cross(cd, a - c) * _cross(cd, b - c) < -1e-10):
                total += 1
    return total


def two_opt_neighbors(pi):
    """All pair-swap assignment neighbors, with no permutation duplicates."""
    base = tuple(int(x) for x in pi)
    for i in range(len(base)):
        for j in range(i + 1, len(base)):
            item = list(base)
            item[i], item[j] = item[j], item[i]
            yield tuple(item)


def top_k_matchings(world, target_id=0, k=6, previous=None, crossing_penalty=8.0):
    """Rank permutations by geometric ETA plus crossings, always retaining prior pi.

    Teams contain at most six vessels, so all <=720 permutations are cheap
    enough to score exactly. This includes all two-opt alternatives. There
    is no future-cost predictor, CEM optimizer, or fictitious service time.
    """
    members = np.asarray(world._crews[target_id], dtype=int)
    m = len(members)
    if not 3 <= m <= 6 or int(k) != k or k < 1:
        raise ValueError("Use a 3..6-member coalition and a positive integer k")
    if previous is None:
        previous = world.coalition_configs[target_id]["pi"]
    previous = tuple(int(x) for x in previous)
    if sorted(previous) != list(range(m)):
        raise ValueError("previous must assign each slot exactly once")
    hungarian = tuple(hungarian_assignment(world, target_id))
    two_opt = set(two_opt_neighbors(previous)) | set(two_opt_neighbors(hungarian))
    matrix = arrival_cost_matrix(world, target_id)
    slots = reference_slots(world, target_id)
    positions = world.state[members, :2]
    candidates = []
    for permutation in itertools.permutations(range(m)):
        crossings = crossing_count(positions, slots[list(permutation)])
        eta = float(matrix[np.arange(m), permutation].sum())
        source = "previous" if permutation == previous else "hungarian" if permutation == hungarian else "two_opt" if permutation in two_opt else "permutation"
        candidates.append({**coalition_role_map(world, target_id, pi=permutation), "geometric_cost": eta + crossing_penalty * crossings,
                           "eta_sum": eta, "crossings": crossings, "source": source})
    candidates.sort(key=lambda item: (item["geometric_cost"], tuple(item["pi"])))
    selected = candidates[:int(k)]
    if not any(tuple(item["pi"]) == previous for item in selected):
        previous_item = next(item for item in candidates if tuple(item["pi"]) == previous)
        selected[-1] = previous_item
    # With space for at least two proposals, retain a nearby prior swap as
    # well as the exact prior. This is a candidate set, not an execution rule.
    prior_neighbors = set(two_opt_neighbors(previous))
    if len(selected) >= 2 and not any(tuple(item["pi"]) in prior_neighbors for item in selected):
        neighbor = next(item for item in candidates if tuple(item["pi"]) in prior_neighbors)
        replace = next(index for index in range(len(selected) - 1, -1, -1)
                       if tuple(selected[index]["pi"]) != previous)
        selected[replace] = neighbor
    return selected


topK_matching = top_k_matchings
