"""True counterfactual physics rollouts with exact caller-state restoration."""

from __future__ import annotations

import copy

import numpy as np


def _components(world, target_id):
    members = np.asarray(world._crews[target_id], dtype=int)
    if world.confirmed[target_id]:
        approach, coverage, hold = 0.0, 0.0, 0.0
    elif len(members):
        radial = np.linalg.norm(world.state[members, :2] - world.target_pos[target_id], axis=1)
        slot_error = np.linalg.norm(world.state[members, :2] - world.references(target_id), axis=1)
        approach = float(np.mean(((radial - world.radius) / world.radius)**2 + 0.25 * (slot_error / world.radius)**2))
        coverage = float(max(0.0, world.gaps[target_id] - world.phi_gap_max)**2 / np.pi**2 +
                         1.0 - world.valid_counts[target_id] / len(members))
        hold = float(1.0 - min(1.0, world.hold[target_id] / world.T_hold))
    else:
        approach, coverage, hold = 1.0, 2.0, 1.0
    pos = world.state[:, :2]
    pairs = np.triu_indices(len(pos), 1)
    bb = np.linalg.norm(pos[pairs[0]] - pos[pairs[1]], axis=1)
    active = np.asarray(world.active_target_ids, dtype=int)
    bt = np.linalg.norm(pos[:, None, :] - world.target_pos[None, active, :], axis=2).ravel()
    nearest = float(min(np.min(bb), np.min(bt) if len(bt) else np.inf))
    safe = float(getattr(world, "r_safe", world.config.get("r_safe", 5.0)))
    safety = max(0.0, (safe + 3.0 - nearest) / 3.0)**2
    return {"approach": approach, "coverage": coverage, "hold": hold, "safety": safety}


class RolloutCost:
    def __init__(self, world, controller, weights=None):
        self.world, self.controller = world, controller
        self.weights = {"approach": 1.0, "coverage": 2.0, "hold": 1.0, "safety": 10.0,
                        **(weights or {})}

    def rollout_cost(self, state_t, pi, lambdas, horizon_H, target_id=0):
        """Hold a configuration while executing the loaded controller in physics.

        Both World and controller are restored even on exceptions. The result
        contains only measured rollout values; no terminal time is estimated.
        """
        if not np.isfinite(horizon_H) or horizon_H <= 0:
            raise ValueError("horizon_H must be a positive physical duration")
        world, controller = self.world, self.controller
        caller = world.save_state()
        controller_state = copy.deepcopy(controller.save_state())
        try:
            world.restore_state(copy.deepcopy(state_t))
            if world.done:
                raise ValueError("Candidate rollouts require a nonterminal starting state")
            world.set_coalition_config(pi, lambdas, target_id=target_id)
            role_mapping = controller.coalition_config(world, target_id)
            start = float(world.time)
            stop = min(start + float(horizon_H), float(world.horizon))
            initial_physics = int(getattr(world, "physics_steps", 0))
            integrated = {key: 0.0 for key in self.weights}
            steps = 0
            with controller.frozen_configuration(target_id=target_id):
                while not world.done and world.time < stop - 1e-10:
                    before = float(world.time)
                    values = _components(world, target_id)
                    world.step(controller.act(world), max_dt=stop - before)
                    elapsed = float(world.time) - before
                    if elapsed <= 0:
                        raise RuntimeError("Physical rollout failed to advance time")
                    for key in integrated:
                        integrated[key] += elapsed * values[key]
                    steps += 1
            final = _components(world, target_id)
            normalized = {key: integrated[key] / horizon_H + 0.25 * final[key] for key in integrated}
            feasible = bool(not world.reason.endswith("collision") and np.isfinite(world.state).all())
            penalty = 1000.0 if not feasible else 100.0 if world.reason == "timeout" else 0.0
            cost = sum(self.weights[key] * normalized[key] for key in normalized) + penalty
            return {"cost": float(cost), "J": float(cost), "feasible": feasible,
                    "components": normalized, "integrated_components": integrated,
                    "terminal_components": final, "penalty": penalty,
                    "elapsed": float(world.time - start), "horizon_H": float(horizon_H),
                    "policy_steps": steps,
                    "physics_steps": int(getattr(world, "physics_steps", 0)) - initial_physics,
                    "reason": world.reason, "target_confirmed": bool(world.confirmed[target_id]),
                    "pi": [int(x) for x in pi], "lambdas": None if lambdas is None else np.asarray(lambdas, dtype=float).tolist(),
                    "role_mapping": role_mapping,
                    "final_state": world.state.copy(), "final_target_pos": world.target_pos.copy()}
        finally:
            world.restore_state(caller)
            controller.restore_state(controller_state)


def rollout_cost(world, controller, state_t, pi, lambdas, horizon_H, target_id=0):
    return RolloutCost(world, controller).rollout_cost(state_t, pi, lambdas, horizon_H, target_id)
