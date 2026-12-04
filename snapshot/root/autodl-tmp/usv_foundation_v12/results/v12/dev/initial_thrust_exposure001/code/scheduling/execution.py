"""Common fleet execution, separate from the trained active-coalition policy.

IDLE navigation is an explicit, untrained reactive rule shared by every baseline.
It adds measured closing-speed repulsion to the existing rule's idle velocity:
sum_o n_io * r_safe * max(0, -(v_i-v_o).n_io) / max(d_io-r_safe, .25*r_safe).
The original speed bound, Fossen thrust servo and World safety filter remain in
force. Only current other-vessel and unconfirmed-target positions/velocities are
used: no target model, future trajectory, candidate search or longer horizon.

This fixed rule has limited development evidence, not a safety guarantee or a
claim that the single-target Actor learned standby behavior. The adapter has no
own mutable control state and does not advance the physical clock.
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np


EXECUTION_POLICY_VERSION = "fleet-idle-relative-velocity-v1"


class FleetExecutionController:
    """Preserve active actions/weights; override only currently unassigned IDLEs.

    ``action_details`` preserves the wrapped details, including ``theta``,
    ``decision`` and role mappings. ``policy_action`` records the original action;
    ``idle_override`` identifies where that action is not executed. The returned
    ``action`` still goes through the unchanged World safety filter.

    State/configuration methods delegate to the wrapped controller. A timing or
    recording wrapper that already encloses this adapter should expose the same
    ``execution_policy`` marker so ``ensure_fleet_execution_controller`` leaves it
    intact, even when it provides only ``act``.
    """

    execution_policy = EXECUTION_POLICY_VERSION

    def __init__(self, controller):
        self.controller = controller.controller if isinstance(controller, FleetExecutionController) else controller

    def __getattr__(self, name):
        # Do not proxy copy/pickle special methods or recurse during unpickling.
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(object.__getattribute__(self, "controller"), name)

    def action_details(self, world):
        provider = getattr(self.controller, "action_details", None)
        details = dict(provider(world)) if callable(provider) else {"action": self.controller.act(world)}
        policy_action = np.asarray(details["action"])
        n = int(world.n_usv)
        if policy_action.shape != (n, 2) or not np.isfinite(policy_action).all():
            raise ValueError("Fleet execution requires finite vessel-by-two actions")
        # Physical continuous-action controllers use floating arrays. Preserve
        # their dtype/bit patterns; promote integer fixtures to avoid truncation.
        action = policy_action.copy() if policy_action.dtype.kind == "f" else policy_action.astype(float)
        assignments, status = np.asarray(world.assignments), np.asarray(world.status)
        if assignments.shape != (n,) or status.shape != (n,):
            raise ValueError("Fleet execution requires current per-vessel assignment and status")
        idle = (assignments < 0) & (status == "IDLE")
        ids = np.flatnonzero(idle)
        if len(ids):
            # Imported only for standby execution, never fed into the active
            # policy (including the physical-only pure-SAC observation path).
            from control.constants import thrust_to_action
            from control.guidance import fields, velocity_to_thrust

            desired = fields(world)["desired_velocity"].copy()
            velocity = np.asarray(world.boat_velocities())
            position = np.asarray(world.state)[:, :2]
            target_ids = np.flatnonzero(~np.asarray(world.confirmed, dtype=bool))
            target_position = np.asarray(world.target_pos)[target_ids]
            target_velocity = np.asarray(world.target_vel)[target_ids]
            safe = float(world.r_safe)
            for uid in ids:
                other = np.flatnonzero(np.arange(n) != uid)
                obstacle_position = np.concatenate((position[other], target_position), axis=0)
                obstacle_velocity = np.concatenate((velocity[other], target_velocity), axis=0)
                relative = position[uid] - obstacle_position
                distance = np.linalg.norm(relative, axis=1)
                normal = relative / np.maximum(distance[:, None], 1e-12)
                closing = np.maximum(0.0, -np.einsum("ij,ij->i", velocity[uid] - obstacle_velocity, normal))
                magnitude = safe * closing / np.maximum(distance - safe, .25 * safe)
                desired[uid] += np.sum(normal * magnitude[:, None], axis=0)
            cap = float(world.config.get("boids_max_speed", 2.2))
            speed = np.linalg.norm(desired[ids], axis=1)
            desired[ids] *= np.minimum(1.0, cap / np.maximum(speed, 1e-12))[:, None]
            action[ids] = thrust_to_action(velocity_to_thrust(world, desired))[ids]
        details.update(action=action, policy_action=policy_action.copy(),
                       idle_override=idle, execution_policy=self.execution_policy)
        return details

    def act(self, world):
        return self.action_details(world)["action"]

    def save_state(self):
        """The adapter is stateless; retain the underlying snapshot contract."""
        return self.controller.save_state()

    def restore_state(self, state):
        return self.controller.restore_state(state)

    @contextmanager
    def frozen_configuration(self, *args, **kwargs):
        # Yield this adapter so ``with ... as controller`` cannot bypass standby.
        with self.controller.frozen_configuration(*args, **kwargs):
            yield self


def ensure_fleet_execution_controller(controller):
    """Idempotently add fleet execution, respecting marked outer wrappers."""
    if getattr(controller, "execution_policy", None) == EXECUTION_POLICY_VERSION:
        return controller
    return FleetExecutionController(controller)
