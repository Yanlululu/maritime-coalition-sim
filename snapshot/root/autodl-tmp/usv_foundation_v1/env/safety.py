"""Unified dynamics-aware predictive safety projection for every vessel.

Velocity half-spaces use ALL hulls/targets and are mapped back through the
underactuated dynamic servo. A short Fossen rollout rejects imminent unsafe
commands. This is an empirical safety filter, not a formal viability proof.
"""
import numpy as np
from .dynamics import advance_hulls, earth_velocity, to_action, to_thrust, velocity_thrust
from .geometry import swept_distance_sq


class SafetyFilter:
    def __init__(self, config):
        self.config = config
        self.calls = 0
        self.interventions = 0
        self.rejections = 0
        self.last_mask = None

    def apply(self, world, action):
        raw = np.clip(np.asarray(action, dtype=np.float64), -1., 1.)
        self.calls += 1
        if not self.config.get('safety_enabled', True):
            self.last_mask = np.zeros(world.n_usv, dtype=bool)
            return raw
        state, position = world.state, world.state[:, :2]
        n = world.n_usv
        safe = world.r_safe
        guard = safe + float(self.config.get('safety_margin', 3.))
        velocity = earth_velocity(state, world.current)
        # Predict the command's near-future velocity with the same 3-DoF model.
        probe = state.copy()
        thrust = to_thrust(raw)
        for _ in range(4):
            advance_hulls(probe, thrust, world.current, .1)
        desired = earth_velocity(probe, world.current)
        delta = position[:, None, :] - position[None, :, :]
        distances = np.linalg.norm(delta, axis=-1)
        normal = delta / np.maximum(distances[..., None], 1.e-9)
        ii, jj = np.triu_indices(n, 1)
        target_delta = position[:, None, :] - world.target_pos[None, :, :]
        target_distance = np.linalg.norm(target_delta, axis=-1)
        target_normal = target_delta / np.maximum(target_distance[..., None], 1.e-9)
        corrected = desired.copy()
        touched = np.zeros(n, dtype=bool)
        for _ in range(3):
            for i, j in zip(ii, jj):
                if distances[i, j] > 24.:
                    continue
                direction = normal[i, j]
                relative = float((corrected[i] - corrected[j]) @ direction)
                bound = -.55 * (distances[i, j] - guard)
                violation = bound - relative
                if violation > 0:
                    change = .5 * violation * direction
                    corrected[i] += change
                    corrected[j] -= change
                    # Consistent circulation around the common encounter.
                    # Opposite tangents for the two boats prevent symmetry deadlock.
                    tangent = np.array([-direction[1], direction[0]])
                    amount = .18 * min(violation, 1.5)
                    corrected[i] += amount * tangent
                    corrected[j] -= amount * tangent
                    touched[i] = touched[j] = True
            for i in range(n):
                for j in range(world.n_targets):
                    if target_distance[i, j] > 24.:
                        continue
                    direction = target_normal[i, j]
                    relative = float((corrected[i] - world.target_vel[j]) @ direction)
                    violation = -.6 * (target_distance[i, j] - guard) - relative
                    if violation > 0:
                        corrected[i] += violation * direction
                        corrected[i] += .2 * min(violation, 1.5) * np.array([-direction[1], direction[0]])
                        touched[i] = True
        if touched.any():
            thrust[touched] = velocity_thrust(state[touched], corrected[touched], world.current)
        # Screen imminent movement using full dynamics and globally shared
        # target velocity. This finite horizon predictor is not a certificate.
        close = (distances + np.eye(n) * 1.e6 < safe + 4.).any() or (target_distance < safe + 4.).any()
        if close:
            predicted = state.copy()
            targets = world.target_pos.copy()
            endangered = np.zeros(n, bool)
            for _ in range(8):
                old, old_targets = predicted[:, :2].copy(), targets.copy()
                advance_hulls(predicted, thrust, world.current, .1)
                targets += .1 * world.target_vel
                dist = swept_distance_sq(old[ii] - old[jj], predicted[ii, :2] - predicted[jj, :2])
                bad = dist < (safe + .6) ** 2
                endangered[ii[bad]] = True
                endangered[jj[bad]] = True
                td = swept_distance_sq(old[:, None] - old_targets[None], predicted[:, None, :2] - targets[None])
                endangered |= (td < (safe + .6) ** 2).any(axis=1)
            if endangered.any():
                emergency = corrected.copy()
                for i in np.flatnonzero(endangered):
                    nearest = int(np.argmin(np.where(np.arange(n) == i, np.inf, distances[i])))
                    jt = int(np.argmin(target_distance[i]))
                    if distances[i, nearest] < target_distance[i, jt]:
                        away = normal[i, nearest]
                    else:
                        away = target_normal[i, jt]
                    emergency[i] = .85 * away + .25 * np.array([-away[1], away[0]])
                thrust[endangered] = velocity_thrust(state[endangered], emergency[endangered], world.current, speed_gain=2.8)
                touched |= endangered
                self.rejections += int(endangered.sum())
        filtered = to_action(thrust)
        self.last_mask = np.any(np.abs(filtered - raw) > 1.e-10, axis=1)
        self.interventions += int(self.last_mask.sum())
        return filtered
