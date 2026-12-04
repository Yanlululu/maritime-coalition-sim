"""Reactive, short-horizon, observable-only bounded-thrust guard.

No target dynamics access, integration rollout, action grid or route search.
Targets use measured instantaneous constant velocity. Approximate last-moment
projection cannot guarantee safety; the controller must handle long encounters.
"""
import numpy as np
from .dynamics import MASS, derivative, earth_velocity, to_thrust


class SafetyFilter:
    def __init__(self, config):
        self.config = config
        self.horizon = float(config.get('safety_prediction_horizon', .5))
        if not np.isfinite(self.horizon) or not 0 < self.horizon <= .5:
            raise ValueError('Reactive safety horizon must be in (0, 0.5] seconds')
        for key in ('safety_prediction_horizon_max', 'safety_prediction_horizon_min'):
            if key in config and float(config[key]) > .5:
                raise ValueError('Legacy long-horizon safety configuration is forbidden')
        self.calls = self.interventions = self.rejections = 0
        self.prediction_calls = self.predicted_candidates = 0
        self.risk_activations = self.infeasible_predictions = 0
        self.last_mask = None
        self.last_candidate_count = 0
        self.last_prediction_horizon = 0.
        self.last_predicted_clearance = None
        self.last_prediction_feasible = None

    @staticmethod
    def _closest(relative_position, relative_velocity, horizon):
        speed2 = float(relative_velocity @ relative_velocity)
        t = np.clip(-float(relative_position @ relative_velocity) / max(speed2, 1e-12), 0., horizon)
        return float(np.linalg.norm(relative_position + t * relative_velocity))

    def apply(self, world, action):
        raw = np.asarray(action, dtype=np.float64)
        if raw.shape != (world.n_usv, 2) or not np.isfinite(raw).all():
            raise ValueError('Safety requires finite vessel-by-two thrust actions')
        raw = np.clip(raw, -1., 1.)
        self.calls += 1
        self.last_mask = np.zeros(world.n_usv, dtype=bool)
        self.last_candidate_count = 0
        self.last_prediction_horizon = 0.
        self.last_predicted_clearance = self.last_prediction_feasible = None
        if not self.config.get('safety_enabled', True):
            return raw
        h = self.horizon
        state, n = world.state, world.n_usv
        position = state[:, :2]
        velocity = earth_velocity(state, world.current)
        # One current-state acceleration linearization, no forward integration.
        rates = derivative(state, to_thrust(raw), world.current)
        c, s = np.cos(state[:, 2]), np.sin(state[:, 2])
        du, dv, yaw = rates[:, 3], rates[:, 4], state[:, 5]
        u, v = state[:, 3], state[:, 4]
        acceleration = np.column_stack((c*(du-yaw*v)-s*(dv+yaw*u),
                                        s*(du-yaw*v)+c*(dv+yaw*u)))
        command_gain = .5*h*h*750./MASS[0] * np.column_stack((c, s))
        predicted = position+h*velocity+.5*h*h*acceleration
        constraints, clearances = [], []
        guard = world.r_safe + .1
        for i in range(n):
            for j in range(i+1, n):
                relative = position[i]-position[j]
                closest = self._closest(relative, velocity[i]-velocity[j], h)
                clearances.append(closest)
                if closest > guard:
                    continue
                normal = relative/max(float(np.linalg.norm(relative)), 1e-12)
                row = np.zeros((n, 2))
                row[i] = float(normal @ command_gain[i])
                row[j] = -float(normal @ command_gain[j])
                rhs = world.r_safe-float(normal @ (predicted[i]-predicted[j]))
                constraints.append((row.ravel(), rhs))
            for j in world.active_target_ids:
                relative = position[i]-world.target_pos[j]
                closest = self._closest(relative, velocity[i]-world.target_vel[j], h)
                clearances.append(closest)
                if closest > guard:
                    continue
                normal = relative/max(float(np.linalg.norm(relative)), 1e-12)
                row = np.zeros((n, 2))
                row[i] = float(normal @ command_gain[i])
                # Only observable constant-velocity target extrapolation.
                target_end = world.target_pos[j]+h*world.target_vel[j]
                rhs = world.r_safe-float(normal @ (predicted[i]-target_end))
                constraints.append((row.ravel(), rhs))
        if not constraints:
            return raw
        self.risk_activations += 1
        self.last_prediction_horizon = h
        self.last_predicted_clearance = min(clearances)
        delta = np.zeros(raw.size)
        # One action projected on linear half-spaces and actuator box.
        # Convex projection iterations do not search trajectory candidates.
        for _ in range(3):
            for row, rhs in constraints:
                violation = rhs-float(row @ delta)
                norm2 = float(row @ row)
                if violation > 0 and norm2 > 1e-14:
                    delta += violation/norm2*row
                    delta = np.clip(raw.ravel()+delta, -1., 1.)-raw.ravel()
        feasible = all(float(row @ delta) >= rhs-1e-8 for row, rhs in constraints)
        self.last_prediction_feasible = feasible
        self.infeasible_predictions += int(not feasible)
        filtered = np.clip(raw+delta.reshape(n, 2), -1., 1.)
        self.last_mask = np.any(np.abs(filtered-raw) > 1e-10, axis=1)
        self.interventions += int(self.last_mask.sum())
        return filtered
