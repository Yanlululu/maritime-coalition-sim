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


class IntermediateSafetyFilter(SafetyFilter):
    """Versioned one-action projection at intermediate times, not just t=h.

    The legacy guard checks the terminal half-space only. A trajectory can
    enter the exclusion disk and leave it again before h, while satisfying that
    endpoint inequality. This variant constrains ten intermediate instants and
    adds the projected quadratic minimum. All use ONE current-state acceleration
    linearization and the SAME <=0.5 s horizon, with observed target CV motion.
    There is no action-candidate rollout, target-model access or long planning.

    A small declared clearance margin covers some linearization error; it is not
    a proof of nonlinear safety. Infeasible projections remain explicitly marked.
    The old class/default is unchanged for reproducibility of v1.2 evidence.
    """
    version = 'intermediate-projection-v2'

    def __init__(self, config):
        super().__init__(config)
        self.margin = float(config.get('safety_projection_margin', .1))
        if not np.isfinite(self.margin) or not 0 <= self.margin <= .5:
            raise ValueError('Short-projection margin must be finite in [0,0.5] m')
        self.last_predicted_normal_clearance = None
        self.last_constraint_count = 0

    def apply(self, world, action):
        raw = np.asarray(action, dtype=np.float64)
        if raw.shape != (world.n_usv, 2) or not np.isfinite(raw).all():
            raise ValueError('Safety requires finite vessel-by-two thrust actions')
        raw = np.clip(raw, -1., 1.)
        n, h = world.n_usv, self.horizon
        self.calls += 1
        self.last_mask = np.zeros(n, dtype=bool)
        self.last_candidate_count = self.last_constraint_count = 0
        self.last_prediction_horizon = 0.
        self.last_predicted_clearance = self.last_prediction_feasible = None
        self.last_predicted_normal_clearance = None
        if not self.config.get('safety_enabled', True):
            return raw
        state = world.state
        position, velocity = state[:, :2], earth_velocity(state, world.current)
        rates = derivative(state, to_thrust(raw), world.current)
        c, s = np.cos(state[:, 2]), np.sin(state[:, 2])
        du, dv, r = rates[:, 3], rates[:, 4], state[:, 5]
        u, v = state[:, 3], state[:, 4]
        acceleration = np.column_stack((c*(du-r*v)-s*(dv+r*u),
                                        s*(du-r*v)+c*(dv+r*u)))
        gain = 750. / MASS[0] * np.column_stack((c, s))
        pairs = []
        times = np.linspace(h / 10., h, 10)
        guard = world.r_safe + self.margin
        for i in range(n):
            for j in range(i+1, n):
                pairs.append((i, j, position[i]-position[j], velocity[i]-velocity[j], acceleration[i]-acceleration[j]))
            for j in world.active_target_ids:
                pairs.append((i, None, position[i]-world.target_pos[j], velocity[i]-world.target_vel[j], acceleration[i]))
        constraints, checked_pairs, clearances = [], [], []
        for i, j, relative, relative_velocity, relative_acceleration in pairs:
            length = float(np.linalg.norm(relative))
            normal = relative / max(length, 1e-12)
            speed = float(normal @ relative_velocity)
            accel = float(normal @ relative_acceleration)
            minimum_time = float(np.clip(-speed / accel, 0., h)) if accel > 0 else h
            sample_times = np.unique(np.r_[times, minimum_time])
            sample_times = sample_times[sample_times > 1e-10]
            projected = length + sample_times*speed + .5*sample_times**2*accel
            closest = self._closest(relative, relative_velocity, h)
            clearances.append(closest)
            initially_active = closest <= guard or np.min(projected) <= guard
            row_gain = np.zeros((n, 2))
            row_gain[i] = float(normal @ gain[i])
            if j is not None:
                row_gain[j] = -float(normal @ gain[j])
            row_gain = row_gain.ravel()
            checked_pairs.append((length, speed, accel, row_gain))
            if not initially_active:
                continue
            for t, prediction in zip(sample_times, projected):
                constraints.append((.5*t*t*row_gain, guard-float(prediction)))
        if not constraints:
            return raw
        self.risk_activations += 1
        self.last_prediction_horizon = h
        self.last_predicted_clearance = min(clearances)
        delta = np.zeros(raw.size)
        # Finite cyclic half-space projection with actuator-box projection.
        # Add the post-projection quadratic minimum for EVERY pair, including
        # initially safe pairs that another pair's correction can make unsafe.
        for _ in range(24):
            for row, rhs in constraints:
                violation = rhs - float(row @ delta)
                norm2 = float(row @ row)
                if violation > 0 and norm2 > 1e-14:
                    delta += violation / norm2 * row
                    delta = np.clip(raw.ravel()+delta, -1., 1.)-raw.ravel()
            added = False
            for length, speed, accel, row_gain in checked_pairs:
                changed = accel + float(row_gain @ delta)
                t = float(np.clip(-speed / changed, 0., h)) if changed > 0 else h
                if t > 1e-10:
                    row = .5*t*t*row_gain
                    rhs = guard-(length+t*speed+.5*t*t*accel)
                    if float(row @ delta) < rhs - 1e-8:
                        constraints.append((row, rhs))
                        added = True
            if not added and all(float(row @ delta) >= rhs-1e-8 for row, rhs in constraints):
                break
        minima = []
        for length, speed, accel, row_gain in checked_pairs:
            changed = accel + float(row_gain @ delta)
            t = float(np.clip(-speed / changed, 0., h)) if changed > 0 else h
            minima.append(min(length, length+h*speed+.5*h*h*changed,
                              length+t*speed+.5*t*t*changed))
        self.last_predicted_normal_clearance = min(minima)
        self.last_constraint_count = len(constraints)
        feasible = (all(float(row @ delta) >= rhs-1e-8 for row, rhs in constraints)
                    and min(minima) >= guard-1e-8)
        self.last_prediction_feasible = feasible
        self.infeasible_predictions += int(not feasible)
        filtered = np.clip(raw+delta.reshape(n, 2), -1., 1.)
        self.last_mask = np.any(np.abs(filtered-raw) > 1e-10, axis=1)
        self.interventions += int(self.last_mask.sum())
        return filtered
