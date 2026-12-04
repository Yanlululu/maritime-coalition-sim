"""Unified dynamics-aware predictive safety projection for every vessel.

Velocity half-spaces use ALL hulls/targets and are mapped back through the
underactuated dynamic servo. A short Fossen rollout rejects imminent unsafe
commands. This is an empirical safety filter, not a formal viability proof.
"""
from itertools import product
from types import SimpleNamespace
import numpy as np
from .dynamics import advance_hulls, earth_velocity, to_action, to_thrust, velocity_thrust, wrap
from .geometry import swept_distance_sq
from .targets import advance_targets


class SafetyFilter:
    def __init__(self, config):
        self.config = config
        self.calls = 0
        self.interventions = 0
        self.rejections = 0
        self.last_mask = None
        self.prediction_calls = 0
        self.predicted_candidates = 0
        self.risk_activations = 0
        self.infeasible_predictions = 0
        self.last_candidate_count = 0
        self.last_prediction_horizon = 0.
        self.last_predicted_clearance = None
        self.last_prediction_feasible = None

    def _risk_horizon(self, world, velocity, distances, normal, target_distance, target_normal):
        """Warn before available clearance is shorter than turn/brake response.

        A stationary vessel can be endangered by a moving target, so warning
        uses relative closing velocity, not vessel speed alone. The horizon is
        a diagnostic lookahead, never a replacement for physical task time.
        """
        maximum = float(self.config.get('safety_prediction_horizon_max', 4.5))
        minimum = float(self.config.get('safety_prediction_horizon_min', 1.2))
        reaction = float(self.config.get('safety_reaction_time', .6))
        yaw_rate = float(self.config.get('safety_planning_yaw_rate', .65))
        braking = np.linalg.norm(velocity, axis=1) / 2.0
        closing = np.maximum(-np.einsum('ijd,ijd->ij', velocity[:, None] - velocity[None], normal), 0.)
        escape = .5 * (velocity[:, None] + velocity[None]) + .9 * normal
        turn = np.abs(wrap(np.arctan2(escape[..., 1], escape[..., 0]) - world.state[:, None, 2])) / yaw_rate
        horizon = np.clip(reaction + turn + braking[:, None], minimum, maximum)
        distance_budget = distances - world.r_safe - float(self.config.get('safety_prediction_margin', .8))
        risk = (closing > .05) & (distance_budget <= closing * horizon)
        np.fill_diagonal(risk, False)
        target_closing = np.maximum(-np.einsum('ijd,ijd->ij', velocity[:, None] - world.target_vel[None], target_normal), 0.)
        target_escape = world.target_vel[None] + .9 * target_normal
        target_turn = np.abs(wrap(np.arctan2(target_escape[..., 1], target_escape[..., 0]) - world.state[:, None, 2])) / yaw_rate
        target_horizon = np.clip(reaction + target_turn + braking[:, None], minimum, maximum)
        target_budget = target_distance - world.r_safe - float(self.config.get('safety_prediction_margin', .8))
        target_risk = (target_closing > .05) & (target_budget <= target_closing * target_horizon)
        active_horizons = np.concatenate((horizon[risk], target_horizon[target_risk]))
        return bool(len(active_horizons)), float(active_horizons.max()) if len(active_horizons) else minimum

    def predict_actions(self, world, actions, horizon):
        """Batch bounded twin-thrust rollouts against every hull and target.

        Hull dynamics support a leading candidate dimension. Autonomous target
        motion uses the same batched target integrator, including APF feedback
        from each candidate's hulls. Predictions hold each proposed thrust
        constant; execution remains receding-horizon feedback.
        """
        actions = np.asarray(actions, dtype=np.float64)
        if actions.ndim == 2:
            actions = actions[None]
        if actions.shape[1:] != (world.n_usv, 2) or not np.isfinite(actions).all():
            raise ValueError('Predictor expects finite candidate-by-vessel twin actions')
        dt = float(self.config.get('safety_prediction_dt', .1))
        if not 0 < dt <= .1 or not np.isfinite(horizon) or horizon <= 0:
            raise ValueError('Predictive safety requires 0 < dt <= .1 and a positive horizon')
        count, n = len(actions), world.n_usv
        states = np.repeat(world.state[None], count, axis=0)
        targets = np.repeat(world.target_pos[None], count, axis=0)
        target_velocities = np.repeat(world.target_vel[None], count, axis=0)
        headings = np.repeat(world.target_heading[None], count, axis=0)
        thrust = to_thrust(actions)
        ghost = SimpleNamespace(state=states, target_pos=targets, target_vel=target_velocities,
                    target_heading=headings, initial_target_heading=world.initial_target_heading,
                    target_specs=world.target_specs, confirmed=world.confirmed,
                    config=world.config, time=world.time)
        ii, jj = np.triu_indices(n, 1)
        candidate_index = np.arange(count)[:, None]
        per_boat = np.full((count, n), np.inf)
        terminal = np.full(count, np.inf)
        elapsed = 0.
        while elapsed < horizon - 1.e-10:
            h = min(dt, horizon - elapsed)
            old, old_targets = states[..., :2].copy(), targets.copy()
            advance_targets(ghost, h)
            ghost.time += h
            advance_hulls(states, thrust, world.current, h)
            hull_distance = np.sqrt(swept_distance_sq(old[:, ii] - old[:, jj],
                                                      states[:, ii, :2] - states[:, jj, :2]))
            target_distance = np.sqrt(swept_distance_sq(old[:, :, None] - old_targets[:, None],
                                                        states[:, :, None, :2] - targets[:, None]))
            np.minimum.at(per_boat, (candidate_index, ii[None]), hull_distance)
            np.minimum.at(per_boat, (candidate_index, jj[None]), hull_distance)
            per_boat = np.minimum(per_boat, target_distance.min(axis=2))
            elapsed += h
        hull_terminal = np.linalg.norm(states[:, ii, :2] - states[:, jj, :2], axis=-1).min(axis=1)
        target_terminal = np.linalg.norm(states[:, :, None, :2] - targets[:, None], axis=-1).min(axis=(1, 2))
        terminal = np.minimum(hull_terminal, target_terminal)
        self.prediction_calls += 1
        self.predicted_candidates += count
        return {'clearance': per_boat.min(axis=1), 'per_boat': per_boat, 'terminal_clearance': terminal}

    def _screen(self, world, raw, projected, horizon, distances):
        required = world.r_safe + float(self.config.get('safety_prediction_margin', .8))
        initial = np.stack((projected, raw, np.clip(world.last_action, -1., 1.)))
        result = self.predict_actions(world, initial, horizon)
        candidates, outcomes = initial, result
        candidate_count = len(candidates)
        if result['clearance'][0] >= required:
            chosen = 0
        else:
            feasible = np.flatnonzero(result['clearance'] >= required)
            if len(feasible):
                chosen = int(feasible[np.argmin(np.mean((initial[feasible] - raw) ** 2, axis=(1, 2)))])
            else:
                # Search only when both the policy and projected command fail.
                # A target-facing vessel can be trapped by a close teammate;
                # therefore joint adjustments are screened globally as well.
                seed = int(np.argmax(result['clearance'] + .02 * result['terminal_clearance']))
                base = initial[seed].copy()
                endangered = int(np.argmin(result['per_boat'][seed]))
                neighbors = distances[endangered].copy()
                neighbors[endangered] = np.inf
                partner = int(np.argmin(neighbors))
                grid = to_action(np.array([[-500., -500.], [-500., 0.], [0., -500.],
                    [-500., 1000.], [1000., -500.], [0., 1000.], [1000., 0.],
                    [1000., 1000.], [0., 0.]]))
                alternatives = []
                for member in (endangered, partner):
                    for pair in grid:
                        action = base.copy()
                        action[member] = pair
                        alternatives.append(action)
                # Joint candidates are finite control samples, not a kinematic
                # escape vector or an unverified emergency override.
                for first, second in product(grid, repeat=2):
                    action = base.copy()
                    action[endangered], action[partner] = first, second
                    alternatives.append(action)
                alternatives = np.asarray(alternatives)
                trial = self.predict_actions(world, alternatives, horizon)
                candidates = np.concatenate((initial, alternatives), axis=0)
                outcomes = {key: np.concatenate((result[key], trial[key]), axis=0) for key in result}
                candidate_count += len(alternatives)
                feasible = np.flatnonzero(outcomes['clearance'] >= required)
                if len(feasible):
                    cost = np.mean((candidates[feasible] - raw) ** 2, axis=(1, 2))
                    chosen = int(feasible[np.argmin(cost)])
                else:
                    # Explicitly record infeasibility. The best verified finite
                    # candidate is an empirical fallback, never a safety proof.
                    score = outcomes['clearance'] + .02 * np.minimum(outcomes['terminal_clearance'], 20.)
                    chosen = int(np.argmax(score))
                    self.infeasible_predictions += 1
            self.rejections += int(np.count_nonzero(np.any(np.abs(candidates[chosen] - projected) > 1.e-10, axis=1)))
        self.last_candidate_count = candidate_count
        self.last_prediction_horizon = horizon
        self.last_predicted_clearance = float(outcomes['clearance'][chosen])
        self.last_prediction_feasible = bool(outcomes['clearance'][chosen] >= required)
        return candidates[chosen]

    def apply(self, world, action):
        raw = np.clip(np.asarray(action, dtype=np.float64), -1., 1.)
        self.calls += 1
        self.last_candidate_count = 0
        self.last_prediction_horizon = 0.
        self.last_predicted_clearance = None
        self.last_prediction_feasible = None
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
        filtered = to_action(thrust)
        risk, horizon = self._risk_horizon(world, velocity, distances, normal, target_distance, target_normal)
        if risk or touched.any():
            self.risk_activations += int(risk)
            filtered = self._screen(world, raw, filtered, horizon, distances)
        self.last_mask = np.any(np.abs(filtered - raw) > 1.e-10, axis=1)
        self.interventions += int(self.last_mask.sum())
        return filtered
