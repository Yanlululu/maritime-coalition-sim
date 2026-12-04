"""Continuous APF observation targets and saturated 3DoF USV ring control.

All motion is integrated; no target-issued berths or kinematic USV paths.
"""
import numpy as np

from .dynamics import (SUBSTEP, SUBSTEPS, advance_hulls, body_components,
                       braking_thrust, over_ground, to_action, to_thrust)


TAU = 2.0 * np.pi
EGO_DIM = 27
NEIGHBOR_DIM = 7
BOIDS_FEATURES = 8


def unit_vectors(angle):
    return np.stack((np.cos(angle), np.sin(angle)), axis=-1)


def squared_norm(vectors):
    return np.einsum('...i,...i->...', vectors, vectors)


def swept_distance_sq(start, end):
    """Minimum squared separation along simultaneous linear Euler segments."""
    delta = end - start
    fraction = np.clip(-np.einsum('...i,...i->...', start, delta) /
                       np.maximum(squared_norm(delta), 1.e-30), 0.0, 1.0)
    return squared_norm(start + fraction[..., None] * delta)


def max_gap(relative):
    if len(relative) < 2:
        return TAU
    bearings = np.sort(np.arctan2(relative[:, 1], relative[:, 0]))
    return float(max(np.max(np.diff(bearings)), TAU + bearings[0] - bearings[-1]))


def interior_roots(a, b, c):
    """Real roots of a quadratic strictly inside one integration segment."""
    if abs(a) < 1.e-13:
        roots = [] if abs(b) < 1.e-13 else [-c / b]
    else:
        discriminant = b * b - 4.0 * a * c
        if discriminant < 0.0:
            return []
        q = -0.5 * (b + np.copysign(np.sqrt(discriminant), b))
        roots = [-b / (2 * a)] if q == 0.0 else [q / a, c / q]
    return [float(root) for root in roots if 0.0 < root < 1.0]


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


class World:
    """Stateful simulation; time is measured in seconds, distance in meters.

    state[:,3:] contains body-frame through-water surge, sway, and yaw rate.
    ``ground_velocity`` includes the held earth-frame current disturbance.
    Hull state survives every membership change. No external target tracks or
    boat command transport are part of this environment.
    """

    dt = SUBSTEP * SUBSTEPS

    def __init__(self, n_usv, n_targets, seed, agility=1.0, horizon=180.0,
                 r_min=10.0, r_max=16.0, phi_gap_max=2.65, r_safe=5.0,
                 T_hold=3.0, current_scale=1.0, rho_target=22.0):
        if (int(n_usv) != n_usv or int(n_targets) != n_targets or
                not 3 <= n_usv <= 12 or n_targets < 1 or (n_targets == 1 and n_usv > 6)):
            raise ValueError('use 3–12 boats and at least one buoy; single-buoy coalitions have at most 6 boats')
        if not np.isfinite([agility, horizon, r_min, r_max, phi_gap_max, r_safe,
                            T_hold, current_scale]).all():
            raise ValueError('world parameters must be finite')
        if not (0 < r_safe < r_min < r_max and 0 < phi_gap_max < TAU and
                T_hold > 0 and horizon > 0 and agility >= 0 and current_scale >= 0):
            raise ValueError('invalid ring, time, drift, or separation parameter')
        self.n_usv, self.n_targets = int(n_usv), int(n_targets)
        self.seed, self.agility, self.horizon = int(seed), float(agility), float(horizon)
        self.r_min, self.r_max = float(r_min), float(r_max)
        self.radius = 0.5 * (self.r_min + self.r_max)
        self.phi_gap_max, self.r_safe, self.T_hold = float(phi_gap_max), float(r_safe), float(T_hold)
        self.rho_target = float(rho_target)
        if self.rho_target <= self.r_safe:
            raise ValueError("rho_target must exceed r_safe")
        self.current_scale = float(current_scale)
        self.rng = np.random.default_rng(self.seed)
        self.time, self.reason, self.done = 0.0, 'running', False
        self.state = np.zeros((self.n_usv, 6), np.float64)
        self._current = np.zeros((self.n_usv, 3), np.float64)
        self._current_tick = -1
        self.physics_steps = 0
        self.last_thrust = np.zeros((self.n_usv, 2), np.float64)
        self.assignments = np.full(self.n_usv, -1, dtype=np.int64)
        self.confirmed = np.zeros(self.n_targets, bool)
        self.hold = np.zeros(self.n_targets)
        self.completion_times = np.full(self.n_targets, np.nan)
        self.valid_counts = np.zeros(self.n_targets, dtype=int)
        self.gaps = np.full(self.n_targets, TAU)
        self._crews = [np.array([], dtype=int) for _ in range(self.n_targets)]
        self._pairs = np.triu_indices(self.n_usv, 1)
        self._cached_obs = None
        self._make_obs_targets()
        self._launch_usvs()
        self.min_usv_distance, self.min_target_distance = np.inf, np.inf
        self._safety_distances(self.state[:, :2], self.target_pos)
        if self.n_targets == 1:
            self.set_assignments(np.zeros(self.n_usv, np.int64))

    def _make_obs_targets(self):
        cols = int(np.ceil(np.sqrt(self.n_targets)))
        indices = np.arange(self.n_targets)
        grid = np.column_stack((indices % cols, indices // cols)).astype(float)
        grid -= grid.mean(axis=0)
        rotation = self.rng.uniform(-np.pi, np.pi)
        c, s = np.cos(rotation), np.sin(rotation)
        grid = grid @ np.array([[c, s], [-s, c]])
        spacing = 4.2 * self.radius
        self.target_pos = spacing * grid + self.rng.uniform(-1, 1, (self.n_targets, 2))
        self._mean_flow = self.rng.uniform(0.24, 0.35) * unit_vectors(self.rng.uniform(-np.pi, np.pi))
        self._tide_phase = self.rng.uniform(-np.pi, np.pi, (2, self.n_targets))
        self.target_vel = self._drift(0.0)

    def _drift(self, time):
        """Intrinsic cruise/drift tendency; this alone is NOT target motion."""
        return self.agility * (self._mean_flow + 0.095 * unit_vectors(0.037 * time + self._tide_phase[0]) +
                               0.058 * unit_vectors(-0.061 * time + self._tide_phase[1]))

    def _advance_obs_targets(self, h):
        # C1 compact-support APF: potential grad is zero at rho_target.
        # Each target reacts to ALL boats, regardless of assignment/completion.
        rel = self.target_pos[:, None, :] - self.state[None, :, :2]
        d = np.linalg.norm(rel, axis=2)
        q = np.maximum(1.0 - d / self.rho_target, 0.0)
        repulsion = np.sum((q*q)[..., None] * rel / np.maximum(d[..., None], 1.e-6), axis=1)
        repulsion /= np.maximum(1.0, np.linalg.norm(repulsion, axis=1))[:, None]
        desired = self._drift(self.time) + 1.4 * self.agility * repulsion
        vmax = 1.65 * self.agility
        desired *= np.minimum(1., vmax / np.maximum(np.linalg.norm(desired, axis=1), 1.e-9))[:, None]
        acceleration = (desired - self.target_vel) / 1.8
        amax = 0.7 * self.agility
        acceleration *= np.minimum(1., amax / np.maximum(np.linalg.norm(acceleration, axis=1), 1.e-9))[:, None]
        self.target_pos += h * self.target_vel
        self.target_vel += h * acceleration

    def _angular_errors(self):
        """Instantaneous neighbor-gap balance, without assigned ring slots."""
        error = np.zeros(self.n_usv)
        for j, ids in enumerate(self._crews):
            if len(ids) < 2:
                continue
            rel = self.state[ids, :2] - self.target_pos[j]
            angles = np.arctan2(rel[:, 1], rel[:, 0])
            order = np.argsort(angles)
            sorted_angles = angles[order]
            gaps = np.diff(np.r_[sorted_angles, sorted_angles[0] + TAU])
            error[ids[order]] = 0.5 * (gaps - np.roll(gaps, 1))
        return error

    def _launch_usvs(self):
        n_groups = min(self.n_targets, self.n_usv // 3)
        launch_buoys = self.rng.permutation(self.n_targets)[:n_groups]
        groups = np.array_split(np.arange(self.n_usv), n_groups)
        for _ in range(100):
            for ids, buoy in zip(groups, launch_buoys):
                phase = self.rng.uniform(-np.pi, np.pi)
                spread = self.rng.uniform(0.80, 1.18) * np.pi if self.rng.random() < 0.5 else TAU * (len(ids) - 1) / len(ids)
                angles = phase + np.linspace(-spread / 2, spread / 2, len(ids)) + self.rng.uniform(-0.10, 0.10, len(ids))
                radius = self.r_max + self.rng.uniform(3, 8, len(ids))
                self.state[ids, :2] = self.target_pos[buoy] + radius[:, None] * unit_vectors(angles)
                self.state[ids, 2] = (angles + np.pi + self.rng.uniform(-0.95, 0.95, len(ids))) % TAU
            p = self.state[:, :2]
            if (np.min(squared_norm(p[self._pairs[0]] - p[self._pairs[1]])) > (self.r_safe + 1.)**2 and
                    np.min(squared_norm(p[:, None, :] - self.target_pos)) > (self.r_safe + 2.)**2):
                return
        raise ValueError('could not place the fleet safely for these dimensions')

    @property
    def ground_velocity(self):
        return over_ground(self.state, self._current)

    @property
    def ring_confirmed(self):
        return self.confirmed

    def set_assignments(self, assignments):
        proposed = np.asarray(assignments)
        if proposed.shape != (self.n_usv,) or proposed.dtype.kind not in 'iu':
            raise ValueError('assignments must be a length-N integer array')
        if self.done or np.any((proposed < -1) | (proposed >= self.n_targets)):
            raise ValueError('cannot assign an invalid target or a terminated mission')
        if np.array_equal(proposed, self.assignments):
            return
        if np.any((self.assignments >= 0) & (proposed != self.assignments)):
            raise ValueError('committed boats are released only when the observation task finishes')
        sizes = np.bincount(proposed[proposed >= 0], minlength=self.n_targets)
        if np.any((sizes > 0) & ((sizes < 3) | (sizes > 6) | self.confirmed)):
            raise ValueError('active observation tasks require an unconfirmed observation target and 3–6 boats')
        for j in range(self.n_targets):
            self._crews[j] = np.flatnonzero(proposed == j)
        self.assignments[:] = proposed
        self._cached_obs = None
        self._refresh_metrics()

    def _refresh_metrics(self):
        for j, ids in enumerate(self._crews):
            if self.confirmed[j]:
                continue
            rel = self.state[ids, :2] - self.target_pos[j]
            radius_sq = squared_norm(rel)
            valid = (self.r_min**2 <= radius_sq) & (radius_sq <= self.r_max**2)
            self.valid_counts[j] = int(np.sum(valid))
            self.gaps[j] = max_gap(rel[valid])
            if self.valid_counts[j] < 3 or self.gaps[j] > self.phi_gap_max:
                self.hold[j] = 0.0

    def _safety_distances(self, old_boats, old_buoys):
        current = self.state[:, :2]
        left, right = self._pairs
        boat_sq = swept_distance_sq(old_boats[left] - old_boats[right], current[left] - current[right])
        buoy_sq = swept_distance_sq(old_boats[:, None, :] - old_buoys,
                                    current[:, None, :] - self.target_pos)
        min_boat, min_buoy = np.min(boat_sq), np.min(buoy_sq)
        self.min_usv_distance = min(self.min_usv_distance, float(np.sqrt(min_boat)))
        self.min_target_distance = min(self.min_target_distance, float(np.sqrt(min_buoy)))
        collision = min(min_boat, min_buoy) <= self.r_safe**2
        return collision

    def observation(self):
        if self._cached_obs is not None:
            return self._cached_obs
        n, pos, yaw = self.n_usv, self.state[:, :2], self.state[:, 2]
        vel = self.ground_velocity
        active = self.assignments >= 0
        tid = np.maximum(self.assignments, 0)
        relative = pos[:, None, :] - self.target_pos
        ranges = np.sqrt(squared_norm(relative))
        from_buoy = relative[np.arange(n), tid]
        distance = ranges[np.arange(n), tid]
        normal = from_buoy / np.maximum(distance[:, None], 1.e-9)
        tangent = np.column_stack((-normal[:, 1], normal[:, 0]))
        phase_error = self._angular_errors()
        guide = (1.7 * (self.radius - distance)[:, None] * normal +
                 1.25 * self.radius * np.clip(phase_error, -1.35, 1.35)[:, None] * tangent)
        guide *= np.minimum(1.0, 24.0 / np.maximum(np.linalg.norm(guide, axis=1), 1.e-9))[:, None]
        guide += 2.0 * self.target_vel[tid]

        # Original Boids inverse-square separation (15 m range); clearance = r_safe+0.5 m, velocity
        # alignment and centroid cohesion. Separation covers outside crews
        # and idle boats as well. Alignment/cohesion use this crew only.
        delta = pos[:, None, :] - pos
        sep_distance = np.sqrt(squared_norm(delta))
        np.fill_diagonal(sep_distance, np.inf)
        coefficient = (sep_distance < 15.0) / np.maximum(sep_distance - (self.r_safe + 0.5), 0.01)**2
        separation = np.einsum('ij,ijd->id', coefficient, delta)
        alignment, cohesion = np.zeros_like(pos), np.zeros_like(pos)
        neighbors = np.zeros((n, 5, NEIGHBOR_DIM), dtype=np.float32)
        mask = np.zeros((n, 5), dtype=bool)
        crew_sizes = np.zeros(n)
        for ids in self._crews:
            count = len(ids)
            if not count:
                continue
            alignment[ids] = vel[ids].mean(axis=0)
            cohesion[ids] = pos[ids].mean(axis=0) - pos[ids]
            crew_sizes[ids] = count
            others = np.broadcast_to(ids, (count, count))[~np.eye(count, dtype=bool)].reshape(count, count - 1)
            neighbor_xy = pos[others] - pos[ids, None, :]
            neighbor_vel = vel[others] - vel[ids, None, :]
            relative_heading = yaw[others] - yaw[ids, None]
            neighbors[ids, :count - 1, :2] = body_components(neighbor_xy, yaw[ids, None]) / self.radius
            neighbors[ids, :count - 1, 2:4] = body_components(neighbor_vel, yaw[ids, None]) / 3.0
            neighbors[ids, :count - 1, 4] = np.sin(relative_heading)
            neighbors[ids, :count - 1, 5] = np.cos(relative_heading)
            neighbors[ids, :count - 1, 6] = np.linalg.norm(neighbor_xy, axis=2) / self.radius
            mask[ids, :count - 1] = True

        # Target clearance includes completed observation targets.
        clearance = 2.2 * np.maximum(self.r_min + 0.5 - ranges, 0.0)**1.5 / np.maximum(ranges, 1.e-9)
        buoy_clearance = np.einsum('ij,ijd->id', clearance, relative)
        force = 0.5 * guide + 10.0 * separation + 0.1 * alignment + 0.1 * cohesion + buoy_clearance
        steer = body_components(force, yaw)
        heading_error = np.arctan2(steer[:, 1], steer[:, 0])
        # Course-to-differential-thrust retains the source 0.75*yaw-error
        # channel. Speed and yaw damping allow holding a moving moving observation ring.
        demand = np.minimum(2.55, 0.36 * np.linalg.norm(steer, axis=1)) * np.maximum(np.cos(heading_error), 0.)
        forward = (100.0 * demand + 150.0 * demand**2 + 540.0 * (demand - self.state[:, 3])) / 2000.
        turn = 0.75 * heading_error - 0.42 * self.state[:, 5]
        thrust = 1000.0 * np.column_stack((forward + turn, forward - turn))
        # Idle control remains inside the shared learned Actor/Boids fusion.
        # The idle Boids branch supplies damping plus global repulsion.
        idle = ~active
        idle_force = 10.0 * separation + buoy_clearance
        idle_steer = body_components(idle_force, yaw)
        idle_brake = braking_thrust(self.state)
        idle_brake[:, 0] += 130.0 * idle_steer[:, 0] + 160.0 * idle_steer[:, 1]
        idle_brake[:, 1] += 130.0 * idle_steer[:, 0] - 160.0 * idle_steer[:, 1]
        thrust[idle] = idle_brake[idle]
        boids = to_action(thrust).astype(np.float32)

        ego = np.zeros((n, EGO_DIM))
        ego[:, 0] = (distance - self.radius) / self.radius
        ego[:, 1:3] = body_components(-normal, yaw)
        ego[:, 3:5] = body_components(self.target_vel[tid], yaw) / 3.0
        ego[:, 5:8] = self.state[:, 3:] / (3.0, 3.0, 1.0)
        ego[:, 8] = np.abs(phase_error) / np.pi
        ego[:, 9:11] = body_components(phase_error[:, None] * tangent, yaw)
        ego[:, 11] = self.gaps[tid] / TAU
        ego[:, 12] = self.valid_counts[tid] / 6.
        ego[:, 13] = self.hold[tid] / self.T_hold
        ego[:, 14] = active
        ego[:, 15] = sep_distance.min(axis=1) / self.radius
        ego[:, 16] = ranges.min(axis=1) / self.radius
        ego[:, 17] = crew_sizes / 6.
        ego[:, 18] = max(0., 1.0 - self.time / self.horizon)
        ego[:, 19:21] = body_components(separation, yaw)
        ego[:, 21:23] = body_components(alignment, yaw) / 3.0
        ego[:, 23:25] = body_components(cohesion, yaw) / self.radius
        ego[:, 25:27] = body_components(guide, yaw) / self.radius
        ego[~active, :5] = 0.
        ego[~active, 8:15] = 0.
        ego[~active, 21:27] = 0.
        self._cached_obs = {'ego': np.clip(ego, -8., 8.).astype(np.float32),
                            'neighbors': neighbors, 'mask': mask, 'boids': boids}
        return self._cached_obs

    def _threshold_times(self, start, finish):
        """Partition an Euler interval at annulus and angular-gap crossings.

        Linear relative motion gives a quadratic for each radial boundary and
        for cross(R_phi p_i, p_j) = 0. This superset includes all occasions at
        which the Boolean coverage rule can change; extra cuts are harmless.
        """
        delta = finish - start
        cuts = [0.0, 1.0]
        c, s = np.cos(self.phi_gap_max), np.sin(self.phi_gap_max)
        rotation = np.array([[c, s], [-s, c]])
        rotated_start, rotated_delta = start @ rotation, delta @ rotation
        for i in range(len(start)):
            a = delta[i] @ delta[i]
            b = 2.0 * (start[i] @ delta[i])
            for radius in (self.r_min, self.r_max):
                cuts += interior_roots(a, b, start[i] @ start[i] - radius**2)
            for j in range(len(start)):
                if i != j:
                    cuts += interior_roots(cross(rotated_delta[i], delta[j]),
                                           cross(rotated_start[i], delta[j]) + cross(rotated_delta[i], start[j]),
                                           cross(rotated_start[i], start[j]))
        return np.unique(cuts)

    def _update_hold(self, j, start, finish, h):
        lo, hi = self.r_min**2, self.r_max**2
        at_end = squared_norm(finish)
        valid = (lo <= at_end) & (at_end <= hi)
        count = int(np.count_nonzero(valid))
        self.valid_counts[j] = count
        self.gaps[j] = max_gap(finish[valid])
        if count < 3 or self.gaps[j] > self.phi_gap_max:
            self.hold[j] = 0.0
            return
        smallest = swept_distance_sq(start, finish)
        largest = np.maximum(squared_norm(start), at_end)
        throughout = (smallest >= lo) & (largest <= hi)
        # Certify the whole segment when its continuous members already cover
        # the circle even after the largest possible angular displacement.
        if np.count_nonzero(throughout) >= 3:
            gap = self.gaps[j] if np.array_equal(throughout, valid) else max_gap(finish[throughout])
            bound = 2.0 * np.max(np.linalg.norm((finish - start)[throughout], axis=1)) / self.r_min
            if gap + bound <= self.phi_gap_max:
                self.hold[j] = min(self.T_hold, self.hold[j] + h)
                return
        cuts = self._threshold_times(start, finish)
        for a, b in zip(cuts[:-1], cuts[1:]):
            mid = start + (0.5 * (a + b)) * (finish - start)
            radius_sq = squared_norm(mid)
            member = (lo <= radius_sq) & (radius_sq <= hi)
            if np.count_nonzero(member) >= 3 and max_gap(mid[member]) <= self.phi_gap_max:
                self.hold[j] = min(self.T_hold, self.hold[j] + (b - a) * h)
            else:
                self.hold[j] = 0.0

    def _potential(self):
        tid = np.maximum(self.assignments, 0)
        ranges = np.linalg.norm(self.state[:, :2] - self.target_pos[tid], axis=1)
        angular_error = np.abs(self._angular_errors())
        team_size = np.maximum(1, np.bincount(self.assignments[self.assignments >= 0], minlength=self.n_targets))
        coverage = 1.0 - self.gaps[tid] / TAU
        radial_error = np.abs(ranges - self.radius) / self.radius
        potential = (-0.65 * radial_error - 0.55 * angular_error / np.pi + 0.95 * coverage +
                     0.45 * self.valid_counts[tid] / team_size[tid] + 0.85 * self.hold[tid] / self.T_hold)
        idle_potential = -0.35 * np.linalg.norm(self.state[:, 3:5], axis=1) - 0.10 * np.abs(self.state[:, 5])
        return np.where(self.assignments >= 0, potential, idle_potential)

    def _substep_length(self, stop_time):
        next_grid = (int(np.floor((self.time + 1.e-10) / SUBSTEP)) + 1) * SUBSTEP
        return min(stop_time, next_grid) - self.time

    def _physics(self, thrust, h):
        old_boats, old_buoys = self.state[:, :2].copy(), self.target_pos.copy()
        # Random forcing uses the physical clock. Two schedulers on the same
        # seed see identical currents at equal times even if their events split
        # a nominal policy interval differently.
        tick = int(np.floor((self.time + 1.e-10) / self.dt))
        if tick != self._current_tick:
            self._current[:] = self.rng.normal(size=self._current.shape) * (0.2, 0.2, 0.02) * self.current_scale
            self._current_tick = tick
        self._advance_obs_targets(h)
        advance_hulls(self.state, thrust, self._current, h)
        self.time = min(self.horizon, self.time + h)
        self.physics_steps += 1
        collides = self._safety_distances(old_boats, old_buoys)
        return old_boats, old_buoys, collides

    def step(self, action, max_dt=None):
        """Apply normalized final twin thrusts. Return a per-boat reward.

        The nominal interval is 0.2 s. A scheduler may shorten it to the next
        inspection via ``max_dt``. A newly confirmed round ends this call at
        its integration boundary. The scheduler reads the resulting clock.
        """
        if self.done:
            raise RuntimeError('this simulation has ended')
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (self.n_usv, 2) or not np.isfinite(action).all():
            raise ValueError('expected finite N x 2 normalized thrust commands')
        if max_dt is not None and (not np.isfinite(max_dt) or max_dt <= 1.e-10):
            raise ValueError('max_dt must be positive and above 1e-10 seconds')
        interval = self.dt if max_dt is None else min(self.dt, max_dt)
        stop_time = min(self.horizon, self.time + interval)
        active = self.assignments >= 0
        original_assignments = self.assignments.copy()
        before, start_time = self._potential(), self.time
        self.last_thrust = to_thrust(action)
        finished = []
        while stop_time - self.time > 1.e-11:
            h = self._substep_length(stop_time)
            old_boats, old_buoys, collision = self._physics(self.last_thrust, h)
            if collision:
                self._refresh_metrics()
                self.hold[~self.confirmed] = 0.0
                self.reason = 'collision'
                break
            for j, ids in enumerate(self._crews):
                if len(ids):
                    self._update_hold(j, old_boats[ids] - old_buoys[j], self.state[ids, :2] - self.target_pos[j], h)
                    if self.hold[j] >= self.T_hold - 1.e-10:
                        self.hold[j], self.confirmed[j], self.completion_times[j] = self.T_hold, True, self.time
                        finished.append(j)
            if self.confirmed.all():
                self.reason = 'success'
            elif self.time >= self.horizon - 1.e-10:
                self.time, self.reason = self.horizon, 'timeout'
            if finished or self.reason != 'running':
                break
        self.done = self.reason != 'running'
        reward = 3.0 * (self._potential() - before) - active * (0.012 * (self.time - start_time))
        reward[~active] -= 0.015 * np.linalg.norm(self.state[~active, 3:5], axis=1) * (self.time - start_time)
        for j in finished:
            ids = self._crews[j]
            reward[ids] += 8.0
            self.assignments[ids] = -1
            self._crews[j] = np.array([], dtype=int)
        if self.reason == 'collision':
            reward -= 25.0
        elif self.reason == 'timeout':
            reward[(original_assignments >= 0) & (self.assignments >= 0)] -= 3.0
        self._cached_obs = None
        return reward.astype(np.float32)
