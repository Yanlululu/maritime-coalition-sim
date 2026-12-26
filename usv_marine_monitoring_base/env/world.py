"""One authoritative continuous physical clock for control and scheduling."""
from __future__ import annotations
import copy
import numpy as np
from .dynamics import advance_hulls, earth_velocity, hull_midpoint, to_thrust, wrap
from .geometry import coverage, advance_hold, swept_distance_sq, TAU
from .safety import SafetyFilter
from .targets import advance_targets

COURSE_FRAME = "crew-formation-course-clockwise-v1"
MOTION_FRAME = "target-motion-front-clockwise-v1"

DEFAULT_CONFIG = dict(dt_sim=.05, dt_control=.2, dt_config=1., scheduling_period=12.,
                      horizon=420., radius=16., r_min=13., r_max=19., r_safe=5.,
                      phi_gap_max=np.deg2rad(160.), T_hold=8., L_agi=1.,
                      safety_enabled=True, safety_prediction_horizon=.5, p_min=.8, epsilon_p=.01)
TERMINAL_REASONS = ('safe_success', 'intra_collision', 'inter_collision', 'target_collision', 'timeout')


class World:
    def __init__(self, scene: dict, config: dict | None = None):
        self.scene = copy.deepcopy(scene)
        self.config = {**DEFAULT_CONFIG, **scene.get('config', {}), **(config or {})}
        self.config['scheduler_period'] = self.config['scheduling_period']
        from .thesis import check_batch
        check_batch(scene, self.config)
        if self.config.get("role_frame", MOTION_FRAME) not in (MOTION_FRAME, COURSE_FRAME):
            raise ValueError("Unknown role frame")
        if self.config.get("integrator", "legacy") not in ("legacy", "midpoint"):
            raise ValueError("Unknown integrator. Expected legacy or midpoint")
        self.dt_sim = float(self.config['dt_sim'])
        self.dt_control = self.dt = float(self.config['dt_control'])
        self.dt_config = float(self.config['dt_config'])
        for key in ('radius', 'r_min', 'r_max', 'r_safe', 'phi_gap_max', 'T_hold', 'horizon'):
            setattr(self, key, float(self.config[key]))
        if not 0 < self.phi_gap_max < np.pi:
            raise ValueError('Maximum angular gap must be strictly between 0 and pi')
        if not 0 < self.r_safe < self.r_min < self.radius < self.r_max:
            raise ValueError('Require 0 < safety < inner ring < reference radius < outer ring')
        if min(self.dt_sim, self.dt_control, self.dt_config, self.T_hold, self.horizon) <= 0:
            raise ValueError('All physical times must be positive')
        if self.dt_sim > self.dt_control or self.dt_control > self.dt_config:
            raise ValueError('Require dt_sim <= dt_control <= dt_config')
        self.n_usv, self.n_targets = int(scene['n_usv']), int(scene['n_targets'])
        self.state = np.array(scene['usv_state'], dtype=np.float64)
        self.target_pos = np.array(scene['target_pos'], dtype=np.float64)
        self.target_vel = np.array(scene['target_velocity'], dtype=np.float64)
        self.target_heading = np.array(scene['target_heading'], dtype=np.float64)
        self.initial_target_heading = self.target_heading.copy()
        self.target_specs = copy.deepcopy(scene['targets'])
        if scene.get('design', {}).get('generator_version', 1) >= 2:
            from .targets import validate_target_parameters
            for j, spec in enumerate(self.target_specs):
                validate_target_parameters(spec)
                if spec['id'] != j:
                    raise ValueError('Target identifier must match its array index')
        self.current = np.array(scene.get('current', [0., 0.]), dtype=np.float64)
        if self.state.shape != (self.n_usv, 6) or self.target_pos.shape != (self.n_targets, 2):
            raise ValueError('Malformed physical scene dimensions')
        if self.target_vel.shape != self.target_pos.shape or self.target_heading.shape != (self.n_targets,):
            raise ValueError('Malformed target state')
        if len(self.target_specs) != self.n_targets or self.current.shape != (2,):
            raise ValueError('Malformed target specifications or current')
        if not all(np.isfinite(x).all() for x in (self.state, self.target_pos, self.target_vel, self.target_heading, self.current)):
            raise ValueError('Nonfinite initial physical state')
        self.rng = np.random.default_rng(int(scene.get('seed', 0)))
        self.assignments = np.array(scene.get('initial_assignments', [0] * self.n_usv if self.n_targets == 1 else [-1] * self.n_usv), dtype=int)
        if self.assignments.shape != (self.n_usv,) or np.any((self.assignments < -1) | (self.assignments >= self.n_targets)):
            raise ValueError('Invalid initial assignments')
        self._crews = [np.flatnonzero(self.assignments == j) for j in range(self.n_targets)]
        if any(len(ids) not in (0, 3, 4, 5, 6) for ids in self._crews):
            raise ValueError('Initial coalition size must be 3..6')
        self.time = 0.
        self.done, self.reason = False, 'running'
        self.confirmed = np.zeros(self.n_targets, bool)
        self.hold = np.zeros(self.n_targets)
        self.gaps = np.full(self.n_targets, TAU)
        self.valid_counts = np.zeros(self.n_targets, int)
        self.hold_resets = np.zeros(self.n_targets, int)
        self.completion_times = np.full(self.n_targets, np.nan)
        self.started_at = np.array([0. if len(ids) else np.nan for ids in self._crews])
        self.status = np.full(self.n_usv, 'IDLE', dtype='<U12')
        self.status_since = np.zeros(self.n_usv)
        self.release_time = np.full(self.n_usv, -1.)
        self.reinforcing = np.zeros(self.n_usv, bool)
        self.idle_anchors = self.state[:, :2].copy()
        self.lifecycle = []
        self.dispatch_log = []
        self.coalition_configs = {}
        for j, ids in enumerate(self._crews):
            if len(ids):
                self._initialize_config(j)
                for i in ids:
                    self._set_status(int(i), 'APPROACHING')
        self.physics_steps = 0
        self.control_steps = 0
        self.last_action = np.full((self.n_usv, 2), -1. / 3.)
        self.last_raw_action = self.last_action.copy()
        self.last_thrust = to_thrust(self.last_action)
        self.last_completed = []
        self.last_collision = None
        self.minimum_separation = np.inf
        self.safety_filter = SafetyFilter(self.config)
        if self.config.get("role_frame") == COURSE_FRAME:
            self.measured_acceleration = np.zeros_like(self.target_vel)
        self._cached_obs = None
        self._refresh_metrics()
        if self._collision(self.state[:, :2], self.target_pos) is not None:
            raise ValueError('Initial scene violates global safety distance')

    def _set_status(self, i, value):
        previous = str(self.status[i])
        if previous != value:
            self.status[i], self.status_since[i] = value, self.time
            self.lifecycle.append(dict(time=float(self.time), usv_id=int(i), previous=previous, status=value,
                                       target_id=int(self.assignments[i])))

    def _initialize_config(self, j):
        ids = self._crews[j]
        relative = self.state[ids, :2] - self.target_pos[j]
        angles = np.arctan2(relative[:, 1], relative[:, 0])
        pi = np.empty(len(ids), int)
        phase = self.target_reference_heading(j)
        clockwise = np.mod(phase - angles, TAU)
        order = np.argsort(clockwise, kind='stable')
        # Anchor the front role to the locally nearest bearing on either side
        # of zero; wrapping across zero must not rotate all role assignments.
        front = int(np.argmin(np.abs(wrap(angles-phase))))
        order = np.roll(order, -int(np.flatnonzero(order == front)[0]))
        pi[order] = np.arange(len(ids))
        old = self.coalition_configs.get(j, {})
        self.coalition_configs[j] = dict(pi=pi.tolist(), lambdas=None, phase=phase,
                                          updated_at=float(self.time), frozen=False)
        if old.get('lambdas') is not None and len(old['lambdas']) == len(ids):
            self.coalition_configs[j]['lambdas'] = old['lambdas']

    def reference_heading(self, j):
        # Optional translating polygon. Re-anchor only when the crew changes.
        # The sensor reading target_reference_heading() always remains live.
        if self.config.get("role_frame") == COURSE_FRAME and len(self._crews[j]):
            return self.coalition_configs[j]["phase"]
        return self.target_reference_heading(j)

    def reference_slots(self, target_id=0):
        j = int(target_id)
        m = len(self._crews[j])
        if not m:
            return np.empty((0, 2))
        phase = self.reference_heading(j)
        angles = phase - TAU * np.arange(m) / m
        return self.target_pos[j] + self.radius * np.column_stack((np.cos(angles), np.sin(angles)))

    @property
    def active_target_ids(self):
        """Confirmed target history remains auditable, but ceases to be objects."""
        return np.flatnonzero(~self.confirmed)

    def target_reference_heading(self, target_id):
        velocity = self.target_vel[int(target_id)]
        return (float(np.arctan2(velocity[1], velocity[0])) if np.linalg.norm(velocity) > 1e-8
                else float(self.target_heading[int(target_id)]))

    def role_mapping(self, target_id=0):
        j = int(target_id)
        ids = self._crews[j]
        pi = np.asarray(self.coalition_configs[j]['pi'], dtype=int)
        inverse = np.argsort(pi)
        values = self.coalition_configs[j].get('lambdas')
        return dict(target_id=j, member_ids=ids.tolist(), pi=pi.tolist(),
                    role_to_member_index=inverse.tolist(), role_to_member_id=ids[inverse].tolist(),
                    reference_heading=self.reference_heading(j),
                    role_frame=self.config.get("role_frame", MOTION_FRAME),
                    lambdas_member=values,
                    lambdas_role=None if values is None else np.asarray(values)[inverse].tolist())

    def references(self, target_id=0):
        j = int(target_id)
        return self.reference_slots(j)[self.coalition_configs[j]['pi']]

    def set_coalition_config(self, pi, lambdas, target_id=0):
        j = int(target_id)
        if j < 0 or j >= self.n_targets or not len(self._crews[j]):
            raise ValueError('Configuration requires an active coalition')
        m = len(self._crews[j])
        permutation = np.asarray(pi)
        if permutation.shape != (m,) or not np.issubdtype(permutation.dtype, np.integer) or sorted(permutation.tolist()) != list(range(m)):
            raise ValueError('pi must be an integer bijection over m reference slots')
        if lambdas is not None:
            value = np.asarray(lambdas, float)
            if value.shape != (m,) or not np.isfinite(value).all() or np.any((value < 0) | (value > 1)):
                raise ValueError('lambdas must be m finite values in [0,1]')
            lambdas = value.tolist()
        self.coalition_configs[j].update(pi=permutation.tolist(), lambdas=lambdas, updated_at=float(self.time))
        self._cached_obs = None

    def boat_velocities(self):
        return earth_velocity(self.state, self.current)

    def observation(self, mode='fusion'):
        from control.features import observe
        return observe(self, mode=mode)

    def _refresh_metrics(self):
        for j, ids in enumerate(self._crews):
            if self.confirmed[j]:
                continue
            relative = self.state[ids, :2] - self.target_pos[j]
            _, effective, gap = coverage(relative, self.r_min, self.r_max, self.phi_gap_max)
            self.valid_counts[j], self.gaps[j] = int(effective.sum()), gap
            for i, engaged in zip(ids, effective):
                self._set_status(int(i), 'ENGAGED' if engaged else 'APPROACHING')
                if engaged:
                    self.reinforcing[i] = False

    def _collision(self, old_boats, old_targets):
        ii, jj = np.triu_indices(self.n_usv, 1)
        distances = swept_distance_sq(old_boats[ii] - old_boats[jj], self.state[ii, :2] - self.state[jj, :2])
        target_distances = swept_distance_sq(old_boats[:, None] - old_targets[None],
                                            self.state[:, None, :2] - self.target_pos[None])
        target_distances[:, self.confirmed] = np.inf
        self.minimum_separation = min(self.minimum_separation,
                                      float(np.sqrt(distances.min())) if len(distances) else np.inf,
                                      float(np.sqrt(target_distances.min())))
        # Equality is safe by specification. A deterministic priority resolves
        # simultaneous failures, so outcomes are exhaustive and exclusive.
        candidates = []
        for k in np.flatnonzero(distances < self.r_safe ** 2 - 1.e-12):
            i, j = int(ii[k]), int(jj[k])
            reason = 'intra_collision' if self.assignments[i] >= 0 and self.assignments[i] == self.assignments[j] else 'inter_collision'
            candidates.append((reason, i, j, float(np.sqrt(distances[k]))))
        for i, j in np.argwhere(target_distances < self.r_safe ** 2 - 1.e-12):
            candidates.append(('target_collision', int(i), int(j), float(np.sqrt(target_distances[i, j]))))
        if not candidates:
            return None
        # Minimum separation, then reason/id gives a stable exclusive class.
        candidates.sort(key=lambda x: (x[3], x[0], x[1], x[2]))
        reason, first, second, distance = candidates[0]
        self.last_collision = dict(time=float(self.time), reason=reason, first=first, second=second,
                                   distance=distance, simultaneous_count=len(candidates))
        return reason

    def _potential(self):
        value = np.zeros(self.n_usv)
        for j, ids in enumerate(self._crews):
            if not len(ids):
                continue
            ranges = np.linalg.norm(self.state[ids, :2] - self.target_pos[j], axis=1)
            # Common task-geometric reward for both policies. A pure SAC has
            # no assigned-slot observations, so hidden slot tracking would
            # otherwise create an unfair partially observed reward target.
            value[ids] = (-.8 * np.abs(ranges - self.radius) / self.radius +
                          1.2 * (1 - self.gaps[j] / TAU) + .6 * self.valid_counts[j] / len(ids) +
                          1.5 * self.hold[j] / self.T_hold)
        return value

    def step(self, action, max_dt=None):
        if self.done:
            raise RuntimeError('Episode already terminated')
        raw = np.asarray(action, dtype=np.float64)
        if raw.shape != (self.n_usv, 2) or not np.isfinite(raw).all():
            raise ValueError('Expected finite Nx2 normalized thrust actions')
        interval = self.dt_control if max_dt is None else min(self.dt_control, float(max_dt))
        if interval <= 1.e-11:
            raise ValueError('Positive integration interval required')
        before, start = self._potential(), self.time
        midpoint = self.config.get("integrator", "legacy") == "midpoint"
        course_frame = self.config.get("role_frame") == COURSE_FRAME
        if course_frame:
            previous_velocity = self.target_vel.copy()
        original = self.assignments.copy()
        self.last_raw_action = np.clip(raw, -1., 1.)
        self.last_action = self.safety_filter.apply(self, raw)
        self.last_thrust = to_thrust(self.last_action)
        # A task deadline is a physical integration boundary, including for
        # pending tasks. Never allow a late hold confirmation to escape timeout
        # merely because the episode horizon belongs to a different task.
        deadline = min((float(self.target_specs[j].get('deadline', self.horizon))
                        for j in self.active_target_ids), default=self.horizon)
        stop = min(self.horizon, deadline, self.time + interval)
        self.last_completed = []
        if stop <= self.time + 1.e-11:
            self.reason = 'timeout'
        while self.time < stop - 1.e-11:
            next_grid = (int(np.floor((self.time + 1.e-10) / self.dt_sim)) + 1) * self.dt_sim
            h = min(stop, next_grid) - self.time
            old_boats, old_targets = self.state[:, :2].copy(), self.target_pos.copy()
            if midpoint:
                # A hold could first mature between grid points. End this
                # segment there, then let the usual collision and swept-hold
                # tests decide. A reset alone never starts a new control step.
                for j, ids in enumerate(self._crews):
                    if len(ids) and not self.confirmed[j]:
                        left = self.T_hold - self.hold[j]
                        if 0. < left < h - 1.e-11:
                            h = float(left)
                stage = hull_midpoint(self.state, self.last_thrust, self.current, h)
                advance_targets(self, h, midpoint_hulls=stage)
                advance_hulls(self.state, self.last_thrust, self.current, h, midpoint=stage)
            else:
                advance_targets(self, h)
                advance_hulls(self.state, self.last_thrust, self.current, h)
            self.time += h
            self.physics_steps += 1
            collision = self._collision(old_boats, old_targets)
            if collision:
                self.hold[~self.confirmed] = 0.
                self.reason = collision
                self._refresh_metrics()
                break
            for j, ids in enumerate(self._crews):
                if not len(ids) or self.confirmed[j]:
                    continue
                self.hold[j], complete, resets = advance_hold(
                    self.hold[j], old_boats[ids] - old_targets[j], self.state[ids, :2] - self.target_pos[j],
                    h, self.r_min, self.r_max, self.phi_gap_max, self.T_hold)
                self.hold_resets[j] += resets
                if complete:
                    self.confirmed[j] = True
                    self.hold[j] = self.T_hold
                    self.completion_times[j] = self.time
                    self.last_completed.append(j)
            self._refresh_metrics()
            if self.confirmed.all():
                self.reason = 'safe_success'
            elif any(not self.confirmed[j] and self.time >= min(self.horizon, float(spec.get('deadline', self.horizon))) - 1.e-10
                     for j, spec in enumerate(self.target_specs)):
                self.reason = 'timeout'
            if self.last_completed or self.reason != 'running':
                break
        elapsed = self.time - start
        if course_frame and elapsed > 0:
            # Backward difference from two physically observed velocities.
            # Storing the filter here makes each snapshot self-contained.
            self.measured_acceleration = (.4*self.measured_acceleration +
                                          .6*(self.target_vel-previous_velocity)/elapsed)
        reward = 3. * (self._potential() - before) - .02 * elapsed * (original >= 0)
        for j in self.last_completed:
            ids = self._crews[j].copy()
            reward[ids] += 12.
            # Both transitions have the exact same physical timestamp; no
            # integration, teleportation or implicit service delay occurs.
            for i in ids:
                self.release_time[i] = self.time
                self._set_status(int(i), 'RELEASED')
                self.assignments[i] = -1
                self.reinforcing[i] = False
                self.idle_anchors[i] = self.state[i, :2]
                self._set_status(int(i), 'IDLE')
            self._crews[j] = np.array([], dtype=int)
        if self.reason.endswith('collision'):
            reward -= 50.
        elif self.reason == 'timeout':
            reward[original >= 0] -= 8.
        # Dense global near-distance cost complements terminal collision loss.
        ii, jj = np.triu_indices(self.n_usv, 1)
        distance = np.linalg.norm(self.state[ii, :2] - self.state[jj, :2], axis=1)
        near = np.maximum(0., (self.r_safe + 2. - distance) / 2.) ** 2
        np.add.at(reward, ii, -.4 * elapsed * near)
        np.add.at(reward, jj, -.4 * elapsed * near)
        self.control_steps += 1
        self.done = self.reason != 'running'
        self._cached_obs = None
        return reward.astype(np.float32)

    def global_state(self):
        velocity = self.boat_velocities()
        usvs = [dict(id=i, position=self.state[i, :2].tolist(), velocity=velocity[i].tolist(),
                     heading=float(self.state[i, 2]), body_velocity=self.state[i, 3:].tolist(),
                     status=str(self.status[i]), target_id=int(self.assignments[i]),
                     status_since=float(self.status_since[i]), release_time=float(self.release_time[i]),
                     reinforcement=bool(self.reinforcing[i])) for i in range(self.n_usv)]
        targets = []
        for j, spec in enumerate(self.target_specs):
            ids = self._crews[j]
            effective = [int(i) for i in ids if self.status[i] == 'ENGAGED']
            targets.append(dict(spec, id=j, position=self.target_pos[j].tolist(), velocity=self.target_vel[j].tolist(),
                                heading=float(self.target_heading[j]), confirmed=bool(self.confirmed[j]),
                                members=ids.tolist(), effective=effective, hold=float(self.hold[j]),
                                max_gap=float(self.gaps[j]), radius=self.radius, T_hold=self.T_hold,
                                hold_resets=int(self.hold_resets[j]),
                                started_at=None if np.isnan(self.started_at[j]) else float(self.started_at[j]),
                                completion_time=None if np.isnan(self.completion_times[j]) else float(self.completion_times[j])))
            if self.config.get("role_frame") == COURSE_FRAME:
                # Derived solely from measurements at or before the current step.
                targets[-1]["observed_acceleration"] = self.measured_acceleration[j].tolist()
                targets[-1]["initial_velocity"] = list(map(float, self.scene["target_velocity"][j]))
                targets[-1]["initial_position"] = list(map(float, self.scene["target_pos"][j]))
            if self.config.get("role_frame") == COURSE_FRAME and len(ids):
                targets[-1]["reference_heading"] = self.reference_heading(j)
                targets[-1]["role_by_id"] = dict(zip(ids.tolist(), self.coalition_configs[j]["pi"]))
        return dict(time=float(self.time), n_usv=self.n_usv, n_targets=self.n_targets, usvs=usvs, targets=targets,
                    active_target_ids=self.active_target_ids.tolist(),
                    config=copy.deepcopy(self.config), reason=self.reason, scene_id=self.scene.get('id'))

    def apply_decision(self, decision):
        from scheduling.model_core import validate_decision
        state_before = self.state.copy()
        global_before = self.global_state()
        validate_decision(global_before, decision, require_complete_plan=True)
        new = decision.new_coalitions if hasattr(decision, 'new_coalitions') else decision['new_coalitions']
        reinforcements = decision.reinforcements if hasattr(decision, 'reinforcements') else decision['reinforcements']
        def items(groups):
            for group in groups:
                if isinstance(group, dict):
                    yield int(group['target_id']), list(map(int, group['members']))
                else:
                    yield int(group.target_id), list(map(int, group.members))
        for kind, groups in (('new', new), ('reinforcement', reinforcements)):
            for j, members in items(groups):
                if kind == 'new':
                    self.started_at[j] = self.time
                for i in members:
                    self.assignments[i] = j
                    self.reinforcing[i] = kind == 'reinforcement'
                    self._set_status(i, 'APPROACHING')
                self._crews[j] = np.flatnonzero(self.assignments == j)
                self._initialize_config(j)
                self.dispatch_log.append(dict(time=float(self.time), kind=kind, target_id=j, members=members,
                                              physical_state=self.state[members].tolist()))
        self._refresh_metrics()
        self._cached_obs = None
        if not np.array_equal(state_before, self.state):
            raise AssertionError('Dispatch altered a physical vessel state')

    def save_state(self):
        """Lossless snapshot, including RNG, configuration, safety and clocks."""
        return dict(schema='foundation-world-snapshot-v1', payload=copy.deepcopy(self.__dict__))

    def restore_state(self, snapshot):
        if snapshot.get('schema') != 'foundation-world-snapshot-v1':
            raise ValueError('Unsupported snapshot format')
        self.__dict__.clear()
        self.__dict__.update(copy.deepcopy(snapshot['payload']))

    def clone(self):
        return copy.deepcopy(self)
