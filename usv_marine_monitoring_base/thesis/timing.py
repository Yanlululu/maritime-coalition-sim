"""Conditional remaining-time decoder, separate from legacy service-after-arrival.

Planning is pure: no World integration, actual release, hidden target model or
physical clock mutation occurs. Future member states are explicit approximations.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

from scheduling.base import ScheduleDecision
from scheduling.model_core import validate_decision, state_maps
from .objectives import Objective
from .protocol import PROTOCOL


class UnavailableEstimate(ValueError):
    """This candidate has no valid conditional-time estimate; it cannot be ranked."""


@dataclass(frozen=True)
class RemainingEstimate:
    probability: float
    remaining_time: float | None
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def validate(self, remaining_budget: float) -> None:
        if not math.isfinite(self.probability) or not 0 <= self.probability <= 1:
            raise ValueError("Invalid safety-completion probability")
        if self.remaining_time is None:
            raise UnavailableEstimate("No conditional remaining-time estimate")
        if (not math.isfinite(self.remaining_time) or self.remaining_time <= 0
                or self.remaining_time > remaining_budget + 1e-9):
            raise UnavailableEstimate("Conditional time must be within the same remaining deadline")
        if self.probability == 0.0:
            raise UnavailableEstimate("Time conditional on zero-probability success is undefined")


class RemainingEstimator(ABC):
    @abstractmethod
    def estimate(self, state: Mapping[str, Any], target_id: int,
                 members: Sequence[int]) -> RemainingEstimate:
        """Both outputs start at state['time']; time already includes approach."""
        raise NotImplementedError

    def cache_key(self):
        return id(self)


class DiagnosticEstimator(RemainingEstimator):
    """Uncalibrated geometry-only diagnostic, never a published success model.

    Uses the third-earliest approximate arrival because late reinforcements need
    not arrive before the original three complete. Geometry/hold are approximate;
    the probability is explicitly a placeholder, not an empirical frequency.
    """
    def estimate(self, state, target_id, members):
        usvs, targets = state_maps(state)
        target = targets[target_id]
        now = float(state['time'])
        budget = float(state['config']['batch_deadline']) - now
        velocity = target['velocity']
        target_speed = math.hypot(*velocity)
        radius = float(target['radius'])
        speed = 10.0 / 3.0
        closing = max(0.25, speed - target_speed)
        effective = set(target.get('effective', []))
        arrivals = sorted(0.0 if uid in effective else max(0.0, math.dist(
            usvs[uid]['position'], target['position']) - radius) / closing for uid in members)
        hold = max(0.0, float(target['T_hold']) - float(target.get('hold', 0.0)))
        estimate = arrivals[2] + hold
        diagnostics = {'kind': 'uncalibrated_geometry_diagnostic', 'calibrated': False,
                       'time_origin': 'evaluation_state', 'late_members_must_arrive': False,
                       'remaining_deadline_s': budget}
        if budget <= 0 or estimate > budget:
            return RemainingEstimate(0.0, None, diagnostics)
        probability = min(0.95, max(0.02, 0.55 + 0.04 * (len(members) - 3)
                                   - 0.2 * target_speed / speed))
        return RemainingEstimate(probability, estimate, diagnostics)


@dataclass(frozen=True)
class Timing:
    target_id: int
    members: tuple[int, ...]
    evaluation_time: float
    completion_time: float
    probability: float
    remaining_time: float
    is_active: bool
    nominal_state: Mapping[str, Any]
    release_states: Mapping[int, Mapping[str, Any]]
    diagnostics: Mapping[str, Any]


@dataclass
class Prefix:
    release_times: dict[int, float]
    member_states: dict[int, dict[str, Any]]
    timings: dict[int, Timing]


@dataclass
class Decoded:
    timings: dict[int, Timing]
    objective: Objective
    resource_release: dict[int, float]
    resource_states: dict[int, dict[str, Any]]
    recomputed_tasks: int
    reused_prefix: int
    _key: Any = field(repr=False)
    _plan: tuple = field(repr=False)
    _prefixes: list[Prefix] = field(repr=False)


def _freeze(value):
    if isinstance(value, Mapping):
        return tuple(sorted((str(k), _freeze(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    if hasattr(value, 'tolist'):
        return _freeze(value.tolist())
    return value


def _advance_observed(member, elapsed):
    result = deepcopy(member)
    result['position'] = [float(p) + elapsed * float(v)
                          for p, v in zip(member['position'], member['velocity'])]
    return result


class RelativeReleasePredictor:
    """Transparent coarse release proxy retaining per-member geometry/kinematics.

    Advect each member by observed target translation, preserving its relative
    offset, heading and velocity. This is NOT a prediction of an exact terminal
    ring and is NOT suitable as ground truth. A measured release-state predictor
    may replace it without changing timing semantics. The old collapse of all
    members to one target point is never used here.
    """
    def predict(self, state, tid, members, completion):
        usvs, targets = state_maps(state)
        elapsed = completion - float(state['time'])
        velocity = targets[tid]['velocity']
        result = {}
        for uid in members:
            member = deepcopy(usvs[uid])
            member['position'] = [float(p) + elapsed * float(v)
                                  for p, v in zip(member['position'], velocity)]
            member.update(status='IDLE', target_id=-1, release_time=completion,
                          reinforcement=False, status_since=completion)
            result[uid] = member
        return result

    def cache_key(self):
        return 'observed-relative-release-v1'



def _nominal_view(state, when, timings):
    """Consistent conditional planning view, not a physical state update.

    Previously decoded tasks may finish before this dispatch, or run in parallel.
    Rebuild membership from their conditional timelines so a reused vessel does
    not remain in the old task as well as its new one. Unknown between-event
    trajectories use observed constant velocity and are explicitly approximate.
    """
    view = deepcopy(dict(state))
    now = float(state['time'])
    view['time'] = when
    member_map, task_map = state_maps(view)
    for member in member_map.values():
        member.update(_advance_observed(member, when-now))
    for task in task_map.values():
        task['position'] = [float(p)+(when-now)*float(v)
                            for p,v in zip(task['position'],task['velocity'])]
        task['remaining_deadline_s'] = float(state['config']['batch_deadline'])-when
    eligible = [t for t in timings.values() if t.evaluation_time <= when]
    for timing in eligible:
        task = task_map[timing.target_id]
        finished = timing.completion_time <= when
        task.update(confirmed=finished, members=[] if finished else list(timing.members),
                    effective=[], hold=task['T_hold'] if finished else task.get('hold',0.0))
    for uid, member in member_map.items():
        uses = [t for t in eligible if uid in t.members]
        if not uses:
            continue
        last = max(uses, key=lambda t:(t.evaluation_time,t.completion_time,t.target_id))
        if last.completion_time <= when:
            member.update(_advance_observed(last.release_states[uid], when-last.completion_time))
        else:
            prior_members,_ = state_maps(last.nominal_state)
            member.update(_advance_observed(prior_members[uid],when-last.evaluation_time))
            member.update(target_id=last.target_id,status='APPROACHING')
    # Rebuild geometry for every task, not only the one currently being scored.
    # Otherwise evaluating tasks sequentially erased effective members of an
    # earlier active coalition even when the evaluation time was exactly now.
    import numpy as np
    from env.geometry import coverage
    config = state['config']
    for task in task_map.values():
        if task.get('confirmed', False):
            task['members'], task['effective'] = [], []
            continue
        ids = [int(uid) for uid in task.get('members', [])]
        relative = np.asarray([member_map[uid]['position'] for uid in ids], dtype=float).reshape(-1, 2)
        relative -= np.asarray(task['position'], dtype=float)
        valid, effective, gap = coverage(relative, float(config['r_min']),
            float(config['r_max']), float(config['phi_gap_max']))
        task['effective'] = [uid for uid, flag in zip(ids, effective) if flag]
        task['max_gap'] = float(gap)
        if len(ids) > 1:
            first, second = np.triu_indices(len(ids), 1)
            valid = bool(valid and np.all(np.linalg.norm(relative[first] - relative[second], axis=1)
                                         >= float(config['r_safe'])))
        if not valid:
            task['hold'] = 0.0
        for uid, flag in zip(ids, effective):
            member_map[uid].update(target_id=int(task['id']),
                                  status='ENGAGED' if flag else 'APPROACHING')
    view['active_target_ids'] = [tid for tid,t in task_map.items() if not t.get('confirmed',False)]
    view['nominal_state'] = {'source_time':now, 'evaluation_time':when,
        'prediction':'conditional_member_release_and_observed_constant_velocity',
        'hold_prediction':'observed progress retained only under valid projected geometry; no forward accumulation',
        'physical_time_advanced':False}
    return view



def _immediate_view(state, decision):
    """Apply all simultaneous instructions to a detached planning observation.

    Each task estimator must see the same complete immediate allocation, even
    when it is called before another task in the decoding loop. These are
    proposed assignment changes only; physical positions and time are unchanged.
    """
    view = deepcopy(dict(state))
    members, targets = state_maps(view)
    now = float(state['time'])
    for kind, instructions in (('new', decision.new_coalitions),
                               ('reinforcement', decision.reinforcements)):
        for instruction in instructions:
            tid = int(instruction['target_id'])
            added = [int(uid) for uid in instruction['members']]
            target = targets[tid]
            if kind == 'new':
                target.update(members=sorted(added), hold=0.0, started_at=now,
                              completion_time=None)
            else:
                target['members'] = sorted([*target['members'], *added])
            for uid in added:
                members[uid].update(target_id=tid, status='APPROACHING',
                    status_since=now, reinforcement=kind == 'reinforcement')
    return view


def decode(state: Mapping[str, Any], decision: ScheduleDecision, estimator: RemainingEstimator,
           *, release_predictor=None, previous: Decoded | None = None,
           changed_from: int = 0, require_complete_plan: bool = True) -> Decoded:
    """Decode from evaluation time, never from the latest member arrival.

    All members occupy their task from dispatch through its conditional finish.
    The same deadline conditions both probability and time. Invalid/missing time
    estimates raise UnavailableEstimate; they are not replaced by fictitious data.
    Prefix reuse checks the complete state, estimator, immediate actions and
    release predictor. It cannot survive a state or model change accidentally.
    """
    if state['config'].get('task_protocol') != PROTOCOL:
        raise ValueError('Thesis decoding requires the explicit thesis protocol')
    if not isinstance(estimator, RemainingEstimator):
        raise TypeError('An explicit RemainingEstimator is required; service-after-arrival is incompatible')
    validate_decision(state, decision, require_complete_plan=require_complete_plan)
    predictor = release_predictor or RelativeReleasePredictor()
    immediate_state = _immediate_view(state, decision)
    immediate_usvs, _ = state_maps(immediate_state)
    usvs, targets = state_maps(state)
    now = float(state['time'])
    deadline = float(state['config']['batch_deadline'])
    batch_start = float(state['config']['batch_start_time'])
    if not math.isfinite(now) or not batch_start <= now <= deadline:
        raise ValueError('Invalid planning time')
    key = (_freeze(state), _freeze((decision.new_coalitions, decision.reinforcements)),
           _freeze(estimator.cache_key()), _freeze(predictor.cache_key()))
    plan = tuple((int(tid), tuple(sorted(decision.pending_coalitions[tid])))
                 for tid in decision.pending_order)
    prefix = 0
    if previous is not None and previous._key == key:
        limit = min(max(0, int(changed_from)), len(plan), len(previous._plan))
        while prefix < limit and plan[prefix] == previous._plan[prefix]:
            prefix += 1
        base = previous._prefixes[prefix]
        releases, positions, timings = deepcopy((base.release_times, base.member_states, base.timings))
        prefixes = deepcopy(previous._prefixes[:prefix + 1])
    else:
        releases = {uid: now for uid in usvs}
        positions, timings, prefixes = deepcopy(immediate_usvs), {}, []
    recomputed = 0

    def append(tid, members, active):
        nonlocal recomputed
        members = tuple(sorted(int(uid) for uid in members))
        when = now if active else max(releases[uid] for uid in members)
        if when >= deadline:
            raise UnavailableEstimate('No positive remaining task time at planned dispatch')
        view = _nominal_view(immediate_state, when, timings)
        member_map, task_map = state_maps(view)
        for uid in members:
            predicted = deepcopy(immediate_usvs[uid]) if active else _advance_observed(
                positions[uid], max(0.0, when - releases[uid]))
            member_map[uid].update(predicted)
            member_map[uid].update(target_id=tid, status='APPROACHING')
            if not active:
                member_map[uid].update(status_since=when, reinforcement=False)
        target = task_map[tid]
        # Selected members are no longer members of any preceding task.
        for other_id, other in task_map.items():
            if other_id != tid:
                other['members'] = [u for u in other.get('members',[]) if u not in members]
                other['effective'] = [u for u in other.get('effective',[]) if u not in members]
        target['confirmed'] = False
        target['members'] = list(members)
        target['hold'] = float(target.get('hold', 0.0)) if active else 0.0
        if not active:
            target.update(started_at=when, completion_time=None)
        # Membership is determined from the evaluation-state geometry only.
        import numpy as np
        from env.geometry import coverage
        relative = np.asarray([member_map[uid]['position'] for uid in members]) - np.asarray(target['position'])
        _, effective, gap = coverage(relative, float(state['config']['r_min']),
                                    float(state['config']['r_max']), float(state['config']['phi_gap_max']))
        target['effective'] = [uid for uid, flag in zip(members, effective) if flag]
        target['max_gap'] = gap
        for uid in target['effective']:
            member_map[uid]['status'] = 'ENGAGED'
        measured = estimator.estimate(view, tid, members)
        if not isinstance(measured, RemainingEstimate):
            raise TypeError('Estimator must return RemainingEstimate, not legacy EfficacyEstimate')
        measured.validate(deadline - when)
        finish = when + measured.remaining_time
        released = predictor.predict(view, tid, members, finish)
        if set(released) != set(members):
            raise ValueError('Release predictor must return every assigned member exactly once')
        for uid, member in released.items():
            numeric = list(member['position']) + list(member['velocity']) + [member['heading']]
            if len(member['position']) != 2 or len(member['velocity']) != 2 or not all(math.isfinite(float(x)) for x in numeric):
                raise ValueError('Release-state predictions must be finite per-member states')
            if member['status'] != 'IDLE' or member['target_id'] != -1:
                raise ValueError('Nominal released members must be IDLE and unassigned')
        timings[tid] = Timing(tid, members, when, finish, measured.probability,
            measured.remaining_time, active, view, deepcopy(released),
            {**measured.diagnostics, 'time_origin': 'evaluation_state',
             'remaining_deadline_s': deadline - when, 'release_predictor': predictor.cache_key()})
        for uid in members:
            releases[uid], positions[uid] = finish, deepcopy(released[uid])
        recomputed += 1

    if previous is None or previous._key != key:
        active = {tid: list(t['members']) for tid, t in targets.items()
                  if not t.get('confirmed', False) and t.get('members')}
        for item in decision.reinforcements:
            active[int(item['target_id'])].extend(item['members'])
        for tid, members in sorted(active.items()):
            append(tid, members, True)
        for item in decision.new_coalitions:
            append(int(item['target_id']), item['members'], False)
        accounted = {uid for t in timings.values() for uid in t.members}
        if any(u['status'] in {'APPROACHING', 'ENGAGED'} and uid not in accounted for uid, u in usvs.items()):
            raise ValueError('An occupied member has no active task in the state')
        prefixes.append(Prefix(deepcopy(releases), deepcopy(positions), deepcopy(timings)))
    for tid, members in plan[prefix:]:
        append(tid, members, False)
        prefixes.append(Prefix(deepcopy(releases), deepcopy(positions), deepcopy(timings)))
    objective = Objective.from_probabilities((t.probability for t in timings.values()),
        p_min=float(state['config'].get('p_min', .8)),
        completion_times=(t.completion_time for t in timings.values()), batch_start=batch_start)
    return Decoded(timings, objective, releases, positions, recomputed, prefix, key, plan, prefixes)
