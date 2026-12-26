"""Transparent dispatch baselines and an adapter for remaining-time plan evaluation.

Neither class is the proposed improved ALNS. The distance baseline uses no time
or probability oracle. The candidate adapter connects explicit new-protocol
estimators to the event loop without silently using the legacy service decoder.
"""
from __future__ import annotations
from copy import deepcopy
import math
from typing import Callable, Iterable

from scheduling.base import BaseScheduler, ScheduleDecision
from scheduling.model_core import state_maps, validate_decision
from .objectives import select_final
from .protocol import PROTOCOL
from .timing import RemainingEstimator, UnavailableEstimate, decode


class DistanceDispatcher(BaseScheduler):
    """Nearest complete crews, with no withdrawal or invented completion time.

    Pending plans are advisory and are replanned on real completion/periodic
    events. A full crew is dispatched only when every member is actually IDLE.
    Size is explicitly fixed for this diagnostic baseline, not optimized.
    """
    def __init__(self, crew_size: int = 3):
        if isinstance(crew_size, bool) or int(crew_size) != crew_size or not 3 <= crew_size <= 6:
            raise ValueError('crew_size must be an integer in [3,6]')
        self.crew_size = int(crew_size)

    def risk_assessment(self, state):
        # Do not fall back to the legacy analytic probability in the event loop.
        return []

    def schedule(self, state):
        if state['config'].get('task_protocol') != PROTOCOL:
            raise ValueError('Use the explicitly versioned thesis protocol')
        usvs, targets = state_maps(state)
        if len(usvs) < self.crew_size:
            raise ValueError('Not enough vessels to form the requested complete crew')
        pending = {tid for tid, t in targets.items() if not t['confirmed'] and not t['members']}
        idle = {uid for uid, u in usvs.items() if u['status'] == 'IDLE' and u['target_id'] < 0}
        decision = ScheduleDecision(metadata={'scheduler': f'distance-fixed-{self.crew_size}',
            'efficacy_information': 'none', 'physical_release_only': True})
        def nearest(tid, available):
            return sorted(available, key=lambda uid: (
                math.dist(usvs[uid]['position'], targets[tid]['position']), uid))[:self.crew_size]
        while pending and len(idle) >= self.crew_size:
            choices = [(sum(math.dist(usvs[u]['position'], targets[tid]['position']) for u in nearest(tid, idle)), tid)
                       for tid in pending]
            tid = min(choices)[1]
            members = nearest(tid, idle)
            decision.new_coalitions.append({'target_id': tid, 'members': members})
            idle.difference_update(members)
            pending.remove(tid)
        decision.pending_order = sorted(pending)
        decision.pending_coalitions = {tid: nearest(tid, usvs) for tid in decision.pending_order}
        decision.metadata['wait_for_crew'] = [
            {'target_id': tid, 'members': members, 'reason': 'complete_crew_not_currently_idle'}
            for tid, members in decision.pending_coalitions.items()]
        validate_decision(state, decision, require_complete_plan=True)
        return decision


class CandidateScheduler(BaseScheduler):
    """Evaluate a declared finite set with strict search and final band selection.

    The caller supplies the estimator and candidate factory. Unavailable time
    estimates are logged and excluded, never replaced by guessed successful
    labels. This is a reference integration adapter, NOT an ALNS implementation.
    If no candidate has valid conditional times, fail explicitly; do not silently
    fall back to the old decoder or fabricate a promising plan.
    """
    def __init__(self, estimator: RemainingEstimator,
                 candidates: Callable[[dict], Iterable[ScheduleDecision]]):
        if not isinstance(estimator, RemainingEstimator):
            raise TypeError('RemainingEstimator is required')
        self.estimator, self.candidates = estimator, candidates
        self.last_audit = None

    def risk_assessment(self, state):
        # Unknown risk is not a manufactured risk event.
        result = []
        threshold = float(state['config'].get('p_min', .8))
        for target in state['targets']:
            if target['confirmed'] or not target['members']:
                continue
            estimate = self.estimator.estimate(deepcopy(state), target['id'], tuple(target['members']))
            probability = float(estimate.probability)
            if not math.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError('Risk estimates must be finite probabilities')
            if probability < threshold:
                result.append({'target_id': target['id'], 'probability': probability,
                               'members': len(target['members'])})
        return result

    def schedule(self, state):
        evaluated, failures = [], []
        best = None
        for index, candidate in enumerate(self.candidates(deepcopy(state))):
            try:
                decoded = decode(state, candidate, self.estimator)
            except UnavailableEstimate as exc:
                failures.append({'candidate': index, 'reason': str(exc)})
                continue
            item = (index, deepcopy(candidate), decoded)
            evaluated.append(item)
            if best is None or decoded.objective < best[2].objective:
                best = item
        if not evaluated:
            raise UnavailableEstimate('No complete candidate with defined conditional times')
        chosen = select_final(evaluated, epsilon=float(state['config'].get('epsilon_p', .01)),
            objective=lambda item: item[2].objective, tie_break=lambda item: item[0])
        index, decision, decoded = chosen
        self.last_audit = {'evaluated': len(evaluated), 'unavailable': failures,
            'strict_best': best[0], 'selected': index, 'final_tolerance': state['config'].get('epsilon_p', .01)}
        # A pending task whose members are already idle must actually be issued
        # now. Its evaluation origin is dispatch, not arrival at the target.
        usvs, _ = state_maps(state)
        for tid in list(decision.pending_order):
            timing = decoded.timings[tid]
            if timing.evaluation_time != float(state['time']):
                continue
            if all(usvs[uid]['status'] == 'IDLE' for uid in timing.members):
                decision.new_coalitions.append({'target_id': tid, 'members': list(timing.members)})
                decision.pending_order.remove(tid)
                del decision.pending_coalitions[tid]
        decision.metadata.update(scheduler='finite-candidate-reference', selection=self.last_audit,
            objective={'shortfall': decoded.objective.shortfall, 'makespan': decoded.objective.makespan},
            time_semantics='evaluation_time_plus_conditional_remaining_time',
            wait_for_crew=[{'target_id': tid, 'members': list(decoded.timings[tid].members),
                'reason': 'waiting_for_actual_release', 'nominal_dispatch': decoded.timings[tid].evaluation_time}
                for tid in decision.pending_order])
        validate_decision(state, decision, require_complete_plan=True)
        return decision
