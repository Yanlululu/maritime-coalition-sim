"""Transparent development scheduler under the revised proposal, not improved ALNS."""
from __future__ import annotations

from collections import Counter
from math import dist, exp, pi
from random import Random

from .base import BaseScheduler, ScheduleDecision
from .baselines import dispatch_ready_plan
from .model_core import (BaseEfficacyEstimator, EfficacyEstimate, decode_plan,
                         state_maps, validate_decision)
from .thesis_selection import Entry, RoundArchive


class DispatchProxy(BaseEfficacyEstimator):
    """Uncalibrated exercise of the joint probability/duration contract.

    The third earliest approach is sufficient for a possible ring. Penalize
    missing angular coverage and short slack. Not a trained success estimate.
    """
    time_origin = "dispatch"

    def estimate(self, global_state, target_id, members, *, start_time, arrival_times):
        _, targets = state_maps(global_state)
        target = targets[target_id]
        cfg = global_state["config"]
        budget = target["remaining_deadline_s"]
        wait = max(0., sorted(arrival_times.values())[2] - start_time)
        remaining = max(0., target["T_hold"] - target["hold"])
        gap = max(0., target["max_gap"] - cfg["phi_gap_max"])
        # Approximate angular work in seconds at a declared tangential speed.
        formation = gap * cfg["radius"] / (len(members) * 1.5)
        duration = wait + formation + remaining
        diagnostic = dict(kind="third_arrival_ring_proxy_v1", calibrated=False,
                          approach_s=wait, formation_s=formation, hold_s=remaining)
        if not 0 < duration <= budget:
            return EfficacyEstimate(0., None, dict(diagnostic, conditional_time_defined=False))
        slack = (budget - duration) / max(1., target["T_hold"])
        return EfficacyEstimate((1.-.2*gap/(2*pi))/(1.+exp(-slack)), duration, diagnostic)

    def cache_key(self):
        return ("third_arrival_ring_proxy_v1",)


def _plans(state, draws, rng):
    """Finite generic proposals; evaluate every alternative as a complete plan."""
    usvs, targets = state_maps(state)
    idle = sorted(i for i, u in usvs.items() if u["status"] == "IDLE")
    pending = sorted(j for j,t in targets.items() if not t["confirmed"] and not t["members"])
    active = sorted(j for j,t in targets.items() if not t["confirmed"] and 0 < len(t["members"]) < 6)

    def nearest(j, ids):
        return sorted(ids, key=lambda i: (dist(usvs[i]["position"], targets[j]["position"]), i))

    def build(order, size, additions):
        free = set(idle)
        for add in additions:
            free.difference_update(add["members"])
        crews = {}
        for j in order:
            pool = free if len(free) >= size else usvs
            crews[j] = sorted(nearest(j, pool)[:size])
            free.difference_update(crews[j])
        return ScheduleDecision(reinforcements=additions, pending_order=list(order), pending_coalitions=crews)

    order = sorted(pending, key=lambda j: sum(dist(usvs[i]["position"], targets[j]["position"])
                                               for i in nearest(j, usvs)[:3]))
    yield build(order, 3, [])
    for size in range(4, min(len(usvs), 6)+1):
        yield build(order, size, [])
    for j in active:
        if idle:
            yield build(order, 3, [{"target_id": j, "members": nearest(j, idle)[:1]}])
    if pending:
        for _ in range(draws):
            seq = rng.sample(pending, len(pending))
            candidate = build(seq, 3, [])
            tid = rng.choice(seq)
            candidate.pending_coalitions[tid] = sorted(rng.sample(sorted(usvs), rng.randint(3, min(len(usvs), 6))))
            yield candidate


def plan_key(plan):
    return (tuple((a["target_id"], tuple(a["members"])) for a in plan.reinforcements),
            tuple((j, tuple(plan.pending_coalitions[j])) for j in plan.pending_order))


class ThesisScheduler(BaseScheduler):
    """One strict archive per action boundary; no use of planned physical releases."""

    def __init__(self, *, epsilon, estimator=None, draws=4, seed=0):
        self.estimator = DispatchProxy() if estimator is None else estimator
        if self.estimator.time_origin != "dispatch" or draws < 0:
            raise ValueError("A dispatch-time estimator and nonnegative search budget are required")
        self.epsilon = RoundArchive(epsilon).epsilon
        self.draws = draws
        self.rng = Random(seed)
        self.last_decode = None

    def schedule(self, state):
        if any(t["deadline"] != state["config"]["horizon"] for t in state["targets"]):
            raise ValueError("ThesisScheduler requires one batch deadline")
        if float(state["config"].get("epsilon_p", self.epsilon)) != self.epsilon:
            raise ValueError("Conflicting thesis selection tolerances")
        archive = RoundArchive(self.epsilon)
        seen, reasons = set(), Counter()
        previous = None
        self.last_decode = None
        for plan in _plans(state, self.draws, self.rng):
            key = plan_key(plan)
            if key in seen:
                continue
            seen.add(key)
            decoded = decode_plan(state, plan, self.estimator, previous=previous,
                                  changed_from=len(plan.pending_order))
            previous = decoded
            if not decoded.valid_for_selection:
                reasons.update(decoded.invalid_reasons.values())
                continue
            archive.consider(Entry(decoded.objective, (plan, decoded), key))
        if archive.evaluated:
            choice = archive.select()
            plan, decoded = choice.plan
            self.last_decode = decoded
            decision = dispatch_ready_plan(state, plan, decoded)
            decision.metadata.update(strict_best=archive.best.objective.as_tuple(),
                                     selected=choice.objective.as_tuple(),
                                     remaining_makespan=decoded.remaining_makespan,
                                     batch_makespan=decoded.batch_makespan)
        else:
            # Maintain all active crews. Do not invent a start or a completion
            # time if no complete plan could be evaluated. Retry at next event.
            decision = next(_plans(state, 0, self.rng))
            decision.metadata["waiting_for_supported_plan"] = True
        decision.metadata.update(scheduler=type(self).__name__, proposals=len(seen),
                                 valid=archive.evaluated, nondominated=len(archive.front),
                                 unsupported=dict(reasons), epsilon=self.epsilon,
                                 estimator=type(self.estimator).__name__)
        validate_decision(state, decision, require_complete_plan=True)
        return decision
