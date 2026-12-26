"""Observable-motion, work-conserving event baseline for thesis batches.

The travel/formation proxy is a planning heuristic, not a calibrated model.
No motion class, hidden target parameters, RNG state or future trace is read.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations
from math import atan2, cos, dist, exp, hypot, inf, pi, sin, sqrt
from random import Random

from .base import BaseScheduler, ScheduleDecision
from .baselines import dispatch_ready_plan
from .model_core import (BaseEfficacyEstimator, EfficacyEstimate, decode_plan,
                         state_maps, validate_decision)
from .thesis_scheduler import plan_key
from .thesis_selection import Entry, RoundArchive


def _eta(boat, target, cfg):
    """Earliest constant-velocity encounter with the outer circle after turning."""
    vx, vy = target["velocity"]
    x, y = (a-b for a, b in zip(target["position"], boat["position"]))
    radius = cfg["r_max"]
    if hypot(x, y) <= radius:
        return 0.
    angle = atan2(y, x) - boat["heading"]
    turn = abs(atan2(sin(angle), cos(angle))) / cfg.get("matching_yaw_rate", .55)
    x += (vx - boat["velocity"][0]) * turn
    y += (vy - boat["velocity"][1]) * turn
    speed = cfg.get("usv_max_speed", 3.1)
    a = speed**2 - vx*vx - vy*vy
    b = radius*speed - x*vx - y*vy
    c = x*x + y*y - radius**2
    if c <= 0:
        return turn
    det = b*b + a*c
    if det < 0 or b + sqrt(det) <= 0:
        return inf
    return turn + c/(b + sqrt(det))


class MotionProxy(BaseEfficacyEstimator):
    """Uncalibrated time and slack score; unsupported durations stay missing."""
    time_origin = "dispatch"

    def estimate(self, global_state, target_id, members, *, start_time, arrival_times):
        boats, targets = state_maps(global_state)
        target, cfg = targets[target_id], global_state["config"]
        budget = target["remaining_deadline_s"]
        arrival = sorted(_eta(boats[i], target, cfg) for i in members)[2]
        gap = max(0., target["max_gap"] - cfg["phi_gap_max"])
        # The third arrival is a lower estimate of team readiness. Reflect
        # angular work and the smaller speed margin for faster moving targets.
        speed = hypot(*target["velocity"])
        margin = max(.25, cfg.get("usv_max_speed", 3.1) - speed)
        formation = gap * cfg["radius"] / (len(members) * margin)
        duration = arrival + formation + target["T_hold"] - target["hold"]
        meta = dict(kind="observed_motion_proxy_v1", calibrated=False)
        if not 0 < duration <= budget:
            return EfficacyEstimate(0., None, dict(meta, conditional_time_defined=False,
                                                  invalid_reason="unsupported_intercept_or_budget"))
        slack = (budget - duration) / max(target["T_hold"], formation)
        score = (1. - gap/(4*pi)) / (1. + exp(-slack))
        return EfficacyEstimate(score, duration, dict(meta, approach_s=arrival, formation_s=formation))


def _priority(boats, target):
    """Prioritize fast receding contacts, then speed and radial separation."""
    dx, dy = (target["position"][k] - sum(b["position"][k] for b in boats.values())/len(boats)
              for k in range(2))
    vx, vy = target["velocity"]
    radial = (dx*vx + dy*vy)/max(1e-9, hypot(dx, dy))
    speed = hypot(vx, vy)
    return speed + max(0., radial), hypot(dx, dy)


def _triple(pool, boats, target, cfg):
    """Prefer timely compact teams. The score is used for assignment only."""
    eta = {i: _eta(boats[i], target, cfg) for i in pool}
    def score(team):
        diameter = max(dist(boats[a]["position"], boats[b]["position"])
                       for a, b in combinations(team, 2))
        return (max(eta[i] for i in team) + diameter / cfg.get("usv_max_speed", 3.1),
                sum(eta[i] for i in team), diameter, team)
    return list(min(combinations(sorted(pool), 3), key=score))


def _nearest(pool, boats, target, cfg):
    return sorted(sorted(pool, key=lambda i: (dist(boats[i]["position"], target["position"]), i))[:3])


def _successor(state, decoded, target, boats, cfg, choose):
    """Choose a complete crew at its earliest common *nominal* availability."""
    available = {i: t for i, t in decoded.resource_release.items() if t is not None}
    if len(available) < 3:
        return choose(boats, boats, target, cfg)  # advisory only; no fictional clock
    when = sorted(available.values())[2]
    projected = {}
    for i, t in available.items():
        if t <= when:
            b = decoded.resource_states.get(i, boats[i])
            projected[i] = dict(b, position=[x+(when-t)*v for x, v in zip(b["position"], b["velocity"])])
    next_target = dict(target, position=[x+(when-state["time"])*v for x, v in
                                        zip(target["position"], target["velocity"])])
    return choose(projected, projected, next_target, cfg)


def _build(state, order, choose, estimator, boats, targets, idle):
    """Dispatch all possible triples, then re-evaluate positions at each release."""
    plan = ScheduleDecision()
    cfg = state["config"]
    free = set(idle)
    previous = None
    for j in order:
        if len(free) >= 3:
            crew = choose(free, boats, targets[j], cfg)
            free.difference_update(crew)
        else:
            previous = decode_plan(state, plan, estimator, previous=previous,
                                   changed_from=len(plan.pending_order), require_complete_plan=False)
            crew = _successor(state, previous, targets[j], boats, cfg, choose)
        plan.pending_order.append(j)
        plan.pending_coalitions[j] = crew
    return plan, previous


def _local_dispatch(plan, parallel):
    """No supported complete forecast. Only idle triples can be sent now."""
    now, later = plan.pending_order[:parallel], plan.pending_order[parallel:]
    return ScheduleDecision(
        new_coalitions=[dict(target_id=j, members=plan.pending_coalitions[j]) for j in now],
        pending_order=later, pending_coalitions={j: plan.pending_coalitions[j] for j in later},
        metadata=dict(fallback_reason="no_supported_complete_plan", advisory_future_only=True))


def _help_options(state, idle, boats, targets, maintain):
    """One reserve for a struggling triple. Never blindly fill teams to capacity."""
    cfg = state["config"]
    now = state["time"]
    for j, t in targets.items():
        if t["confirmed"] or len(t["members"]) != 3 or t["hold"] > 0 or t["started_at"] is None:
            continue
        if now - t["started_at"] < 2*t["T_hold"]:
            continue
        # Require observed service difficulty, not an ordinary en-route crew.
        if not t["hold_resets"] and len(t["effective"]) < 2:
            continue
        if len(t["effective"]) == 3 and t["max_gap"] <= cfg["phi_gap_max"]:
            continue
        start = maintain.timings[j]
        limit = start.completion_time if start.completion_time is not None else cfg["horizon"]
        eta, i = min((_eta(boats[i], t, cfg), i) for i in idle)
        if now + eta + t["T_hold"] > limit:
            continue
        yield ScheduleDecision(reinforcements=[dict(target_id=j, members=[i])]), eta


class DispatchBaseline(BaseScheduler):
    """Bounded, event-driven dispatch with explicit no-support handling.

    'compare' evaluates speed-first nearest triples and compact intercept
    alternatives. 'speed_nearest' alone defaults to no reinforcement. Both
    exercise the dispatch-time decoder, even for a single proposal.
    """

    def __init__(self, seed=41, *, estimator=None, strategy="compare", allow_reinforcement=None):
        self.estimator = MotionProxy() if estimator is None else estimator
        if self.estimator.time_origin != "dispatch":
            raise ValueError("Require task durations measured from dispatch")
        if strategy not in ("compare", "speed_nearest"):
            raise ValueError("Unknown dispatch strategy")
        self.strategy = strategy
        self.allow_reinforcement = strategy == "compare" if allow_reinforcement is None else allow_reinforcement
        self.rng = Random(seed)
        self.last_decode = None

    def _orders(self, pending, boats, targets):
        fast = sorted(pending, key=lambda j: (-hypot(*targets[j]["velocity"]), j))
        yield "speed_nearest", fast, _nearest
        if self.strategy == "speed_nearest" or not pending:
            return
        urgent = sorted(pending, key=lambda j: (_priority(boats, targets[j]), -j), reverse=True)
        # Keep the most urgent first. Compare alternative second and later tasks.
        yield "escape_compact", urgent, _triple
        for j in urgent[2:]:
            yield "escape_compact", [urgent[0], j] + [k for k in urgent[1:] if k != j], _triple
        if len(urgent) > 3:
            yield "escape_compact", [urgent[0]] + self.rng.sample(urgent[1:], len(urgent)-1), _triple

    def schedule(self, state):
        self.last_decode = None
        boats, targets = state_maps(state)
        cfg = state["config"]
        if any(t["deadline"] != cfg["horizon"] for t in targets.values()):
            raise ValueError("Require one batch deadline")
        idle = {i for i, b in boats.items() if b["status"] == "IDLE"}
        pending = [j for j, t in targets.items() if not t["confirmed"] and not t["members"]]
        parallel = min(len(pending), len(idle)//3)
        archive = RoundArchive(cfg.get("epsilon_p", .01))
        seen, reasons = {}, Counter()

        def evaluate(name, plan, previous=None, eta=None):
            key = plan_key(plan)
            if key in seen:
                if name not in seen[key]["rules"]:
                    seen[key]["rules"].append(name)
                return
            decoded = decode_plan(state, plan, self.estimator, previous=previous,
                                  changed_from=len(plan.pending_order))
            seen[key] = dict(rules=[name], key=key, valid=decoded.valid_for_selection,
                             objective=None, invalid_reasons=decoded.invalid_reasons)
            if eta is not None:
                seen[key]["reserve_eta_s"] = eta
            if decoded.valid_for_selection:
                seen[key]["objective"] = decoded.objective.as_tuple()
                archive.consider(Entry(decoded.objective, (plan, decoded), key))
            else:
                reasons.update(decoded.invalid_reasons.values())
            return decoded

        for name, order, choose in self._orders(pending, boats, targets):
            plan, previous = _build(state, order, choose, self.estimator, boats, targets, idle)
            decoded = evaluate(name, plan, previous)
            if name == "speed_nearest":
                fallback = _local_dispatch(plan, parallel)
                maintain = decoded
        # No new work waiting. Compare maintaining the current teams with
        # each reachable, single-vessel addition under the same objective.
        if self.allow_reinforcement and idle and not pending:
            for plan, eta in _help_options(state, idle, boats, targets, maintain):
                evaluate("reinforce", plan, eta=eta)
        if archive.evaluated:
            selected = archive.select()
            plan, self.last_decode = selected.plan
            decision = dispatch_ready_plan(state, plan, self.last_decode)
            decision.metadata.update(strict_best=archive.best.objective.as_tuple(),
                                     selected=selected.objective.as_tuple(),
                                     selected_key=selected.key, strict_best_key=archive.best.key,
                                     batch_makespan=self.last_decode.batch_makespan,
                                     remaining_makespan=self.last_decode.remaining_makespan)
        else:
            decision = fallback
        decision.metadata.update(scheduler=type(self).__name__, estimator=type(self.estimator).__name__,
                                 strategy=self.strategy, allow_reinforcement=self.allow_reinforcement,
                                 proposals=len(seen), valid=archive.evaluated, unsupported=dict(reasons),
                                 candidate_log=list(seen.values()), nondominated=len(archive.front),
                                 local_fallback=not archive.evaluated, epsilon=archive.epsilon)
        validate_decision(state, decision, require_complete_plan=True)
        return decision
