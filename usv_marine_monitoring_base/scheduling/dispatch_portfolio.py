"""One event archive for observable-motion proposals and generic ALNS.

A restricted neighborhood can miss even a disjoint dispatch found by a
simple rule. Keep all the original proposals, including unsuccessful ones,
then score the union on the same complete-batch dispatch clock. No scores
or nominal releases from a different controller enter the archive.
"""
from __future__ import annotations

from collections import Counter
from math import hypot

from .base import BaseScheduler, ScheduleDecision
from .baselines import copy_decision, dispatch_ready_plan
from .dispatch_alns import DispatchALNS, _Round, _value
from .dispatch_baseline import (DispatchBaseline, MotionProxy, _build, _help_options,
                                _local_dispatch, _nearest, _triple)
from .model_core import decode_plan, state_maps, validate_decision
from .thesis_scheduler import plan_key


def _from_key(key):
    additions, pending = key
    return ScheduleDecision(
        reinforcements=[dict(target_id=j, members=list(crew)) for j, crew in additions],
        pending_order=[j for j, _ in pending],
        pending_coalitions={j: list(crew) for j, crew in pending})


def _rule_plans(state, rules, boats, targets, idle, pending):
    """Recover the original schedules, without importing any rule's score.

    The motion proxy only supplies prefix geometry and the reserve ETA gate.
    Both it and the supplied model may propose a different successor crew.
    """
    for name, order, choose in rules._orders(pending, boats, targets):
        plan, _ = _build(state, order, choose, rules.estimator, boats, targets, idle)
        yield name, plan
    if idle and not pending and any(t["members"] and not t["confirmed"] for t in targets.values()):
        maintain = decode_plan(state, ScheduleDecision(), rules.estimator)
        for plan, _ in _help_options(state, idle, boats, targets, maintain):
            yield "reinforce", plan


def _parallel_plans(state, estimator, boats, targets, idle, pending):
    """Give each waiting task a chance to form the first ready triple.

    Compare distance and compact-intercept groupings. When only one job
    remains after the first wave, consider handing it to each intact crew,
    not just the one with the earliest predicted release. No reservations
    are made for the crews in that second wave.
    """
    if len(idle) < 3 or not pending:
        return
    parallel = len(idle) // 3
    fast = sorted(pending, key=lambda j: (-hypot(*targets[j]["velocity"]), j))
    for first in fast:
        order = [first] + [j for j in fast if j != first]
        for choose in (_nearest, _triple):
            plan, _ = _build(state, order, choose, estimator, boats, targets, idle)
            yield plan
            if parallel + 1 == len(order):
                for j in order[:parallel]:
                    trial = copy_decision(plan)
                    trial.pending_coalitions[order[-1]] = list(plan.pending_coalitions[j])
                    yield trial


class DispatchPortfolio(BaseScheduler):
    """Use a new instance per physical batch. Only RNG/operator state persists."""

    def __init__(self, seed=41, estimator=None, iterations=4):
        self.seed = seed
        self.estimator = MotionProxy() if estimator is None else estimator
        self.search = DispatchALNS(seed=seed, estimator=self.estimator, iterations=iterations)
        self.motion = DispatchBaseline(seed=seed)
        self.baseline = DispatchBaseline(seed=seed, estimator=self.estimator)
        self.last_decode = None

    def schedule(self, state):
        self.last_decode = None
        boats, targets = state_maps(state)
        idle = {i for i, b in boats.items() if b["status"] == "IDLE"}
        pending = [j for j, t in targets.items() if not t["confirmed"] and not t["members"]]
        parallel = min(len(pending), len(idle)//3)
        # The original ALNS is an independent proposal generator. Preserve
        # its seeded trajectory; none of its final-choice filtering is used.
        search = self.search.schedule(state).metadata
        context = _Round(state, self.estimator)
        archive = context.archive
        records = {}
        counts = Counter()

        def offer(plan, source, rule=None):
            key = plan_key(plan)
            if key not in records:
                context.evaluate(plan, source)
                row = context.log[-1]
                row.update(sources=[], rules=[], strict_best_after=_value(archive.best))
                records[key] = row
            row = records[key]
            if source not in row["sources"]:
                row["sources"].append(source)
                counts[source] += 1
            if rule is not None and rule not in row["rules"]:
                row["rules"].append(rule)
            return row

        for source, rules in (("baseline", self.baseline), ("motion", self.motion)):
            for name, plan in _rule_plans(state, rules, boats, targets, idle, pending):
                if source == "baseline" and name == "speed_nearest":
                    fallback = plan
                offer(plan, source, name)
        for plan in _parallel_plans(state, self.estimator, boats, targets, idle, pending):
            offer(plan, "parallel")
        for item in search["candidate_log"]:
            row = offer(_from_key(item["key"]), "alns")
            row["alns_origin"] = item["origin"]
            if (row["objective"], row["invalid_reasons"]) != (item["objective"], item["invalid_reasons"]):
                raise ValueError("Estimator changed during one scheduling event")

        if archive.evaluated:
            selected = archive.select()
            plan, self.last_decode = selected.plan
            decision = dispatch_ready_plan(state, plan, self.last_decode)
            decision.metadata.update(strict_best=_value(archive.best), strict_best_key=archive.best.key,
                                     selected=_value(selected), selected_key=selected.key,
                                     selected_sources=records[selected.key]["sources"],
                                     remaining_makespan=self.last_decode.remaining_makespan,
                                     batch_makespan=self.last_decode.batch_makespan)
        else:
            # No supported schedule. Send only disjoint ready triples from
            # speed_nearest, without making up a release for the next task.
            decision = _local_dispatch(fallback, parallel)
            decision.metadata.update(fallback_key=plan_key(fallback), fallback_rule="speed_nearest")
        decision.metadata.update(
            scheduler=type(self).__name__, strategy="dispatch_portfolio", seed=self.seed,
            event_index=search["event_index"], estimator=type(self.estimator).__name__,
            estimator_sha256=getattr(self.estimator, "digest", None),
            iterations=search["iterations"], acceptance="strict_lexicographic",
            alns_search={k: search[k] for k in ("initial_operator_weights", "alns_operator_history",
                                                "proposals", "valid", "iterations", "acceptance")},
            candidate_log=context.log, proposals=len(records), source_counts=dict(counts),
            valid=archive.evaluated, unsupported=dict(context.unsupported),
            local_fallback=not archive.evaluated, nondominated=len(archive.front), epsilon=archive.epsilon)
        validate_decision(state, decision, require_complete_plan=True)
        return decision
