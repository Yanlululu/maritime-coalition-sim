"""Generic adaptive large-neighborhood search with dispatch-time estimates.

The historical GenericALNS entry point is untouched. Only its operator
selection, removal and credit machinery is shared. Partial schedules here
serve as prefix clocks only. Every score is for the entire unfinished batch.
"""
from __future__ import annotations

from collections import Counter
from math import dist

from .alns import GenericALNS
from .base import BaseScheduler
from .baselines import coalition_candidates, copy_decision, dispatch_ready_plan
from .dispatch_baseline import MotionProxy, _local_dispatch
from .model_core import decode_plan, state_maps, validate_decision
from .thesis_scheduler import _plans, plan_key
from .thesis_selection import Entry, RoundArchive


def _value(entry):
    return entry.objective.as_tuple() if entry is not None else None


def _regret(options):
    """A single supported insertion precedes any ordinary regret comparison."""
    if len(options) == 1:
        return True, 0., 0.
    first, second = (_value(item) for item in options[:2])
    return False, second[0] - first[0], second[1] - first[1]


class _Round:
    """One immutable event state. Do not reuse estimates across events."""

    def __init__(self, state, estimator):
        self.state = state
        self.estimator = estimator
        self.archive = RoundArchive(state["config"].get("epsilon_p", .01))
        self.log = []
        self.unsupported = Counter()
        self.seen = {}
        self.prefixes = {}
        self.last = None

    def evaluate(self, plan, origin):
        key = plan_key(plan)
        if key in self.seen:
            return self.seen[key]
        # The decoder verifies the actual longest common prefix including
        # unchanged active crews, reinforcements and estimator identity.
        decoded = decode_plan(self.state, plan, self.estimator, previous=self.last,
                              changed_from=len(plan.pending_order))
        self.last = decoded
        entry = None
        if decoded.valid_for_selection:
            entry = Entry(decoded.objective, (plan, decoded), key)
            self.archive.consider(entry)
        else:
            self.unsupported.update(decoded.invalid_reasons.values())
        self.seen[key] = entry
        self.log.append(dict(key=key, origin=origin, valid=entry is not None, objective=_value(entry),
                             invalid_reasons=decoded.invalid_reasons, reused_prefix=decoded.reused_prefix,
                             recomputed_tasks=decoded.recomputed_tasks))
        return entry

    def choices(self, partial, position, tid):
        # An unknown predecessor release may not be ordered as a finite ETA.
        prefix = copy_decision(partial)
        prefix.pending_order = prefix.pending_order[:position]
        prefix.pending_coalitions = {j: prefix.pending_coalitions[j] for j in prefix.pending_order}
        key = plan_key(prefix)
        if key not in self.prefixes:
            self.prefixes[key] = decode_plan(
                self.state, prefix, self.estimator, previous=self.last,
                changed_from=position, require_complete_plan=False)
        view = self.prefixes[key]
        if any(t is None for t in view.resource_release.values()):
            return []
        return coalition_candidates(self.state, tid, decoded=view)

    def insertions(self, partial, remaining, tid, original, iteration):
        """Append untouched removed tasks in original order for all comparisons."""
        options = {}
        for pos in range(len(partial.pending_order)+1):
            crews = self.choices(partial, pos, tid)
            if not crews:
                continue
            crews.append(original.pending_coalitions[tid])
            for members in sorted({tuple(sorted(ids)) for ids in crews}):
                trial = copy_decision(partial)
                trial.pending_order.insert(pos, tid)
                trial.pending_coalitions[tid] = list(members)
                for j in remaining:
                    if j != tid:
                        trial.pending_order.append(j)
                        trial.pending_coalitions[j] = original.pending_coalitions[j]
                entry = self.evaluate(trial, iteration)
                if entry is not None:
                    options[entry.key] = entry
        return sorted(options.values(), key=lambda e: (_value(e), e.key))

    def repair(self, original, partial, removed, operator, iteration):
        remaining = [j for j in original.pending_order if j in removed]
        trace = []
        while remaining:
            choices = {j: self.insertions(partial, remaining, j, original, iteration)
                       for j in remaining}
            choices = {j: items for j, items in choices.items() if items}
            if not choices:
                return None, trace
            if operator == "greedy_repair":
                tid = min(choices, key=lambda j: (_value(choices[j][0]), j))
            else:
                tid = max(choices, key=lambda j: (_regret(choices[j]), -j))
            winner = choices[tid][0]
            plan, _ = winner.plan
            trace.append(dict(target_id=tid, position=plan.pending_order.index(tid),
                              members=plan.pending_coalitions[tid], objective=_value(winner),
                              options={j: dict(count=len(opts), best=_value(opts[0]),
                                               second=_value(opts[1]) if len(opts)>1 else None)
                                       for j, opts in choices.items()}))
            remaining.remove(tid)
            if not remaining:
                return winner, trace
            # The provisional suffix supplied a fair score. It is still free
            # to change while inserting the rest of the removed tasks.
            partial, _ = GenericALNS._remove(plan, remaining)


class DispatchALNS(BaseScheduler):
    """Bounded generic baseline. Use a new instance for each physical batch.

    Initial plans consider maintenance, nearest additions and full crews of
    different sizes. Search modifies unstarted tasks only. No cooling,
    calibrated risk ranking or domain-specific bottleneck moves are used.
    """

    def __init__(self, seed=41, estimator=None, iterations=4, *, max_removal=2):
        self.estimator = MotionProxy() if estimator is None else estimator
        if getattr(self.estimator, "time_origin", None) != "dispatch":
            raise ValueError("DispatchALNS requires a dispatch-time estimator")
        if type(iterations) is not int or iterations < 0 or type(max_removal) is not int or max_removal < 1:
            raise ValueError("Require a nonnegative iteration count and positive maximum removal")
        self.iterations = iterations
        self.last_decode = None
        self.events = 0
        self.moves = GenericALNS(seed=seed, max_removal=max_removal, iterations=iterations)
        # Marginal-cost removal in the v1.2 implementation ranks incomplete
        # solutions and is unsuitable for unsupported dispatch durations.
        del self.moves.destroy_stats["worst_remove"]

    def _destroy(self, operator, plan, targets):
        if operator == "random_remove":
            return self.moves.random_remove(plan)
        anchor = self.moves._random.choice(plan.pending_order)
        xy = targets[anchor]["position"]
        related = sorted((j for j in plan.pending_order if j != anchor),
                         key=lambda j: (dist(xy, targets[j]["position"]), j))
        n = self.moves._removal_count(plan)
        return self.moves._remove(plan, [anchor, *related[:n-1]])

    def schedule(self, state):
        self.last_decode = None
        boats, targets = state_maps(state)
        if any(t["deadline"] != state["config"]["horizon"] for t in targets.values()):
            raise ValueError("DispatchALNS requires one batch deadline")
        self.events += 1
        moves = self.moves
        context = _Round(state, self.estimator)
        archive = context.archive
        seeds = list(_plans(state, 0, moves._random))
        for plan in seeds:
            context.evaluate(plan, "seed")
        # An unsupported seed can define a neighborhood but never has a
        # numeric objective. Search may recover support via another crew.
        current = archive.best
        history = []
        initial_weights = dict(destroy=moves.destroy_weights, repair=moves.repair_weights)
        for i in range(self.iterations if seeds[0].pending_order else 0):
            pivot = current.plan[0] if current is not None else seeds[0]
            before, best = _value(current), _value(archive.best)
            destroy, d_draw, d_prob = moves._roulette(moves.destroy_stats)
            repair, r_draw, r_prob = moves._roulette(moves.repair_stats)
            partial, removed = self._destroy(destroy, pivot, targets)
            proposal, trace = context.repair(pivot, partial, removed, repair, i)
            accepted = proposal is not None and (before is None or _value(proposal) < before)
            if accepted:
                current = proposal
            improved = _value(archive.best) != best
            score = moves.scores[0] if improved else moves.scores[1] if accepted else moves.scores[3]
            moves._reward(moves.destroy_stats, destroy, score, accepted, improved)
            moves._reward(moves.repair_stats, repair, score, accepted, improved)
            history.append(dict(iteration=i, destroy=destroy, repair=repair, removed_targets=removed,
                                destroy_draw=d_draw, destroy_probability=d_prob,
                                repair_draw=r_draw, repair_probability=r_prob, repair_trace=trace,
                                candidate=_value(proposal), accepted=accepted, current_before=before,
                                current_after=_value(current), best_before=best, best_after=_value(archive.best),
                                score=score, weights_after=dict(destroy=moves.destroy_weights,
                                                              repair=moves.repair_weights)))

        if archive.evaluated:
            selected = archive.select()
            plan, self.last_decode = selected.plan
            decision = dispatch_ready_plan(state, plan, self.last_decode)
            decision.metadata.update(strict_best=_value(archive.best), strict_best_key=archive.best.key,
                                     selected=_value(selected), selected_key=selected.key,
                                     remaining_makespan=self.last_decode.remaining_makespan,
                                     batch_makespan=self.last_decode.batch_makespan)
        else:
            # The first seed is a work-conserving, disjoint nearest-triple plan.
            parallel = min(sum(b["status"] == "IDLE" for b in boats.values()) // 3,
                           len(seeds[0].pending_order))
            decision = _local_dispatch(seeds[0], parallel)
        decision.metadata.update(scheduler=type(self).__name__, estimator=type(self.estimator).__name__,
                                 seed=moves.seed, event_index=self.events, strategy="alns",
                                 iterations=len(history), acceptance="strict_lexicographic",
                                 initial_operator_weights=initial_weights,
                                 alns_operator_history=history, candidate_log=context.log,
                                 proposals=len(context.log), valid=archive.evaluated,
                                 unsupported=dict(context.unsupported), local_fallback=not archive.evaluated,
                                 nondominated=len(archive.front), epsilon=archive.epsilon)
        validate_decision(state, decision, require_complete_plan=True)
        return decision
