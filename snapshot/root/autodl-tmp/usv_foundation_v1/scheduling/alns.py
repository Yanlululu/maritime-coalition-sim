"""Generic ALNS foundation: random removal and ordinary greedy insertion only.

There are no task-specific innovation operators or learned components. Existing
active assignments and immediate reinforcements remain fixed. All unstarted
tasks, including candidates for immediate dispatch, participate in the search.
The ready part of the resulting plan is executed at this scheduling event.
With one destroy/repair pair this is a generic LNS skeleton, without adaptive
operator weights; the GenericALNS public name is kept for the baseline API.
"""

from __future__ import annotations

from random import Random

from .baselines import NearestDistance, _idle_ids, coalition_candidates, copy_decision
from .model_core import decode_plan, validate_decision


class GenericALNS(NearestDistance):
    def __init__(self, estimator=None, *, iterations: int = 16, seed: int = 0, max_removal: int = 2):
        super().__init__(estimator)
        self.iterations = max(0, int(iterations))
        self.max_removal = max(1, int(max_removal))
        self.seed = int(seed)
        self._random = Random(seed)

    def random_remove(self, decision):
        candidate = copy_decision(decision)
        count = self._random.randint(1, min(self.max_removal, len(candidate.pending_order)))
        removed = self._random.sample(candidate.pending_order, count)
        candidate.pending_order = [tid for tid in candidate.pending_order if tid not in removed]
        for tid in removed:
            del candidate.pending_coalitions[tid]
        return candidate, removed

    def greedy_repair(self, state, partial, removed):
        candidate = copy_decision(partial)
        for tid in removed:
            base_decode = decode_plan(state, candidate, self.estimator, require_complete_plan=False)
            best_decision, best_decode = None, None
            for members in coalition_candidates(state, tid, decoded=base_decode):
                for position in range(len(candidate.pending_order) + 1):
                    proposal = copy_decision(candidate)
                    proposal.pending_order.insert(position, tid)
                    proposal.pending_coalitions[tid] = members
                    decoded = decode_plan(
                        state, proposal, self.estimator, previous=base_decode,
                        changed_from=position, require_complete_plan=False,
                    )
                    if best_decode is None or decoded.objective < best_decode.objective:
                        best_decision, best_decode = proposal, decoded
            if best_decision is None:
                raise ValueError("No feasible coalition is available for greedy repair.")
            candidate = best_decision
        return candidate

    def _search_seed(self, global_state):
        """Nearest proposals are a seed, not already committed assignments."""
        seed = super().schedule(global_state)
        tentative = seed.new_coalitions
        seed.pending_order = [int(item["target_id"]) for item in tentative] + seed.pending_order
        seed.pending_coalitions = {
            **{int(item["target_id"]): list(item["members"]) for item in tentative},
            **seed.pending_coalitions,
        }
        seed.new_coalitions = []
        return seed

    def _dispatch_ready(self, global_state, plan, decoded):
        """Commit the ready, mutually disjoint IDLE coalitions from the search.

        Readiness also respects the decoded resource order. A later task cannot
        consume an idle member reserved by an earlier task that is still waiting
        for another busy member. The remaining full plan is reconsidered at the
        next real event; no predicted completion advances the physical clock.
        """
        result = copy_decision(plan)
        idle = set(_idle_ids(global_state))
        idle.difference_update(int(uid) for item in result.reinforcements for uid in item["members"])
        now = float(global_state.get("time", 0.0))
        result.new_coalitions = []
        result.pending_order = []
        result.pending_coalitions = {}
        for tid in plan.pending_order:
            members = list(plan.pending_coalitions[tid])
            ready = decoded.timings[tid].dispatch_time <= now + 1e-9
            if ready and set(members) <= idle:
                result.new_coalitions.append({"target_id": tid, "members": members})
                idle.difference_update(members)
            else:
                result.pending_order.append(tid)
                result.pending_coalitions[tid] = members
        return result

    def schedule(self, global_state):
        best = self._search_seed(global_state)
        best_decode = decode_plan(global_state, best, self.estimator)
        initial_objective = best_decode.objective.as_tuple()
        accepted = 0
        completed_iterations = 0
        for _ in range(self.iterations if best.pending_order else 0):
            partial, removed = self.random_remove(best)
            candidate = self.greedy_repair(global_state, partial, removed)
            decoded = decode_plan(global_state, candidate, self.estimator)
            completed_iterations += 1
            # Strict lexicographic acceptance never trades risk for speed.
            if decoded.objective < best_decode.objective:
                best, best_decode = candidate, decoded
                accepted += 1
        decision = self._dispatch_ready(global_state, best, best_decode)
        validate_decision(global_state, decision, require_complete_plan=True)
        executable_decode = decode_plan(global_state, decision, self.estimator)
        decision.metadata.update({
            "scheduler": "GenericALNS", "operators": ["random_remove", "greedy_repair"],
            "algorithm_family": "generic_lns_skeleton", "adaptive_operator_weights": False,
            "search_scope": "all_unstarted_tasks", "dispatch_policy": "decoded_ready_idle_coalitions",
            "iterations": completed_iterations, "accepted_moves": accepted,
            "seed": self.seed, "initial_objective": list(initial_objective),
            "optimized_order": list(best.pending_order),
            "search_objective": list(best_decode.objective.as_tuple()),
            "objective": list(executable_decode.objective.as_tuple()),
        })
        return decision
