"""Standard adaptive LNS, with no proposed domain-specific innovation operators.

Random, marginal-cost worst, and spatial/temporal related removal are paired
with greedy or regret-2 insertion. Historical scores drive roulette selection;
simulated annealing can accept a worse *current* plan while the best plan is
retained. Only that best plan supplies the actual event-time assignments.

Reference: Ropke and Pisinger (2006), https://doi.org/10.1287/trsc.1050.0135.
This transfers the generic ALNS workflow to our coalition planning model; it is
not a verbatim reproduction of their vehicle-routing formulation or operators.
The proposed future domain-specific innovation operators are not implemented.

The standard roulette/SA mechanisms follow the public ALNS API descriptions:
https://alns.readthedocs.io/en/stable/api/select.html
https://alns.readthedocs.io/en/stable/api/accept.html
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, hypot, isfinite
from random import Random

from .baselines import NearestDistance, coalition_candidates, copy_decision, dispatch_ready_plan
from .model_core import EPSILON_P, decode_plan, rank_objective_candidates, state_maps, validate_decision


@dataclass
class OperatorScore:
    weight: float = 1.0
    uses: int = 0
    total_score: float = 0.0
    accepted: int = 0
    best_improvements: int = 0


def _plan_signature(plan):
    return tuple((tid, tuple(plan.pending_coalitions[tid])) for tid in plan.pending_order)


class GenericALNS(NearestDistance):
    def __init__(self, estimator=None, *, iterations: int = 16, seed: int = 0, max_removal: int = 2,
                 reaction: float = 0.2, initial_temperature: float = 0.25,
                 cooling_rate: float = 0.95, minimum_temperature: float = 1e-4,
                 minimum_weight: float = 0.05, scores=(8.0, 4.0, 1.0, 0.0)):
        super().__init__(estimator)
        self.iterations = max(0, int(iterations))
        self.max_removal = max(1, int(max_removal))
        self.seed = int(seed)
        self._random = Random(seed)
        if not 0.0 < reaction <= 1.0 or not 0.0 < cooling_rate <= 1.0:
            raise ValueError("reaction and cooling_rate must be in (0, 1].")
        if not all(isfinite(float(x)) and float(x) > 0.0 for x in (initial_temperature, minimum_temperature, minimum_weight)):
            raise ValueError("Temperatures and the exploration weight floor must be finite and positive.")
        if minimum_temperature > initial_temperature:
            raise ValueError("minimum_temperature cannot exceed initial_temperature.")
        if len(scores) != 4 or any(not isfinite(float(x)) or float(x) < 0.0 for x in scores):
            raise ValueError("scores must give four finite nonnegative rewards.")
        self.reaction, self.cooling_rate = float(reaction), float(cooling_rate)
        self.initial_temperature, self.minimum_temperature = float(initial_temperature), float(minimum_temperature)
        self.minimum_weight = float(minimum_weight)
        self.scores = tuple(float(x) for x in scores)
        self.destroy_stats = {name: OperatorScore() for name in ("random_remove", "worst_remove", "related_remove")}
        self.repair_stats = {name: OperatorScore() for name in ("greedy_repair", "regret2_repair")}
        self.schedule_calls = 0

    @property
    def destroy_weights(self):
        return {name: row.weight for name, row in self.destroy_stats.items()}

    @property
    def repair_weights(self):
        return {name: row.weight for name, row in self.repair_stats.items()}

    def _roulette(self, stats):
        total = sum(row.weight for row in stats.values())
        draw, cumulative = self._random.random(), 0.0
        selected = next(reversed(stats))
        for name, row in stats.items():
            cumulative += row.weight / total
            if draw < cumulative:
                selected = name
                break
        return selected, draw, stats[selected].weight / total

    def _reward(self, stats, name, score, accepted, best_improved):
        row = stats[name]
        row.uses += 1
        row.total_score += score
        row.accepted += int(accepted)
        row.best_improvements += int(best_improved)
        # Exponential history weighting; the positive floor preserves exploration.
        row.weight = max(self.minimum_weight, (1.0 - self.reaction) * row.weight + self.reaction * score)

    def _removal_count(self, decision):
        if not decision.pending_order:
            return 0
        return self._random.randint(1, min(self.max_removal, len(decision.pending_order)))

    @staticmethod
    def _remove(decision, removed):
        candidate = copy_decision(decision)
        candidate.pending_order = [tid for tid in candidate.pending_order if tid not in removed]
        for tid in removed:
            del candidate.pending_coalitions[tid]
        return candidate, list(removed)

    def random_remove(self, decision, state=None):
        return self._remove(decision, self._random.sample(decision.pending_order, self._removal_count(decision)))

    def worst_remove(self, decision, state):
        """Standard worst removal: largest marginal objective contribution."""
        candidate, removed = copy_decision(decision), []
        for _ in range(self._removal_count(decision)):
            baseline = decode_plan(state, candidate, self.estimator, require_complete_plan=False)
            alternatives = []
            for tid in candidate.pending_order:
                partial, _ = self._remove(candidate, [tid])
                estimate = decode_plan(state, partial, self.estimator, require_complete_plan=False)
                gain = (baseline.objective.shortfall - estimate.objective.shortfall,
                        baseline.objective.makespan - estimate.objective.makespan)
                alternatives.append((gain, -candidate.pending_order.index(tid), tid, partial))
            _, _, tid, candidate = max(alternatives, key=lambda row: (row[0], row[1]))
            removed.append(tid)
        return candidate, removed

    def related_remove(self, decision, state):
        """Standard Shaw-style relatedness: target distance and planned start time."""
        count = self._removal_count(decision)
        if count == 0:
            return self._remove(decision, [])
        _, targets = state_maps(state)
        decoded = decode_plan(state, decision, self.estimator, require_complete_plan=False)
        anchor = self._random.choice(decision.pending_order)
        xy = targets[anchor]["position"]
        distances = {tid: hypot(targets[tid]["position"][0] - xy[0], targets[tid]["position"][1] - xy[1]) for tid in decision.pending_order}
        times = {tid: abs(decoded.timings[tid].start_time - decoded.timings[anchor].start_time) for tid in decision.pending_order}
        distance_scale, time_scale = max(1.0, max(distances.values())), max(1.0, max(times.values()))
        rest = sorted((tid for tid in decision.pending_order if tid != anchor),
                      key=lambda tid: (distances[tid] / distance_scale + times[tid] / time_scale, tid))
        return self._remove(decision, [anchor, *rest[:count - 1]])

    def _insertion_options(self, state, candidate, tid):
        base_decode = decode_plan(state, candidate, self.estimator, require_complete_plan=False)
        options = []
        for position in range(len(candidate.pending_order) + 1):
            # Later tasks must not make their resources appear unavailable at
            # this insertion. Reuse the exact decoded prefix, including active
            # tasks and immutable reinforcements, to construct generic choices.
            prefix = copy_decision(candidate)
            prefix.pending_order = candidate.pending_order[:position]
            prefix.pending_coalitions = {j: candidate.pending_coalitions[j] for j in prefix.pending_order}
            prefix_decode = decode_plan(state, prefix, self.estimator, previous=base_decode,
                                        changed_from=position, require_complete_plan=False)
            for members in coalition_candidates(state, tid, decoded=prefix_decode):
                proposal = copy_decision(candidate)
                proposal.pending_order.insert(position, tid)
                proposal.pending_coalitions[tid] = list(members)
                decoded = decode_plan(state, proposal, self.estimator, previous=base_decode,
                                      changed_from=position, require_complete_plan=False)
                options.append((decoded.objective, position, tuple(members), proposal))
        if not options:
            raise ValueError("No feasible coalition is available for insertion.")
        return rank_objective_candidates(options, objective=lambda row: row[0], tie_break=lambda row: (row[1], row[2]))

    def greedy_repair(self, state, partial, removed):
        candidate = copy_decision(partial)
        remaining = list(removed)
        trace = []
        while remaining:
            # Use one reference for the whole insertion set. Selecting one
            # option per task first could shift the reference at the next level.
            choices = [(option, tid) for tid in remaining for option in self._insertion_options(state, candidate, tid)]
            reference = min(row[0][0].shortfall for row in choices)
            option, tid = rank_objective_candidates(choices, objective=lambda row: row[0][0],
                                                    tie_break=lambda row: (row[1], row[0][1], row[0][2]))[0]
            candidate = option[3]
            trace.append({"target_id": tid, "position": option[1], "members": list(option[2]),
                          "insertion_objective": list(option[0].as_tuple()),
                          "reference_shortfall": reference,
                          "band_members": sum(row[0][0].shortfall <= reference + EPSILON_P + 1e-12 for row in choices)})
            remaining.remove(tid)
        candidate.metadata["repair_trace"] = trace
        return candidate

    def regret2_repair(self, state, partial, removed):
        """Insert the task with the largest best-versus-second-best regret."""
        candidate, remaining = copy_decision(partial), list(removed)
        trace = []
        while remaining:
            choices = []
            for tid in remaining:
                options = self._insertion_options(state, candidate, tid)
                best = options[0]
                reference = min(option[0].shortfall for option in options)
                if len(options) == 1:
                    priority = (1, 0.0, 0.0, -tid)  # A forced insertion precedes optional ones.
                else:
                    second = options[1][0]
                    outside_band = second.shortfall > reference + EPSILON_P + 1e-12
                    # Both alternatives use the same fixed reference. Losing
                    # its admissible band is risk regret, even if the two
                    # pairwise shortfalls happen to differ by less than epsilon.
                    priority = (0, second.shortfall - reference - EPSILON_P if outside_band else 0.0,
                                0.0 if outside_band else max(0.0, second.makespan - best[0].makespan), -tid)
                choices.append((priority, tid, best[3], reference,
                                sum(option[0].shortfall <= reference + EPSILON_P + 1e-12 for option in options)))
            priority, tid, candidate, reference, band_members = max(choices, key=lambda row: row[0])
            trace.append({"target_id": tid, "forced": bool(priority[0]),
                          "regret_shortfall": priority[1], "regret_makespan": priority[2],
                          "reference_shortfall": reference, "band_members": band_members})
            remaining.remove(tid)
        candidate.metadata["repair_trace"] = trace
        return candidate

    def _sa_accept(self, current, candidate, temperature, risk_scale, time_scale):
        """SA on the first differing lexicographic component, not a weighted sum."""
        if candidate <= current:
            return True, 1.0, None, 0.0, "nonworsening"
        if candidate.shortfall > current.shortfall + EPSILON_P + 1e-12:
            delta, component = (candidate.shortfall - current.shortfall) / risk_scale, "shortfall"
        else:
            delta, component = (candidate.makespan - current.makespan) / time_scale, "makespan"
        probability = exp(-min(745.0, max(0.0, delta) / max(temperature, self.minimum_temperature)))
        draw = self._random.random()
        return draw < probability, probability, draw, delta, component

    def _search_seed(self, global_state):
        """Compare legal unexecuted reinforcement choices before the search.

        A physical stall creates a proposal, not an irrevocable assignment.
        Compare its complete plan with a deferred-additions plan using the
        same decoder and lexicographic objective. Existing members remain fixed
        in both. This is ordinary seed selection, not a domain-specific move.
        """
        seed = super().schedule(global_state)
        tentative = seed.new_coalitions
        seed.pending_order = [int(item["target_id"]) for item in tentative] + seed.pending_order
        seed.pending_coalitions = {
            **{int(item["target_id"]): list(item["members"]) for item in tentative},
            **seed.pending_coalitions,
        }
        seed.new_coalitions = []
        proposed_decode = decode_plan(global_state, seed, self.estimator)
        choices = [("proposed", seed, proposed_decode)]
        if seed.reinforcements:
            deferred = copy_decision(seed)
            deferred.reinforcements = []
            deferred.pending_order = []
            deferred.pending_coalitions = {}
            # Rebuild the complete future plan so released proposal resources
            # can actually serve other tasks immediately.
            deferred = self._complete_future(global_state, deferred)
            for row in deferred.metadata.get("reinforcement_assessments", []):
                row["proposed_members"] = list(row.get("selected_members", []))
                row["selected_members"] = []
                if row["proposed_members"]:
                    row["decision"] = "deferred_by_global_lex"
            choices.append(("deferred", deferred, decode_plan(global_state, deferred, self.estimator)))
        selected, seed, _ = rank_objective_candidates(choices, objective=lambda item: item[2].objective,
            tie_break=lambda item: (sum(len(action["members"]) for action in item[1].reinforcements), item[0]))[0]
        seed.metadata["reinforcement_seed_selection"] = {
            "physical_time": float(global_state.get("time", 0.0)),
            "rule": "fixed_minimum_shortfall_epsilon_band_then_fewer_additions", "selected": selected,
            "reference_shortfall": min(item[2].objective.shortfall for item in choices),
            "candidates": [{"choice": name, "reinforcements": copy_decision(plan).reinforcements,
                            "objective": list(decoded.objective.as_tuple())}
                           for name, plan, decoded in choices],
            "existing_members_unchanged": True,
        }
        return seed

    def _dispatch_ready(self, global_state, plan, decoded):
        """Commit the ready, mutually disjoint IDLE coalitions from the search.

        Readiness also respects the decoded resource order. A later task cannot
        consume an idle member reserved by an earlier task that is still waiting
        for another busy member. The remaining full plan is reconsidered at the
        next real event; no predicted completion advances the physical clock.
        """
        return dispatch_ready_plan(global_state, plan, decoded)

    def schedule(self, global_state):
        best = self._search_seed(global_state)
        best_decode = decode_plan(global_state, best, self.estimator)
        initial_objective = best_decode.objective.as_tuple()
        current, current_decode = copy_decision(best), best_decode
        archive = [(copy_decision(best), best_decode, -1)]
        reference = best_decode.objective.shortfall
        band_members = 1
        temperature = self.initial_temperature
        risk_scale = max(1.0, float(global_state.get("config", {}).get("p_min", 0.8)) * len(best_decode.timings))
        time_scale = max(1.0, best_decode.makespan)
        initial_weights = {"destroy": self.destroy_weights, "repair": self.repair_weights}
        self.schedule_calls += 1
        history = []
        accepted = 0
        completed_iterations = 0
        for iteration in range(self.iterations if best.pending_order else 0):
            weights_before = {"destroy": self.destroy_weights, "repair": self.repair_weights}
            destroy, destroy_draw, destroy_probability = self._roulette(self.destroy_stats)
            repair, repair_draw, repair_probability = self._roulette(self.repair_stats)
            current_before, best_before = current_decode.objective, best_decode.objective
            partial, removed = getattr(self, destroy)(current, global_state)
            candidate = getattr(self, repair)(global_state, partial, removed)
            decoded = decode_plan(global_state, candidate, self.estimator)
            completed_iterations += 1
            changed = _plan_signature(candidate) != _plan_signature(current)
            accept, probability, draw, delta, component = self._sa_accept(
                current_decode.objective, decoded.objective, temperature, risk_scale, time_scale)
            previous_best = (best_decode.objective.as_tuple(), _plan_signature(best))
            archive.append((copy_decision(candidate), decoded, iteration))
            reference = min(item[1].objective.shortfall for item in archive)
            chosen_plan, chosen_decode, chosen_iteration = rank_objective_candidates(
                archive, objective=lambda item: item[1].objective,
                tie_break=lambda item: (_plan_signature(item[0]), item[2]))[0]
            best, best_decode = copy_decision(chosen_plan), chosen_decode
            archive_best_changed = previous_best != (best_decode.objective.as_tuple(), _plan_signature(best))
            best_improved = chosen_iteration == iteration and archive_best_changed
            band_members = sum(item[1].objective.shortfall <= reference + EPSILON_P + 1e-12 for item in archive)
            current_improved = decoded.objective < current_decode.objective
            if best_improved:
                outcome, score = "global_best", self.scores[0]
            elif current_improved:
                outcome, score = "current_improvement", self.scores[1]
            elif accept and changed:
                outcome, score = "accepted", self.scores[2]
            else:
                outcome, score = "unchanged" if not changed else "rejected", self.scores[3]
            if accept:
                current, current_decode = candidate, decoded
                accepted += 1
            self._reward(self.destroy_stats, destroy, score, accept, best_improved)
            self._reward(self.repair_stats, repair, score, accept, best_improved)
            history.append({
                "iteration": iteration, "event_index": self.schedule_calls,
                "physical_time": float(global_state.get("time", 0.0)),
                "destroy": destroy, "repair": repair, "removed_targets": list(removed),
                "repair_trace": candidate.metadata.get("repair_trace", []),
                "selection": {"destroy_draw": destroy_draw, "destroy_probability": destroy_probability,
                              "repair_draw": repair_draw, "repair_probability": repair_probability},
                "current_before": list(current_before.as_tuple()), "candidate": list(decoded.objective.as_tuple()),
                "current_after": list(current_decode.objective.as_tuple()), "best_before": list(best_before.as_tuple()),
                "best_after": list(best_decode.objective.as_tuple()), "changed": changed,
                "set_selection": "fixed_minimum_shortfall_epsilon_band",
                "reference_shortfall": reference, "band_members": band_members,
                "archive_best_changed": archive_best_changed,
                "accepted": accept, "outcome": outcome, "score": score,
                "temperature": temperature, "sa_probability": probability, "sa_draw": draw,
                "sa_delta": delta, "sa_component": component,
                "weights_before": weights_before,
                "weights_after": {"destroy": self.destroy_weights, "repair": self.repair_weights},
            })
            temperature = max(self.minimum_temperature, temperature * self.cooling_rate)
        decision = self._dispatch_ready(global_state, best, best_decode)
        validate_decision(global_state, decision, require_complete_plan=True)
        executable_decode = decode_plan(global_state, decision, self.estimator)
        decision.metadata.update({
            "scheduler": "GenericALNS", "operators": [*self.destroy_stats, *self.repair_stats],
            "algorithm_family": "generic_adaptive_lns", "adaptive_operator_weights": True,
            "destroy_operators": list(self.destroy_stats), "repair_operators": list(self.repair_stats),
            "acceptance": "simulated_annealing_lexicographic_components",
            "epsilon_p": EPSILON_P,
            "set_selection": "fixed_minimum_shortfall_epsilon_band",
            "reference_shortfall": reference, "band_members": band_members,
            "archive_candidates": len(archive), "best_scope": "seed_and_completed_search_iterations",
            "initial_operator_weights": initial_weights,
            "final_operator_weights": {"destroy": self.destroy_weights, "repair": self.repair_weights},
            "operator_statistics": {"destroy": {k: vars(v).copy() for k, v in self.destroy_stats.items()},
                                    "repair": {k: vars(v).copy() for k, v in self.repair_stats.items()}},
            "alns_operator_history": history,
            "search_scope": "all_unstarted_tasks", "dispatch_policy": "decoded_ready_idle_coalitions",
            "coalition_candidates": "nearest_earliest_arrival_ready_at_insertion_prefix",
            "iterations": completed_iterations, "accepted_moves": accepted,
            "seed": self.seed, "initial_objective": list(initial_objective),
            "optimized_order": list(best.pending_order),
            "search_objective": list(best_decode.objective.as_tuple()),
            "objective": list(executable_decode.objective.as_tuple()),
        })
        return decision
