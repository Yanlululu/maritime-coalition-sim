"""Transparent rule baselines sharing the same constraints and decoder."""

from __future__ import annotations

from copy import deepcopy
from math import hypot, isfinite, pi
from typing import Any, Mapping, Sequence

from .base import BaseScheduler, ScheduleDecision
from .model_core import (
    AnalyticEfficacyEstimator,
    BaseEfficacyEstimator,
    DecodedSchedule,
    MAX_COALITION,
    MIN_COALITION,
    EPSILON_P,
    decode_plan,
    estimate_current_efficacy,
    estimated_travel_time,
    rank_objective_candidates,
    state_maps,
    validate_decision,
)


def _distance(usv: Mapping[str, Any], target: Mapping[str, Any]) -> float:
    a, b = usv.get("position", [0.0, 0.0]), target.get("position", [0.0, 0.0])
    return hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def _idle_ids(state: Mapping[str, Any]) -> list[int]:
    usvs, targets = state_maps(state)
    assigned = {int(uid) for t in targets.values() if not t.get("confirmed", False) for uid in t.get("members", [])}
    return sorted(uid for uid, u in usvs.items() if str(u.get("status", "IDLE")).upper() == "IDLE" and uid not in assigned)


def coalition_candidates(state, tid, *, decoded: DecodedSchedule | None = None, fixed_size: int | None = None) -> list[list[int]]:
    """Generic nearest, earliest-arrival and ready-resource candidate coalitions.

    ``decoded`` describes only the tasks before the proposed insertion. A
    ready-only ranking preserves feasible parallel choices even when waiting
    for a nearby busy vessel has a smaller individual arrival estimate.
    """
    usvs, targets = state_maps(state)
    target = targets[int(tid)]
    by_distance = sorted(usvs, key=lambda uid: (_distance(usvs[uid], target), uid))
    rankings = [by_distance]
    ready = set(_idle_ids(state))
    if decoded is not None:
        now = float(state.get("time", 0.0))
        ready.intersection_update(uid for uid, release in decoded.resource_release.items() if release <= now + 1e-9)
        by_available = sorted(
            usvs,
            key=lambda uid: (
                decoded.resource_release[uid] + estimated_travel_time(
                    state, usvs[uid], target, decoded.resource_positions[uid], decoded.resource_release[uid]
                ), uid,
            ),
        )
        if by_available != by_distance:
            rankings.append(by_available)
    by_ready = [uid for uid in by_distance if uid in ready]
    if len(by_ready) >= MIN_COALITION and by_ready not in rankings:
        rankings.append(by_ready)
    sizes = [fixed_size] if fixed_size is not None else range(MIN_COALITION, min(MAX_COALITION, len(usvs)) + 1)
    candidates: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    for ranking in rankings:
        for size in sizes:
            if size is None or size > len(ranking):
                continue
            members = ranking[:size]
            key = tuple(sorted(members))
            if key not in seen:
                seen.add(key)
                candidates.append(members)
    return candidates


def dispatch_ready_plan(state, plan, decoded, *, allowed_starts=None):
    """Dispatch a selected initial coalition atomically, or retain it in full.

    A busy selected member is never replaced by an arbitrary idle member, and
    having three idle vessels does not authorize a partial coalition dispatch.
    """
    result = copy_decision(plan)
    idle = set(_idle_ids(state))
    idle.difference_update(int(uid) for item in result.reinforcements for uid in item["members"])
    now = float(state.get("time", 0.0))
    result.new_coalitions, result.pending_order, result.pending_coalitions = [], [], {}
    waiting = []
    for tid in plan.pending_order:
        members = list(plan.pending_coalitions[tid])
        policy_wait = allowed_starts is not None and tid not in allowed_starts
        ready = decoded.timings[tid].dispatch_time <= now + 1e-9 and not policy_wait
        unavailable = sorted(set(members) - idle)
        if ready and not unavailable:
            result.new_coalitions.append({"target_id": tid, "members": members})
            idle.difference_update(members)
        else:
            result.pending_order.append(tid)
            result.pending_coalitions[tid] = members
            waiting.append({"target_id": tid, "members": members, "unavailable_members": unavailable,
                            "idle_count": len(idle), "planned_start": decoded.timings[tid].planned_start,
                            "wait_despite_idle_triple": len(idle) >= MIN_COALITION,
                            "reason": "attention_idle_preference" if policy_wait else "selected_crew_not_fully_released" if unavailable else "planned_resource_predecessor"})
    result.metadata.update(wait_for_crew=waiting, wait_for_crew_count=len(waiting),
                           initial_coalition_policy="wait_for_full_selected_crew")
    validate_decision(state, result, require_complete_plan=True)
    return result


class NearestDistance(BaseScheduler):
    """Nearest-task planning with complete initial 3..6-member coalitions.

    Current at-risk coalitions get nearest-idle reinforcements before a new task
    is started. The fixed-size and no-reinforcement baselines override these two
    choices while retaining the identical decoder and hard constraints.
    """

    allow_reinforcement = True
    fixed_size: int | None = None

    def __init__(self, estimator: BaseEfficacyEstimator | None = None):
        self.estimator = estimator or AnalyticEfficacyEstimator()
        if getattr(self.estimator, "time_origin", "last_arrival") != "last_arrival":
            raise ValueError("v1.2 baselines require last_arrival. Use ThesisScheduler for dispatch durations.")

    def _difficulty(self, state, tid, members):
        """Use observed service progress as well as the planning risk estimate."""
        _, targets = state_maps(state)
        target = targets[tid]
        config = state.get("config", {})
        now = float(state.get("time", 0.0))
        started = target.get("started_at")
        age = max(0.0, now - float(started)) if started is not None else 0.0
        required = max(1e-6, float(target.get("T_hold", config.get("T_hold", 10.0))))
        hold = max(0.0, float(target.get("hold", 0.0)))
        effective = len(set(int(i) for i in target.get("effective", [])) & set(members))
        gap = float(target.get("max_gap", 2.0 * pi))
        gap_limit = float(config.get("phi_gap_max", 160.0 * pi / 180.0))
        resets = int(target.get("hold_resets", 0))
        estimate = estimate_current_efficacy(state, tid, members, self.estimator)
        reasons = []
        if estimate.probability < float(config.get("p_min", 0.8)):
            reasons.append("predicted_risk")
        valid_now = effective >= MIN_COALITION and gap <= gap_limit
        progressing = valid_now and hold >= float(config.get("reinforcement_progress_fraction", 0.5)) * required
        stalled = age >= float(config.get("reinforcement_stall_s", 2.0 * required))
        tried_service = effective > 0 or resets > 0 or hold > 0.0
        if not progressing:
            if resets >= int(config.get("reinforcement_reset_threshold", 1)):
                reasons.append("observed_hold_resets")
            if stalled and tried_service and effective < MIN_COALITION:
                reasons.append("insufficient_effective_members")
            if stalled and tried_service and gap > gap_limit:
                reasons.append("angular_gap_stall")
            if stalled and valid_now and hold <= 0.0:
                reasons.append("holding_stall")
        physical_reasons = [r for r in reasons if r != "predicted_risk"]
        physical_budget = max(1, MIN_COALITION - effective) if physical_reasons else 0
        return {"target_id": tid, "probability": float(estimate.probability), "service_time": float(estimate.service_time),
                "members": len(members), "effective": effective, "hold": hold, "hold_required": required,
                "max_gap": gap, "gap_limit": gap_limit, "hold_resets": resets, "active_age_s": age,
                "valid_now": valid_now, "reasons": reasons, "physical_budget": physical_budget}

    def risk_assessment(self, state):
        """Event-loop hook; physical difficulty is actionable when help is idle."""
        _, targets = state_maps(state)
        can_help = bool(_idle_ids(state)) and self.allow_reinforcement
        risks = []
        for tid, target in targets.items():
            if target.get("confirmed", False) or not target.get("members"):
                continue
            detail = self._difficulty(state, tid, target["members"])
            actionable_reasons = [reason for reason in detail["reasons"]
                                  if reason == "predicted_risk" or (can_help and len(target["members"]) < MAX_COALITION)]
            if actionable_reasons:
                risks.append({**detail, "reasons": actionable_reasons})
        return risks

    def _reinforce(self, state, decision, idle):
        usvs, targets = state_maps(state)
        now = float(state.get("time", 0.0))
        threshold = float(state.get("config", {}).get("p_min", 0.8))
        assessments = []
        active = [tid for tid, t in targets.items() if t.get("members") and not t.get("confirmed", False)]
        initial = {tid: self._difficulty(state, tid, targets[tid]["members"]) for tid in active}
        active.sort(key=lambda tid: (-bool(initial[tid]["physical_budget"]), initial[tid]["probability"], tid))
        for tid in active:
            members = [int(i) for i in targets[tid]["members"]]
            detail = initial[tid]
            if not detail["reasons"] or len(members) >= MAX_COALITION:
                continue
            added, candidate_log = [], []
            physical_budget = detail["physical_budget"]
            while idle and len(members) < MAX_COALITION:
                before = estimate_current_efficacy(state, tid, members, self.estimator)
                if before.probability >= threshold and len(added) >= physical_budget:
                    break
                options = []
                deadline = targets[tid].get("deadline")
                remaining_deadline = float(deadline) - now if deadline is not None and isfinite(float(deadline)) else None
                for uid in idle:
                    eta = estimated_travel_time(state, usvs[uid], targets[tid], usvs[uid].get("position", [0.0, 0.0]), now)
                    record = {"usv_id": uid, "estimated_arrival_delay_s": eta}
                    if remaining_deadline is not None and eta + max(0.0, detail["hold_required"] - detail["hold"]) > remaining_deadline:
                        candidate_log.append({**record, "eligible": False, "reason": "arrives_too_late_for_deadline"})
                        continue
                    if detail["valid_now"] and detail["hold"] > 0.0 and eta >= detail["hold_required"] - detail["hold"]:
                        candidate_log.append({**record, "eligible": False, "reason": "arrives_after_current_hold_would_finish"})
                        continue
                    configured_limit = state.get("config", {}).get("reinforcement_max_eta_s")
                    if configured_limit is not None and eta > float(configured_limit):
                        candidate_log.append({**record, "eligible": False, "reason": "exceeds_configured_arrival_limit"})
                        continue
                    after = estimate_current_efficacy(state, tid, [*members, uid], self.estimator)
                    gain = float(after.probability - before.probability)
                    service_gain = float(before.service_time - after.service_time)
                    physical_help = len(added) < physical_budget
                    useful = gain > 1e-8 or service_gain > 1e-8 or physical_help
                    record.update(eligible=useful, probability_before=float(before.probability),
                                  probability_after=float(after.probability), probability_gain=gain,
                                  remaining_service_gain_s=service_gain,
                                  reason="observed_coverage_support" if physical_help else "predicted_marginal_gain" if useful else "no_predicted_gain")
                    candidate_log.append(record)
                    if useful:
                        options.append((eta, -gain, uid))
                if not options:
                    break
                _, _, uid = min(options)
                idle.remove(uid)
                members.append(uid)
                added.append(uid)
            assessments.append({**detail, "selected_members": added, "candidates": candidate_log,
                                "physical_time": now, "decision": "reinforce" if added else "no_arrivable_help"})
            if added:
                decision.reinforcements.append({"target_id": tid, "members": added})
        decision.metadata["reinforcement_assessments"] = assessments

    def _size_members(self, state, tid: int, ranking: Sequence[int]) -> list[int]:
        members = list(ranking[:self.fixed_size or MIN_COALITION])
        if self.fixed_size is not None:
            return members
        threshold = float(state.get("config", {}).get("p_min", 0.8))
        for uid in ranking[len(members):MAX_COALITION]:
            if estimate_current_efficacy(state, tid, members, self.estimator).probability >= threshold:
                break
            members.append(int(uid))
        return members

    def _immediate(self, state: Mapping[str, Any]) -> ScheduleDecision:
        usvs, targets = state_maps(state)
        idle = _idle_ids(state)
        decision = ScheduleDecision()
        if self.allow_reinforcement:
            self._reinforce(state, decision, idle)
        waiting = {tid for tid, t in targets.items() if not t.get("confirmed", False) and not t.get("members")}
        while len(idle) >= MIN_COALITION and waiting:
            tid = min(waiting, key=lambda j: (sum(sorted(_distance(usvs[i], targets[j]) for i in idle)[:MIN_COALITION]), j))
            ranking = sorted(idle, key=lambda i: (_distance(usvs[i], targets[tid]), i))
            members = self._size_members(state, tid, ranking)
            decision.new_coalitions.append({"target_id": tid, "members": members})
            idle = [i for i in idle if i not in members]
            waiting.remove(tid)
        return decision

    def _complete_future(self, state: Mapping[str, Any], decision: ScheduleDecision) -> ScheduleDecision:
        usvs, targets = state_maps(state)
        if any(not t.get("confirmed", False) for t in targets.values()) and len(usvs) < MIN_COALITION:
            raise ValueError("At least 3 USVs are required to plan an unconfirmed target.")
        assigned = {int(item["target_id"]) for item in decision.new_coalitions}
        waiting = {tid for tid, t in targets.items() if not t.get("confirmed", False) and not t.get("members") and tid not in assigned}
        decoded = decode_plan(state, decision, self.estimator, require_complete_plan=False)
        while waiting:
            # Distance is evaluated at the predecessor's estimated endpoint;
            # release times break ties in favor of a useful early dispatch.
            def rank_target(tid):
                xy = targets[tid].get("position", [0.0, 0.0])
                distances = sorted(hypot(decoded.resource_positions[i][0] - xy[0], decoded.resource_positions[i][1] - xy[1]) for i in usvs)
                return sum(distances[:MIN_COALITION]), tid

            tid = min(waiting, key=rank_target)
            ranking = sorted(usvs, key=lambda uid: (
                decoded.resource_release[uid] + estimated_travel_time(state, usvs[uid], targets[tid], decoded.resource_positions[uid], decoded.resource_release[uid]), uid
            ))
            prefix = len(decision.pending_order)
            sizes = [self.fixed_size] if self.fixed_size is not None else range(MIN_COALITION, min(MAX_COALITION, len(ranking)) + 1)
            choices = []
            for size in sizes:
                proposal = copy_decision(decision)
                proposal.pending_order.append(tid)
                proposal.pending_coalitions[tid] = list(ranking[:size])
                prediction = decode_plan(state, proposal, self.estimator, previous=decoded,
                                         changed_from=prefix, require_complete_plan=False)
                choices.append((prediction.objective, size, proposal, prediction))
            reference = min(option[0].shortfall for option in choices)
            _, _, decision, decoded = rank_objective_candidates(
                choices, objective=lambda option: option[0], tie_break=lambda option: option[1])[0]
            decision.metadata.setdefault("coalition_selection", []).append({
                "target_id": tid, "reference_shortfall": reference,
                "band_members": sum(option[0].shortfall <= reference + EPSILON_P + 1e-12 for option in choices)})
            waiting.remove(tid)
        validate_decision(state, decision, require_complete_plan=True)
        decision.metadata.update({
            "scheduler": type(self).__name__,
            "objective": list(decoded.objective.as_tuple()),
            "estimate_kind": "planning_surrogate",
            "efficacy_estimator": type(self.estimator).__name__,
            "efficacy_calibration": deepcopy(getattr(self.estimator, "calibration_identity", None)),
            "physical_time_advanced": False,
            "epsilon_p": EPSILON_P,
            "set_selection": "fixed_minimum_shortfall_epsilon_band",
        })
        return decision

    def schedule(self, global_state: Mapping[str, Any]) -> ScheduleDecision:
        decision = ScheduleDecision()
        if self.allow_reinforcement:
            self._reinforce(global_state, decision, _idle_ids(global_state))
        plan = self._complete_future(global_state, decision)
        return dispatch_ready_plan(global_state, plan, decode_plan(global_state, plan, self.estimator))


class Fixed3Parallel(NearestDistance):
    """Start as many disjoint nearest triples as possible; always use triples."""

    allow_reinforcement = False
    fixed_size = MIN_COALITION

    def schedule(self, global_state):
        # The declared parallel-triples baseline keeps its immediate idle rule.
        return self._complete_future(global_state, self._immediate(global_state))


class NoReinforcement(NearestDistance):
    """Choose full initial crews of 3..6, including waiting; never augment later."""

    allow_reinforcement = False


def copy_decision(decision: ScheduleDecision) -> ScheduleDecision:
    return deepcopy(decision)
