"""Transparent rule baselines sharing the same constraints and decoder."""

from __future__ import annotations

from copy import deepcopy
from math import hypot
from typing import Any, Mapping, Sequence

from .base import BaseScheduler, ScheduleDecision
from .model_core import (
    AnalyticEfficacyEstimator,
    BaseEfficacyEstimator,
    DecodedSchedule,
    MAX_COALITION,
    MIN_COALITION,
    decode_plan,
    estimate_current_efficacy,
    estimated_travel_time,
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
    """Ordinary nearest/earliest-available candidate coalitions for greedy repair."""
    usvs, targets = state_maps(state)
    target = targets[int(tid)]
    by_distance = sorted(usvs, key=lambda uid: (_distance(usvs[uid], target), uid))
    rankings = [by_distance]
    if decoded is not None:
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


class NearestDistance(BaseScheduler):
    """Dispatch nearest idle USVs; add members until the risk proxy is sufficient.

    Current at-risk coalitions get nearest-idle reinforcements before a new task
    is started. The fixed-size and no-reinforcement baselines override these two
    choices while retaining the identical decoder and hard constraints.
    """

    allow_reinforcement = True
    fixed_size: int | None = None

    def __init__(self, estimator: BaseEfficacyEstimator | None = None):
        self.estimator = estimator or AnalyticEfficacyEstimator()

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
        threshold = float(state.get("config", {}).get("p_min", 0.8))
        if self.allow_reinforcement:
            active = [tid for tid, t in targets.items() if t.get("members") and not t.get("confirmed", False)]
            active.sort(key=lambda tid: (estimate_current_efficacy(state, tid, targets[tid]["members"], self.estimator).probability, tid))
            for tid in active:
                members = [int(i) for i in targets[tid]["members"]]
                added: list[int] = []
                while idle and len(members) < MAX_COALITION and estimate_current_efficacy(state, tid, members, self.estimator).probability < threshold:
                    uid = min(idle, key=lambda i: (_distance(usvs[i], targets[tid]), i))
                    idle.remove(uid)
                    members.append(uid)
                    added.append(uid)
                if added:
                    decision.reinforcements.append({"target_id": tid, "members": added})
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
            members = self._size_members(state, tid, ranking)
            prefix = len(decision.pending_order)
            decision.pending_order.append(tid)
            decision.pending_coalitions[tid] = members
            decoded = decode_plan(state, decision, self.estimator, previous=decoded, changed_from=prefix, require_complete_plan=False)
            waiting.remove(tid)
        validate_decision(state, decision, require_complete_plan=True)
        decision.metadata.update({
            "scheduler": type(self).__name__,
            "objective": list(decoded.objective.as_tuple()),
            "estimate_kind": "planning_surrogate",
            "physical_time_advanced": False,
        })
        return decision

    def schedule(self, global_state: Mapping[str, Any]) -> ScheduleDecision:
        return self._complete_future(global_state, self._immediate(global_state))


class Fixed3Parallel(NearestDistance):
    """Start as many disjoint nearest triples as possible; always use triples."""

    allow_reinforcement = False
    fixed_size = MIN_COALITION


class NoReinforcement(NearestDistance):
    """Use the same adaptive-size nearest rule but never add to active tasks."""

    allow_reinforcement = False


def copy_decision(decision: ScheduleDecision) -> ScheduleDecision:
    return deepcopy(decision)
