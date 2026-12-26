"""Hard constraints and a nonphysical, replaceable scheduling surrogate.

The analytic estimator below is an uncalibrated foundation placeholder. Its
probabilities and completion times are planning estimates, not success labels
or known task durations. Only the environment may advance physical time.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from copy import deepcopy
from functools import total_ordering
from math import fsum, hypot, isfinite
from typing import Any, Mapping, Sequence

from .base import ScheduleDecision

MIN_COALITION = 3
MAX_COALITION = 6
EPSILON_P = 0.01  # Preregistered reliability tolerance, not a tunable ranking knob.


@dataclass(frozen=True)
class ConstraintIssue:
    code: str
    message: str
    target_id: int | None = None
    usv_id: int | None = None


class ConstraintViolation(ValueError):
    def __init__(self, issues: Sequence[ConstraintIssue]):
        self.issues = list(issues)
        super().__init__("; ".join(f"{i.code}: {i.message}" for i in issues))


def state_maps(state: Mapping[str, Any]) -> tuple[dict[int, Any], dict[int, Any]]:
    return (
        {int(u["id"]): u for u in state.get("usvs", [])},
        {int(t["id"]): t for t in state.get("targets", [])},
    )


def _decision(value: ScheduleDecision | Mapping[str, Any]) -> ScheduleDecision:
    return value if isinstance(value, ScheduleDecision) else ScheduleDecision.from_dict(value)


def _members(target: Mapping[str, Any]) -> list[int]:
    return [int(i) for i in target.get("members", [])]


def check_hard_constraints(
    state: Mapping[str, Any],
    decision: ScheduleDecision | Mapping[str, Any],
    *,
    require_complete_plan: bool = False,
) -> list[ConstraintIssue]:
    """Validate current exclusivity, irreversible service, and future coalitions.

    Future tasks may share USVs. Their non-overlap is enforced by the decoder,
    rather than incorrectly treating a future plan as simultaneous assignment.
    """
    d = _decision(decision)
    usvs, targets = state_maps(state)
    issues: list[ConstraintIssue] = []
    occupied: dict[int, int] = {}
    active: dict[int, list[int]] = {}

    def issue(code: str, message: str, tid: int | None = None, uid: int | None = None) -> None:
        issues.append(ConstraintIssue(code, message, tid, uid))

    for tid, target in targets.items():
        if target.get("confirmed", False):
            continue
        members = _members(target)
        if members:
            active[tid] = members[:]
            if not MIN_COALITION <= len(members) <= MAX_COALITION:
                issue("COALITION_SIZE", "An active coalition must contain 3 to 6 USVs.", tid)
        for uid in members:
            if uid not in usvs:
                issue("UNKNOWN_USV", "An active coalition references an unknown USV.", tid, uid)
            if uid in occupied:
                issue("CURRENT_MUTEX", "A USV belongs to more than one current assignment.", tid, uid)
            occupied[uid] = tid
    # A busy status is also authoritative even if a malformed snapshot omitted
    # that USV from its target's member list.
    for uid, usv in usvs.items():
        if str(usv.get("status", "IDLE")).upper() in {"APPROACHING", "ENGAGED"}:
            tid = int(usv.get("target_id", -1))
            if uid in occupied and occupied[uid] != tid:
                issue("CURRENT_MUTEX", "USV and target assignments disagree.", tid, uid)
            occupied.setdefault(uid, tid)

    immediate_used: set[int] = set()
    new_ids: set[int] = set()
    reinforcement_ids: set[int] = set()
    for kind, additions in (("new", d.new_coalitions), ("reinforcement", d.reinforcements)):
        for item in additions:
            if not isinstance(item, Mapping) or "target_id" not in item or "members" not in item:
                issue("MALFORMED_ASSIGNMENT", "Assignments need target_id and members.")
                continue
            tid = int(item["target_id"])
            members = [int(i) for i in item["members"]]
            target = targets.get(tid)
            seen = new_ids if kind == "new" else reinforcement_ids
            if tid in seen:
                issue("DUPLICATE_TARGET", "A target occurs twice in the same immediate action.", tid)
            seen.add(tid)
            if target is None:
                issue("UNKNOWN_TARGET", "An assignment references an unknown target.", tid)
            elif target.get("confirmed", False):
                issue("CONFIRMED_TARGET", "A confirmed target cannot be assigned again.", tid)
            if kind == "new":
                if tid in active:
                    issue("NO_WITHDRAWAL", "An active coalition cannot be replaced; use reinforcement.", tid)
                if not MIN_COALITION <= len(members) <= MAX_COALITION:
                    issue("COALITION_SIZE", "A new coalition must contain 3 to 6 USVs.", tid)
            else:
                if tid not in active:
                    issue("NOT_ACTIVE", "Only an existing active coalition may be reinforced.", tid)
                if not members:
                    issue("EMPTY_REINFORCEMENT", "A reinforcement must add at least one USV.", tid)
                if len(active.get(tid, [])) + len(members) > MAX_COALITION:
                    issue("COALITION_SIZE", "Reinforcement cannot grow a coalition beyond 6 USVs.", tid)
            for uid in members:
                if uid not in usvs:
                    issue("UNKNOWN_USV", "An assignment references an unknown USV.", tid, uid)
                elif str(usvs[uid].get("status", "IDLE")).upper() != "IDLE":
                    issue("NOT_IDLE", "An immediate assignment can use only IDLE USVs.", tid, uid)
                if uid in occupied:
                    issue("NO_WITHDRAWAL", "An assigned USV cannot be removed before confirmation.", tid, uid)
                if uid in immediate_used:
                    issue("CURRENT_MUTEX", "Immediate additions must be mutually disjoint.", tid, uid)
                immediate_used.add(uid)

    future_order = [int(i) for i in d.pending_order]
    future_coalitions = {int(k): v for k, v in d.pending_coalitions.items()}
    if len(future_order) != len(set(future_order)):
        issue("DUPLICATE_TARGET", "A target occurs twice in pending_order.")
    if set(future_order) != set(future_coalitions):
        issue("PLAN_KEYS", "pending_order and pending_coalitions must have identical target IDs.")
    for tid, members_raw in future_coalitions.items():
        members = [int(i) for i in members_raw]
        if tid not in targets:
            issue("UNKNOWN_TARGET", "The future plan references an unknown target.", tid)
        elif targets[tid].get("confirmed", False):
            issue("CONFIRMED_TARGET", "The future plan contains a confirmed target.", tid)
        if tid in active or tid in new_ids:
            issue("NO_WITHDRAWAL", "Active or newly started tasks cannot be replaced in a future plan.", tid)
        if not MIN_COALITION <= len(members) <= MAX_COALITION:
            issue("COALITION_SIZE", "Every future coalition must contain 3 to 6 USVs.", tid)
        if len(members) != len(set(members)):
            issue("DUPLICATE_MEMBER", "A coalition must contain distinct USVs.", tid)
        for uid in members:
            if uid not in usvs:
                issue("UNKNOWN_USV", "The future plan references an unknown USV.", tid, uid)
    if require_complete_plan:
        remaining = {tid for tid, t in targets.items() if not t.get("confirmed", False)}
        if set(future_order) != remaining - set(active) - new_ids:
            issue("INCOMPLETE_PLAN", "The future plan must cover every remaining unstarted target.")
    return issues


def validate_decision(
    state: Mapping[str, Any],
    decision: ScheduleDecision | Mapping[str, Any],
    *,
    require_complete_plan: bool = False,
) -> None:
    issues = check_hard_constraints(state, decision, require_complete_plan=require_complete_plan)
    if issues:
        raise ConstraintViolation(issues)


@dataclass(frozen=True)
class EfficacyEstimate:
    probability: float
    service_time: float | None
    diagnostics: Mapping[str, Any] = field(default_factory=dict)


class BaseEfficacyEstimator(ABC):
    """Success probability and conditional service time in seconds.

    The historical analytic and calibrated estimators use 'last_arrival'.
    An end-to-end estimator must declare time_origin = "dispatch":
    its service_time starts at the current decision (active task) or the
    planned dispatch (new task), including approach and holding. It receives
    a detached, post-decision coalition view in ID order. Its arrival_times
    are diagnostic only, never an extra delay or a prerequisite for release.
    Return service_time=None or diagnostics['conditional_time_defined']=False
    when no reliable conditional duration exists. In this mode invalid plans
    have no numeric objective and must be excluded before final selection.
    """

    time_origin = "last_arrival"

    @abstractmethod
    def estimate(
        self,
        global_state: Mapping[str, Any],
        target_id: int,
        members: Sequence[int],
        *,
        start_time: float,
        arrival_times: Mapping[int, float],
    ) -> EfficacyEstimate:
        raise NotImplementedError

    def cache_key(self) -> Any:
        """Override when parameters change; mutable estimators must invalidate caches."""
        return id(self)


def nominal_usv_speed(state: Mapping[str, Any], usv: Mapping[str, Any]) -> float:
    config = state.get("config", {})
    speed = usv.get("max_speed", config.get("usv_max_speed", config.get("v_max", 3.0)))
    return max(0.1, float(speed))


def target_motion_features(state, target, members):
    """Observable physical motion descriptors; no capped categorical agility.

    The environment applies L_agi * target.agility to target speed and turn
    bounds. Keep that same unit convention in planning, including multipliers
    above one. Ratios are dimensionless; turn_over_hold is radians per hold.
    """
    usvs, _ = state_maps(state)
    config = state.get("config", {})
    scale = max(0.0, float(config.get("L_agi", 1.0))) * max(0.0, float(target.get("agility", 1.0)))
    vessel_speed = sum(nominal_usv_speed(state, usvs[int(uid)]) for uid in members) / max(1, len(members))
    observed_speed = hypot(*target.get("velocity", [0.0, 0.0]))
    effective_speed = max(observed_speed, max(0.0, float(target.get("max_speed", observed_speed))) * scale)
    effective_turn = max(0.0, float(target.get("max_turn_rate", 0.0))) * scale
    required_hold = max(0.0, float(target.get("T_hold", config.get("T_hold", 10.0))))
    return {"effective_max_speed": effective_speed, "effective_max_turn_rate": effective_turn,
            "vessel_nominal_speed": vessel_speed, "speed_ratio": effective_speed / max(vessel_speed, 0.1),
            "turn_over_hold": effective_turn * required_hold}


class AnalyticEfficacyEstimator(BaseEfficacyEstimator):
    """Transparent, uncalibrated placeholder; no learned or hidden weights.

    More members and speed margin increase the uncalibrated proxy. Effective
    angular travel during a hold and late arrival decrease it. Remaining hold /
    proxy estimates service with retry overhead. A fitted size/motion estimator
    can overturn this placeholder's size ranking using development observations.
    These values must not be reported as measured success probabilities.
    """

    def estimate(self, global_state, target_id, members, *, start_time, arrival_times):
        usvs, targets = state_maps(global_state)
        target = targets[int(target_id)]
        motion = target_motion_features(global_state, target, members)
        margin = max(-1.0, min(1.0, 1.0 - motion["speed_ratio"]))
        turn_burden = motion["turn_over_hold"] / (1.0 + motion["turn_over_hold"])
        probability = 0.42 + 0.065 * len(members) + 0.20 * margin - 0.12 * turn_burden
        deadline = target.get("deadline")
        if deadline is not None and isfinite(float(deadline)):
            horizon = max(1.0, float(deadline) - float(global_state.get("time", 0.0)))
            probability -= 0.15 * max(0.0, start_time - float(deadline)) / horizon
        probability = max(0.02, min(0.99, probability))
        hold_required = max(0.0, float(target.get("T_hold", global_state.get("config", {}).get("T_hold", 10.0))))
        remaining_hold = max(0.0, hold_required - float(target.get("hold", 0.0)))
        return EfficacyEstimate(
            probability=probability,
            service_time=remaining_hold / max(0.2, probability),
            diagnostics={"kind": "analytic_placeholder", "calibrated": False, "remaining_hold": remaining_hold,
                         "motion_features": motion},
        )

    def cache_key(self):
        return (type(self).__module__, type(self).__qualname__, 2)


def compare_objectives(left, right, epsilon_p=EPSILON_P):
    """Pairwise epsilon reliability comparison, then estimated makespan.

    This is a tolerance comparison, not a claim of a strict weak ordering of
    arbitrary triples. SA compares each candidate to its fixed current plan;
    finite candidate sets use rank_objective_candidates instead.
    The preregistered epsilon cannot be changed through scenario configuration.
    """
    if epsilon_p != EPSILON_P:
        raise ValueError("v1.2 fixes epsilon_p at 0.01.")
    difference = left.shortfall - right.shortfall
    if abs(difference) > epsilon_p + 1e-12:
        return -1 if difference < 0 else 1
    if left.makespan != right.makespan:
        return -1 if left.makespan < right.makespan else 1
    return (difference > 0) - (difference < 0)


def rank_objective_candidates(candidates, *, objective=lambda item: item, tie_break=lambda item: ()):
    """Order a finite candidate set using one fixed minimum-risk reference.

    Pairwise epsilon preference is non-transitive, so it must not be passed to
    sorted/min as a global ordering. Here the set's minimum shortfall is fixed;
    candidates at most epsilon above it rank by makespan, then exact shortfall.
    Candidates outside that band follow in exact risk/time order. This is an
    explicitly different *set selection* rule, not a pairwise equivalence claim.
    A canonical tie_break makes the result independent of enumeration order.
    """
    candidates = list(candidates)
    if not candidates:
        return []
    reference = min(objective(item).shortfall for item in candidates)
    def key(item):
        value = objective(item)
        if value.shortfall <= reference + EPSILON_P + 1e-12:
            return (0, value.makespan, value.shortfall, tie_break(item))
        return (1, value.shortfall, value.makespan, tie_break(item))
    return sorted(candidates, key=key)


@total_ordering
@dataclass(frozen=True)
class LexicographicObjective:
    """Risk differences exceeding epsilon_p precede estimated makespan."""

    shortfall: float
    makespan: float

    def as_tuple(self) -> tuple[float, float]:
        return self.shortfall, self.makespan

    def __lt__(self, other):
        if not isinstance(other, LexicographicObjective):
            return NotImplemented
        return compare_objectives(self, other) < 0


def lexicographic_objective(probabilities: Sequence[float], makespan: float, p_min: float) -> LexicographicObjective:
    return LexicographicObjective(fsum(max(0.0, float(p_min) - float(p)) for p in probabilities), float(makespan))


@dataclass(frozen=True, order=True)
class DispatchObjective:
    """Search order only. Use RoundArchive.select for the final tolerance rule."""

    shortfall: float
    makespan: float

    def as_tuple(self):
        return self.shortfall, self.makespan


@dataclass(frozen=True)
class TaskTiming:
    target_id: int
    members: tuple[int, ...]
    dispatch_time: float | None
    start_time: float | None
    completion_time: float | None
    release_time: float | None
    probability: float | None
    arrival_times: Mapping[int, float]
    is_active: bool
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    planned_start: float | None = None
    nominal_state: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @property
    def release_states(self):
        """Forecast by member ID. Empty for unsupported or historical estimates."""
        return self.nominal_state.get("release_states", {})


@dataclass
class DecoderSnapshot:
    release_times: dict[int, float | None]
    positions: dict[int, tuple[float, float] | None]
    timings: dict[int, TaskTiming]
    resource_states: dict[int, dict] = field(default_factory=dict)


@dataclass
class DecodedSchedule:
    timings: dict[int, TaskTiming]
    pending_order: tuple[int, ...]
    objective: LexicographicObjective | DispatchObjective | None
    resource_release: dict[int, float | None]
    resource_positions: dict[int, tuple[float, float] | None]
    reused_prefix: int = 0
    recomputed_tasks: int = 0
    _snapshots: list[DecoderSnapshot] = field(default_factory=list, repr=False)
    _state_key: Any = field(default=None, repr=False)
    _current_key: Any = field(default=None, repr=False)
    _plan_key: tuple[Any, ...] = field(default_factory=tuple, repr=False)
    _estimator_key: Any = field(default=None, repr=False)
    resource_states: dict[int, dict] = field(default_factory=dict)
    invalid_reasons: dict[int, str] = field(default_factory=dict)
    remaining_makespan: float | None = None
    batch_makespan: float | None = None

    @property
    def valid_for_selection(self) -> bool:
        return self.objective is not None and not self.invalid_reasons

    @property
    def makespan(self) -> float | None:
        return self.objective.makespan if self.objective is not None else None


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return tuple(sorted((str(k), _freeze(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    if hasattr(value, "tolist"):
        return _freeze(value.tolist())
    return value


def projected_target_position(state: Mapping[str, Any], target: Mapping[str, Any], when: float) -> tuple[float, float]:
    """Constant-velocity planning approximation; never writes a target position."""
    dt = max(0.0, when - float(state.get("time", 0.0)))
    xy = target.get("position", [0.0, 0.0])
    velocity = target.get("velocity", [0.0, 0.0])
    return float(xy[0]) + dt * float(velocity[0]), float(xy[1]) + dt * float(velocity[1])


class NominalStatePredictor:
    """Pure current-observable constant-velocity planning view.

    No World, target motion model, RNG state, rollout or future observations are
    consulted. Prior decoded release poses are estimates supplied by the plan.
    Only this detached nominal dict receives a future timestamp.
    """

    def predict(self, state, when, *, positions=None, position_times=None, release_states=None):
        now = float(state.get("time", 0.0))
        when = max(now, float(when))
        view = deepcopy(dict(state))
        view["time"] = when
        for target in view.get("targets", []):
            target["position"] = list(projected_target_position(state, target, when))
            deadline = target.get("deadline")
            if deadline is not None:
                target["remaining_deadline_s"] = max(0.0, float(deadline) - when)
        for usv in view.get("usvs", []):
            uid = int(usv["id"])
            if release_states and uid in release_states:
                for key in ("heading", "velocity", "body_velocity"):
                    usv[key] = deepcopy(release_states[uid][key])
            position = (positions or {}).get(uid, usv.get("position", [0.0, 0.0]))
            origin = (position_times or {}).get(uid, now)
            velocity = usv.get("velocity", [0.0, 0.0])
            delta = max(0.0, when - float(origin))
            usv["position"] = [float(position[k]) + delta * float(velocity[k]) for k in range(2)]
        view["nominal_state"] = {"source_time": now, "planned_start": when,
                                 "prediction": "current_observable_constant_velocity", "physical_time_advanced": False}
        return view


def estimated_travel_time(state, usv, target, position, dispatch_time) -> float:
    target_xy = projected_target_position(state, target, dispatch_time)
    distance = max(0.0, hypot(position[0] - target_xy[0], position[1] - target_xy[1]) - float(target.get("radius", 0.0)))
    speed = nominal_usv_speed(state, usv)
    target_speed = hypot(*target.get("velocity", [0.0, 0.0]))
    # This is a bounded approximation, not an intercept solution for an agile target.
    closing_speed = max(speed * 0.25, speed - target_speed)
    return distance / closing_speed


def _time_origin(estimator):
    origin = getattr(estimator, "time_origin", "last_arrival")
    if origin not in ("last_arrival", "dispatch"):
        raise ValueError("Estimator time_origin must be 'last_arrival' or 'dispatch'.")
    return origin


def _remaining_budget(target, config, now):
    limits = [float(value) for value in (target.get("deadline"), config.get("horizon"))
              if value is not None]
    return max(0.0, min(limits) - now) if limits else None


def _candidate_view(state, tid, members):
    """Project only the focal task; never carry stale predecessor assignments.

    State positions and time have already been projected to dispatch for
    future tasks. Use the physical environment's exact annulus/gap convention
    without advancing a World. IDs in this view need not be contiguous.
    """
    import numpy as np
    from env.geometry import coverage
    from env.world import DEFAULT_CONFIG

    usvs, targets = state_maps(state)
    target = deepcopy(targets[tid])
    prior = set(_members(target))
    if not prior.issubset(members) or target.get("confirmed", False):
        raise ValueError("A candidate cannot withdraw active members or reopen a confirmed task.")
    now = float(state.get("time", 0.0))
    config = deepcopy(state.get("config", {}))
    crew = [deepcopy(usvs[uid]) for uid in members]
    relative = np.asarray([u["position"] for u in crew]) - np.asarray(target["position"])
    _, effective, gap = coverage(
        relative, *(float(config.get(key, DEFAULT_CONFIG[key]))
                    for key in ("r_min", "r_max", "phi_gap_max")))
    for u, engaged in zip(crew, effective):
        new = int(u["id"]) not in prior
        status = "ENGAGED" if engaged else "APPROACHING"
        if new or u.get("status") != status:
            u["status_since"] = now
        reinforcing = bool(prior) if new else bool(u.get("reinforcement", False))
        u.update(target_id=tid, status=status, reinforcement=reinforcing and not engaged)
    if not prior:
        target.update(started_at=now, hold=0.0, hold_resets=0)
    target.update(members=list(members), max_gap=gap, planned_start=now,
                  effective=[uid for uid, engaged in zip(members, effective) if engaged])
    budget = _remaining_budget(target, config, now)
    if budget is not None:
        target["remaining_deadline_s"] = budget
    return {"time": now, "config": config, "usvs": crew, "targets": [target],
            "n_usv": len(crew), "n_targets": 1, "active_target_ids": [tid]}


def _estimate_task(state, tid, members, estimator, origin):
    if origin == "dispatch":
        members = sorted(map(int, members))
        state = _candidate_view(state, tid, members)
    usvs, targets = state_maps(state)
    now = float(state.get("time", 0.0))
    target = targets[tid]
    effective = set(int(i) for i in target.get("effective", []))
    arrivals = {
        int(uid): now if int(uid) in effective else now + estimated_travel_time(
            state, usvs[int(uid)], target, usvs[int(uid)].get("position", [0.0, 0.0]), now
        )
        for uid in members
    }
    start = now if origin == "dispatch" else max(arrivals.values(), default=now)
    if origin == "dispatch":
        budget = target.get("remaining_deadline_s", float("inf"))
        required = float(target.get("T_hold", state["config"].get("T_hold", 0.0)))
        hold_left = max(0.0, required - float(target.get("hold", 0.0)))
        if budget <= 0.0 or budget + 1e-9 < hold_left:
            return EfficacyEstimate(0.0, None, {
                "insufficient_time": True, "conditional_time_defined": False,
                "invalid_reason": "expired" if budget <= 0.0 else "insufficient_hold_budget",
            }), start, arrivals
    estimate = estimator.estimate(state, tid, members, start_time=start, arrival_times=arrivals)
    if not 0.0 <= float(estimate.probability) <= 1.0:
        raise ValueError("Efficacy estimators must return a finite probability in [0, 1].")
    if origin == "dispatch":
        diagnostics = dict(estimate.diagnostics)
        reason = diagnostics.get("invalid_reason")
        duration = estimate.service_time
        if not reason:
            if not estimate.probability:
                reason = "zero_success_probability"
            elif duration is None or not diagnostics.get("conditional_time_defined", True):
                reason = "unsupported_conditional_time"
            elif not isfinite(float(duration)) or float(duration) <= 0.0:
                reason = "invalid_duration"
            elif float(duration) + 1e-9 < hold_left:
                reason = "shorter_than_remaining_hold"
            elif float(duration) > budget + 1e-9:
                reason = "beyond_deadline"
        if reason:
            diagnostics.update(conditional_time_defined=False, invalid_reason=reason)
            return EfficacyEstimate(estimate.probability, None, diagnostics), start, arrivals
    elif estimate.service_time is None or not isfinite(float(estimate.service_time)) or float(estimate.service_time) < 0.0:
        raise ValueError("Efficacy estimators must return a finite nonnegative remaining service_time.")
    return estimate, start, arrivals


def estimate_current_efficacy(state, target_id, members, estimator=None) -> EfficacyEstimate:
    estimator = estimator or AnalyticEfficacyEstimator()
    return _estimate_task(state, int(target_id), members, estimator, _time_origin(estimator))[0]


def decode_plan(
    global_state: Mapping[str, Any],
    decision: ScheduleDecision | Mapping[str, Any],
    estimator: BaseEfficacyEstimator | None = None,
    *,
    previous: DecodedSchedule | None = None,
    changed_from: int = 0,
    require_complete_plan: bool = True,
) -> DecodedSchedule:
    """Decode resource-constrained times without changing the physical snapshot.

    Active tasks (including added reinforcements) release *all* members together.
    Future tasks are placed as soon as all of their members are available. Disjoint
    tasks can overlap. Incremental reuse is permitted only for an unchanged state,
    estimator, immediate decision, and exact prefix of the future plan.

    With dispatch-relative efficacy, the objective reports total batch time
    from state['t0'] (default zero), and remaining_makespan reports time from
    now. Historical estimators retain their original time-from-now objective.
    No valid conditional release means the affected successors have unknown
    dispatch times. Such a plan must be rejected via valid_for_selection.
    """
    d = _decision(decision)
    estimator = estimator or AnalyticEfficacyEstimator()
    origin = _time_origin(estimator)
    cfg = global_state.get("config", {})
    if origin == "last_arrival" and float(cfg.get("epsilon_p", EPSILON_P)) != EPSILON_P:
        raise ValueError("v1.2 fixes epsilon_p at 0.01.")
    if origin == "dispatch" and float(cfg.get("release_buffer", 0.0)) != 0.0:
        raise ValueError("The thesis protocol requires immediate release at confirmation.")
    validate_decision(global_state, d, require_complete_plan=require_complete_plan)
    usvs, targets = state_maps(global_state)
    now = float(global_state.get("time", 0.0))
    t0 = float(global_state.get("t0", 0.0))
    if not isfinite(t0) or t0 > now:
        raise ValueError("The batch start t0 must be finite and no later than the event.")
    order = tuple(int(i) for i in d.pending_order)
    coalitions = {int(k): [int(i) for i in v] for k, v in d.pending_coalitions.items()}
    state_key = _freeze(global_state)
    current_key = _freeze((d.new_coalitions, d.reinforcements))
    plan_key = tuple((tid, tuple(coalitions[tid])) for tid in order)
    estimator_key = (origin, estimator.cache_key())
    prefix = 0
    can_reuse = previous is not None and previous._state_key == state_key and previous._current_key == current_key and previous._estimator_key == estimator_key
    if can_reuse:
        limit = min(max(0, int(changed_from)), len(order), len(previous._plan_key))
        while prefix < limit and previous._plan_key[prefix] == plan_key[prefix]:
            prefix += 1
    recomputed = 0
    if can_reuse:
        snapshot = previous._snapshots[prefix]
        release = dict(snapshot.release_times)
        positions = dict(snapshot.positions)
        timings = dict(snapshot.timings)
        resource_states = dict(snapshot.resource_states)
        snapshots = previous._snapshots[:prefix + 1]
    else:
        release = {uid: now for uid in usvs}
        positions = {uid: tuple(float(x) for x in u.get("position", [0.0, 0.0])) for uid, u in usvs.items()}
        timings: dict[int, TaskTiming] = {}
        resource_states: dict[int, dict] = {}
        snapshots: list[DecoderSnapshot] = []
        for uid, usv in usvs.items():
            if str(usv.get("status", "IDLE")).upper() == "RELEASED":
                release[uid] = max(now, float(usv.get("release_time") or now))

    release_buffer = max(0.0, float(global_state.get("config", {}).get("release_buffer", 0.0)))

    def snapshot_now():
        return DecoderSnapshot(dict(release), dict(positions), dict(timings), dict(resource_states))

    def append_task(tid: int, members: Sequence[int], is_active: bool) -> None:
        nonlocal recomputed
        target = targets[tid]
        members = tuple(map(int, members))
        recomputed += 1
        blocked = [i for i in members if release[i] is None]
        if blocked:
            timings[tid] = TaskTiming(tid, members, None, None, None, None, None, {}, is_active, {
                "invalid_reason": "unknown_predecessor_release", "blocked_members": blocked,
                "conditional_time_defined": False,
            })
            for uid in members:
                release[uid] = positions[uid] = None
                resource_states.pop(uid, None)
            return
        dispatch = now if is_active else max(release[i] for i in members)
        nominal = NominalStatePredictor().predict(
            global_state, dispatch,
            positions=None if is_active else {i: positions[i] for i in members},
            position_times=None if is_active else {i: release[i] for i in members},
            release_states={i: resource_states[i] for i in members if i in resource_states})
        nominal_usvs, nominal_targets = state_maps(nominal)
        nominal_targets[tid]["planned_start"] = dispatch
        if origin == "dispatch" and not is_active:
            for uid in members:
                if release[int(uid)] > now:
                    nominal_usvs[int(uid)]["release_time"] = release[int(uid)]
        estimate, start, arrivals = _estimate_task(nominal, tid, members, estimator, origin)
        probability = float(estimate.probability)
        completion = None if estimate.service_time is None else start + float(estimate.service_time)
        task_release = None if completion is None else completion + release_buffer
        timing_diagnostics = dict(estimate.diagnostics)
        deadline = target.get("deadline")
        timing_diagnostics.update(planned_start=dispatch, deadline_reference="current_time" if is_active else "dispatch_b_j",
                                  remaining_deadline_s=max(0.0, float(deadline) - dispatch) if deadline is not None else None)
        if origin == "dispatch":
            timing_diagnostics.update(time_origin=origin, includes_approach=True,
                                      last_arrival_s=max(arrivals.values()),
                                      remaining_deadline_s=_remaining_budget(target, nominal.get("config", {}), dispatch))
        nominal_state = {"time": dispatch, "target_position": list(nominal_targets[tid]["position"]),
                         "member_positions": {i: list(nominal_usvs[i]["position"]) for i in members},
                         **nominal["nominal_state"]}
        if origin == "dispatch" and task_release is not None:
            from .nominal_release import predict_releases

            mean_velocity = timing_diagnostics.get("nominal_mean_velocity")
            forecast = predict_releases(nominal_usvs, nominal_targets[tid], members,
                                        completion - dispatch, nominal.get("config", {}),
                                        mean_velocity=mean_velocity)
            for uid, member in forecast.items():
                member["release_time"] = task_release
                positions[uid] = tuple(member["position"])
            resource_states.update(forecast)
            nominal_state.update(release_states=forecast,
                                 release_model="bounded_ring_cv_v1" if mean_velocity is None
                                 else "bounded_ring_mean_displacement_v1")
        elif task_release is None:
            for uid in members:
                positions[uid] = None
                resource_states.pop(uid, None)
        else:
            endpoint = projected_target_position(global_state, target, task_release)
            positions.update(dict.fromkeys(members, endpoint))
        release.update(dict.fromkeys(members, task_release))
        timings[tid] = TaskTiming(tid, members, dispatch, start, completion, task_release,
                                  probability, arrivals, is_active, timing_diagnostics, dispatch, nominal_state)

    if not can_reuse:
        current = {tid: _members(t) for tid, t in targets.items() if _members(t) and not t.get("confirmed", False)}
        for item in d.reinforcements:
            current[int(item["target_id"])].extend(int(i) for i in item["members"])
        for tid, members in current.items():
            append_task(tid, members, True)
        for item in d.new_coalitions:
            append_task(int(item["target_id"]), item["members"], False)
        # Do not silently reuse orphaned busy USVs if a snapshot is incomplete.
        for uid, usv in usvs.items():
            if str(usv.get("status", "IDLE")).upper() in {"APPROACHING", "ENGAGED"} and not any(uid in t.members for t in timings.values()):
                raise ConstraintViolation([ConstraintIssue("MISSING_ACTIVE_TASK", "A busy USV has no active target in the snapshot.", usv_id=uid)])
        snapshots.append(snapshot_now())
    for tid in order[prefix:]:
        append_task(tid, coalitions[tid], False)
        snapshots.append(snapshot_now())
    p_min = float(global_state.get("config", {}).get("p_min", 0.8))
    invalid = {tid: t.diagnostics["invalid_reason"] for tid, t in timings.items() if t.completion_time is None}
    if origin == "dispatch":
        if not 0. <= p_min <= 1.:
            raise ValueError("Require probability threshold p_min in [0, 1].")
        invalid.update({tid: "missing_task" for tid, t in targets.items()
                        if tid not in timings and not t.get("confirmed", False)})
    objective = remaining = batch = None
    if not invalid:
        finish = max((t.completion_time for t in timings.values()), default=now)
        remaining, batch = finish - now, finish - t0
        makespan = batch if origin == "dispatch" else remaining
        value = lexicographic_objective([t.probability for t in timings.values()], makespan, p_min)
        objective = DispatchObjective(*value.as_tuple()) if origin == "dispatch" else value
    return DecodedSchedule(
        timings, order, objective, dict(release), dict(positions), prefix, recomputed,
        snapshots, state_key, current_key, plan_key, estimator_key,
        resource_states=resource_states, invalid_reasons=invalid,
        remaining_makespan=remaining, batch_makespan=batch)


decode_schedule = decode_plan
