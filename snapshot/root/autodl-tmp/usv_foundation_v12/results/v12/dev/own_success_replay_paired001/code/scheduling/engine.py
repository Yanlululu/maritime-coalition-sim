"""Event-driven mission orchestration; task completion is observed, not assumed."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import floor
from time import perf_counter
from typing import Any, Callable

from .base import ScheduleDecision
from .execution import ensure_fleet_execution_controller
from .model_core import AnalyticEfficacyEstimator, ConstraintViolation, check_hard_constraints, estimate_current_efficacy, state_maps


@dataclass
class MissionResult:
    time: float
    reason: str
    confirmed: list[int]
    assignments: Any
    steps: int
    schedule_calls: int
    events: list[dict[str, Any]] = field(default_factory=list)
    constraint_violations: list[dict[str, Any]] = field(default_factory=list)
    completion_times: dict[int, float] = field(default_factory=dict)
    schedule_latencies: list[float] = field(default_factory=list)
    elapsed: float = 0.0
    start_time: float = 0.0

    @property
    def makespan(self) -> float:
        """Observed simulated episode length (censored if the episode failed)."""
        return self.time - self.start_time

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["makespan"] = self.makespan
        return result


def _done(world) -> bool:
    value = world.done
    return bool(value() if callable(value) else value)


def _risk_details(state, estimator, scheduler=None):
    usvs, targets = state_maps(state)
    idle = tuple(sorted(uid for uid, u in usvs.items() if str(u.get("status", "IDLE")).upper() == "IDLE"))
    threshold = float(state.get("config", {}).get("p_min", 0.8))
    if scheduler is not None and callable(getattr(scheduler, "risk_assessment", None)):
        risks = scheduler.risk_assessment(state)
    else:
        risks = []
        for tid, target in targets.items():
            members = target.get("members", [])
            if target.get("confirmed", False) or not members:
                continue
            probability = estimate_current_efficacy(state, tid, members, estimator).probability
            if probability < threshold:
                risks.append({"target_id": tid, "probability": probability, "members": len(members)})
    signature = (tuple((r["target_id"], r["members"], floor(r["probability"] * 20.0), tuple(r.get("reasons", []))) for r in risks), idle)
    return risks, signature


def run_mission(
    world,
    controller,
    scheduler,
    *,
    max_time: float | None = None,
    max_steps: int | None = None,
    scheduler_period: float | None = None,
    risk_check_period: float | None = None,
    raise_on_violation: bool = True,
    event_callback: Callable[[dict[str, Any]], None] | None = None,
    step_callback: Callable[[dict[str, Any], dict[str, Any], Any], None] | None = None,
) -> MissionResult:
    """Schedule on mission start, observed completion/release, period, and risk.

    ``world.step(controller.act(world))`` is the sole physical clock advance.
    The world's safety filter and dt_control/dt_sim integration stay in world.
    Estimates never trigger completion; target.confirmed and release events do.
    The common fleet execution adapter handles IDLE navigation independently of
    the learned active-coalition controller.
    """
    wall_start = perf_counter()
    controller = ensure_fleet_execution_controller(controller)
    state = world.global_state()
    config = state.get("config", {})
    period = float(scheduler_period if scheduler_period is not None else config.get("scheduling_period", config.get("scheduler_period", 12.0)))
    risk_period = float(risk_check_period if risk_check_period is not None else config.get("dt_config", 1.0))
    if period <= 0.0 or risk_period <= 0.0:
        raise ValueError("Scheduling and risk-check periods must be positive.")
    origin = float(state.get("time", 0.0))
    next_periodic, next_risk = origin + period, origin + risk_period
    events: list[dict[str, Any]] = []
    violations: list[dict[str, Any]] = []
    completion_times: dict[int, float] = {}
    schedule_latencies: list[float] = []
    steps = schedule_calls = 0
    pending_triggers = ["mission_start"]
    risk_signature = None
    crew_waits = {}
    wait_sequence = 0
    estimator = getattr(scheduler, "estimator", None) or AnalyticEfficacyEstimator()
    stop_reason = None

    def emit(kind: str, **details) -> None:
        event = {"kind": kind, "time": float(state.get("time", 0.0)), **details}
        events.append(event)
        if event_callback:
            event_callback(event)

    def finish_wait(tid, outcome):
        waiting = crew_waits.pop(tid)
        duration = max(0.0, float(state.get("time", 0.0)) - waiting["started_at"])
        emit("wait_for_crew_finished", **waiting, duration_s=duration,
             actual_wait=duration > 0.0, outcome=outcome,
             censored=outcome == "mission_ended")

    def observe_waits(decision):
        nonlocal wait_sequence
        planned = {int(item["target_id"]): item for item in decision.metadata.get("wait_for_crew", [])
                   if item.get("reason") != "attention_idle_preference"}
        started = {int(item["target_id"]) for item in decision.new_coalitions}
        for tid, waiting in list(crew_waits.items()):
            replacement = planned.get(tid)
            if tid in started:
                finish_wait(tid, "dispatched")
            elif replacement is None or tuple(replacement["members"]) != tuple(waiting["members"]):
                finish_wait(tid, "replanned")
        for tid, item in planned.items():
            if tid not in crew_waits:
                wait_sequence += 1
                waiting = dict(item, wait_id=wait_sequence, started_at=float(state.get("time", 0.0)))
                crew_waits[tid] = waiting
                emit("wait_for_crew_started", **waiting)

    while not _done(world):
        now = float(state.get("time", 0.0))
        if max_steps is not None and steps >= max_steps:
            stop_reason = "max_steps"
            break
        if max_time is not None and now >= max_time:
            stop_reason = "max_time"
            break
        if now + 1e-9 >= next_periodic:
            pending_triggers.append("periodic")
            next_periodic = origin + (floor((now - origin + 1e-9) / period) + 1) * period
        if now + 1e-9 >= next_risk:
            risks, signature = _risk_details(state, estimator, scheduler)
            if risks and signature != risk_signature:
                pending_triggers.append("risk")
                emit("risk_detected", targets=risks)
            risk_signature = signature
            next_risk = origin + (floor((now - origin + 1e-9) / risk_period) + 1) * risk_period
        if pending_triggers:
            schedule_start = perf_counter()
            decision = scheduler.schedule(state)
            schedule_latencies.append(perf_counter() - schedule_start)
            if not isinstance(decision, ScheduleDecision):
                decision = ScheduleDecision.from_dict(decision)
            issues = check_hard_constraints(state, decision, require_complete_plan=True)
            schedule_calls += 1
            triggers = list(dict.fromkeys(pending_triggers))
            pending_triggers.clear()
            if issues:
                record = {"time": now, "issues": [asdict(issue) for issue in issues]}
                violations.append(record)
                emit("constraint_violation", issues=record["issues"], triggers=triggers)
                if raise_on_violation:
                    raise ConstraintViolation(issues)
            else:
                world.apply_decision(decision)
                refreshed = world.global_state()
                if float(refreshed.get("time", 0.0)) != now:
                    raise RuntimeError("world.apply_decision must not advance the physical clock.")
                state = refreshed
                emit("schedule", triggers=triggers, decision=decision.to_dict())
                observe_waits(decision)
                for item in decision.new_coalitions:
                    emit("task_started", target_id=int(item["target_id"]), members=list(item["members"]))
                for item in decision.reinforcements:
                    emit("task_reinforced", target_id=int(item["target_id"]), members=list(item["members"]))
        before = state
        actions = controller.act(world)
        world.step(actions)
        steps += 1
        state = world.global_state()
        if step_callback:
            step_callback(before, state, actions)
        if float(state.get("time", 0.0)) <= float(before.get("time", 0.0)) and not _done(world):
            raise RuntimeError("world.step must advance time until the mission is done.")
        old_usvs, old_targets = state_maps(before)
        new_usvs, new_targets = state_maps(state)
        completed = []
        for tid, target in new_targets.items():
            old_target = old_targets.get(tid, {})
            if target.get("confirmed", False) and not old_target.get("confirmed", False):
                completed.append(tid)
                completion_times[tid] = float(state.get("time", 0.0))
                emit("task_completed", target_id=tid, released_members=list(old_target.get("members", [])))
        released = [uid for uid, u in new_usvs.items() if (
            str(u.get("status", "IDLE")).upper() == "IDLE"
            and str(old_usvs.get(uid, {}).get("status", "IDLE")).upper() != "IDLE"
        ) or (
            str(u.get("status", "IDLE")).upper() == "RELEASED"
            and str(old_usvs.get(uid, {}).get("status", "IDLE")).upper() in {"APPROACHING", "ENGAGED"}
        )]
        if completed:
            pending_triggers.append("completion")
        if released:
            emit("usvs_released", members=released)
            pending_triggers.append("release")
    final_time = float(state.get("time", 0.0))
    reason = stop_reason or str(getattr(world, "reason", "done") or "done")
    for tid in list(crew_waits):
        finish_wait(tid, "mission_ended")
    confirmed = sorted(int(t["id"]) for t in state.get("targets", []) if t.get("confirmed", False))
    emit("mission_finished", reason=reason, confirmed=confirmed)
    return MissionResult(
        final_time, reason, confirmed, getattr(world, "assignments", None), steps,
        schedule_calls, events, violations, completion_times, schedule_latencies,
        perf_counter() - wall_start, origin,
    )
