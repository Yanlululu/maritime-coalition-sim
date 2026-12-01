"""Audit recorded survey episodes and export per-job observed service outcomes."""

import argparse
from collections import Counter, defaultdict, deque
from copy import deepcopy
from dataclasses import dataclass, field
import json
import math
from pathlib import Path

from .assessment import Criteria, closest_pair, geometry


def _check(ok, message):
    if not ok:
        raise ValueError(f"Episode audit: {message}")


def _same(a, b):
    if a is None or b is None:
        return a is b
    try:
        return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-8)
    except (TypeError, ValueError):
        return False


@dataclass
class _Job:
    spec: dict
    required: int
    hold: float
    release: float
    deadline: float | None
    staff: list = field(default_factory=list)
    initial: list = field(default_factory=list)
    available: float | None = None
    start: float | None = None
    finish: float | None = None
    expired: float | None = None
    valid: bool = False
    held: float = 0.0
    first_valid: float | None = None
    last_geometry: float | None = None
    valid_at_start: bool = False
    valid_spans: list = field(default_factory=list)
    interruptions: list = field(default_factory=list)
    start_features: dict | None = None
    joins: list = field(default_factory=list)

    @property
    def closed(self):
        return self.finish is not None or self.expired is not None

    def requested(self, now):
        size = self.required
        for elapsed, changed in self.spec.get("staffing_updates", []):
            if self.start is None or now + 1e-9 < self.start + elapsed:
                break
            size = changed
        return size

    def record_validity(self, now, valid, delta):
        """Process each accepted observation in order, including zero-duration reassessments."""
        if self.last_geometry is None:
            self.valid_at_start = valid and _same(now, self.start)
        if not valid:
            if self.valid:
                self.valid_spans[-1]["first_invalid_s"] = now
            return
        if self.valid and _same(now - self.last_geometry, delta):
            span = self.valid_spans[-1]
            span["last_valid_s"] = now
            span["observed_duration_s"] = round(span["observed_duration_s"] + delta, 10)
            span["valid_observation_count"] += 1
            return
        if self.valid_spans and self.valid_spans[-1]["first_invalid_s"] is not None:
            previous = self.valid_spans[-1]
            previous["next_valid_s"] = now
            previous["recovery_delay_s"] = round(now - previous["first_invalid_s"], 10)
        self.valid_spans.append({
            "first_valid_s": now, "last_valid_s": now, "observed_duration_s": 0.0,
            "valid_observation_count": 1, "first_invalid_s": None,
            "next_valid_s": None, "recovery_delay_s": None,
        })

    def formation_at_start(self):
        if self.start is None:
            return "not_started"
        if self.first_valid is None:
            return "never_observed_valid"
        return "valid_at_start" if self.valid_at_start else "became_valid_after_start"


class _Frame:
    def __init__(self, data, events, checks):
        self.time = data["time_s"]
        self.positions = data["vessel_xy"]
        self.motion = data.get("vessel_motion", {})
        self.sites = data["site_xy"]
        self.events = deque(events)
        self.measurements = deque(data["observations"])
        self.checks = checks

    def event(self, kind, job_id=None):
        event = self.events.popleft() if self.events else {}
        _check(event.get("kind") == kind and (job_id is None or job_id == event.get("task")),
               f"at {self.time:g}s expected {kind}/{job_id}; got {event}")
        return event

    def coordinate(self, vessel, reported):
        _check(vessel in self.positions and len(reported) == 2 and
               all(_same(x, y) for x, y in zip(self.positions[vessel], reported)),
               f"position for {vessel} disagrees with frame at {self.time:g}s")
        self.checks["assignment_or_release_positions"] += 1

    def motion_for(self, vessel):
        sample = self.motion.get(vessel)
        if sample is not None:
            velocity = sample["velocity_xy_m_s"]
            _check(len(velocity) == 2 and all(math.isfinite(value) for value in
                   (sample["heading_rad"], *velocity, sample["yaw_rate_rad_s"])),
                   f"invalid motion snapshot for {vessel} at {self.time:g}s")
        return deepcopy(sample)

    def observe(self, job, criteria, delta):
        jid = job.spec["id"]
        row = self.measurements.popleft() if self.measurements else {}
        valid, count, gap = geometry([self.positions[v] for v in job.staff], self.sites[jid], criteria)
        held = round(job.held + delta, 10) if valid and job.valid else 0.0
        _check(row.get("task") == jid and list(row.get("members", ())) == job.staff and
               row.get("valid") is valid and row.get("qualifying_members") == count and
               _same(row.get("largest_gap_deg"), gap) and _same(row.get("held_s"), held),
               f"inconsistent observation, members or hold for {jid} at {self.time:g}s")
        if valid != job.valid:
            kind = "hold_started" if valid else "hold_interrupted"
            transition = self.event(kind, jid)
            _check(_same(transition.get("previous_hold_s"), job.held),
                   f"incorrect previous hold for {jid} at {self.time:g}s")
            if not valid:
                job.interruptions.append(self.time)
                self.checks["hold_interruptions"] += 1
            elif job.first_valid is None:
                job.first_valid = self.time
        job.record_validity(self.time, valid, delta)
        job.valid, job.held, job.last_geometry = valid, held, self.time
        self.checks["geometric_observations"] += 1

    def free(self, event, job, owners, last_release):
        jid = job.spec["id"]
        recorded = event["member_xy"]
        _check(set(recorded) == set(job.staff) and list(event.get("members", job.staff)) == job.staff,
               f"release membership disagrees for {jid} at {self.time:g}s")
        for vessel in job.staff:
            _check(owners.pop(vessel, None) == jid, f"{vessel} released by a non-owner {jid}")
            self.coordinate(vessel, recorded[vessel])
            last_release[vessel] = {
                "from_job": jid, "release_s": self.time, "release_xy_m": list(recorded[vessel]),
                "release_motion": self.motion_for(vessel),
                "release_reason": "completed" if event["kind"] == "completed_and_released" else "task_deadline",
            }
        self.checks["release_events"] += 1


def _features(job, now, jobs, owners, fleet_size, duration):
    """Snapshot just after a recorded staffing decision; no future outcome inputs."""
    return {
        "time_s": now, "job_age_s": round(now - job.start, 10), "required_hold_s": job.hold,
        "hold_observed_s": job.held, "sample_remaining_s": max(0.0, job.hold - job.held),
        "assigned_count": len(job.staff), "requested_count": job.requested(now),
        "fleet_size": fleet_size, "free_vessels": fleet_size - len(owners),
        "active_jobs": sum(j.start is not None and not j.closed for j in jobs.values()),
        "available_unstarted_jobs": sum(j.available is not None and j.start is None and not j.closed
                                       for j in jobs.values()),
        "remaining_batch_s": round(duration - now, 10),
        "remaining_job_window_s": None if job.deadline is None else round(job.deadline - now, 10),
    }


def _assign(frame, jobs, owners, last_release, handoffs, criteria, duration):
    now, fleet_size = frame.time, len(frame.positions)
    changed = []
    while frame.events and frame.events[0]["kind"] == "assigned":
        event = frame.event("assigned")
        vessel, jid = event["vessel"], event["task"]
        _check(jid in jobs and vessel in frame.positions and vessel not in owners,
               f"unknown or already-occupied assignment {vessel}/{jid} at {now:g}s")
        job = jobs[jid]
        _check(job.available is not None and not job.closed and len(job.staff) < job.requested(now)
               and len(job.staff) < criteria.max_members, f"illegal staffing of {jid} at {now:g}s")
        if "remaining_sample_s_by_task" in event:
            task_progress = {k: 0.0 if j.closed else max(0.0, j.hold - j.held)
                             for k, j in jobs.items() if j.available is not None}
            vessel_progress = {v: task_progress[owners[v]] if v in owners else 0.0 for v in frame.positions}
            for key, expected in (("remaining_sample_s_by_task", task_progress),
                                  ("remaining_sample_s_by_vessel", vessel_progress)):
                reported = event.get(key, {})
                _check(set(reported) == set(expected) and all(_same(reported[k], v) for k, v in expected.items()),
                       f"decision-time sample progress disagrees at {now:g}s: {key}")
            frame.checks["decision_progress_snapshots"] += 1
        frame.coordinate(vessel, event["vessel_xy"])
        previous = last_release.pop(vessel, None)
        if previous is not None:
            wait_s = round(now - previous["release_s"], 10)
            if wait_s == 0:
                _check(all(_same(a, b) for a, b in zip(event["vessel_xy"], previous["release_xy_m"])),
                       f"{vessel} changed position during same-frame reassignment at {now:g}s")
                frame.checks["same_frame_handoffs"] += 1
            else:
                frame.checks["handoffs_after_idle"] += 1
            handoffs.append({"vessel_id": vessel, **previous, "to_job": jid,
                             "assignment_s": now, "wait_s": wait_s,
                             "assignment_xy_m": list(event["vessel_xy"]), "assignment_motion": frame.motion_for(vessel)})
        job.staff.append(vessel)
        owners[vessel] = jid
        frame.checks["exclusive_assignments"] += 1
        if job.start is not None:
            joined = frame.event("joined_active_task", jid)
            _check(joined["vessel"] == vessel and list(joined["current_members"]) == job.staff,
                   f"invalid reinforcement membership for {jid} at {now:g}s")
            job.joins.append(_features(job, now, jobs, owners, fleet_size, duration))
            frame.checks["reinforcements"] += 1
        elif len(job.staff) == job.required:
            started = frame.event("started", jid)
            _check(list(started["members"]) == job.staff, f"invalid starting members for {jid}")
            job.start, job.initial = now, job.staff.copy()
            job.start_features = _features(job, now, jobs, owners, fleet_size, duration)
            frame.checks["starts"] += 1
        if job.start is not None and jid not in changed:
            changed.append(jid)
    for jid in changed:
        frame.observe(jobs[jid], criteria, 0.0)


def audit_episode(scene, result):
    """Return checked counts and one service record for every original job.

    Service exposure ends at observed release or batch termination. A personal
    cutoff between samples has separate declared, last-geometry and observed
    release times. Each start/join feature snapshot only uses its event prefix.
    """
    criteria = Criteria(**scene["criteria"])
    dt, duration = scene["dt_s"], scene["duration_s"]
    fleet = {v["id"] for v in scene["vessels"]}
    jobs = {s["id"]: _Job(s, s.get("team_size", criteria.min_members), s.get("hold_s", criteria.hold_s),
                           s.get("release_s", 0.0), s.get("deadline_s")) for s in scene["tasks"]}
    frames = result["frames"]
    _check(frames and len(jobs) == len(scene["tasks"]) and result["scenario"] == scene.get("name", "unnamed"),
           "need a full episode with frames, unique tasks and matching scenario")
    events = defaultdict(list)
    previous_tick = -1
    for event in result["events"]:
        tick = round(event["time_s"] / dt)
        _check(previous_tick <= tick < len(frames) and tick >= 0 and _same(event["time_s"], tick * dt),
               f"event is off grid, outside the episode or out of order: {event}")
        events[tick].append(event)
        previous_tick = tick
    windows_logged = (any("expired_s" in item for item in result["tasks"]) or
                      any("release_s" in j.spec or "deadline_s" in j.spec for j in jobs.values()) or
                      any(e["kind"] == "task_available" for e in result["events"]))
    checks = Counter(dict.fromkeys(("sampled_frames", "fleet_separations", "geometric_observations",
                                    "exclusive_assignments", "assignment_or_release_positions", "same_frame_handoffs",
                                    "handoffs_after_idle", "starts", "reinforcements", "hold_interruptions", "confirmations", "release_events",
                                    "availability_events", "job_deadlines", "decision_progress_snapshots",
                                    "control_assignments", "summary_jobs"), 0))
    owners, last_release, handoffs = {}, {}, []
    reason = None
    for tick, data in enumerate(frames):
        frame = _Frame(data, events[tick], checks)
        now = frame.time
        _check(_same(now, tick * dt) and now <= duration + 1e-9 and
               set(frame.positions) == fleet and set(frame.sites) == set(jobs),
               f"invalid frame time or position IDs at tick {tick}")
        checks["sampled_frames"] += 1
        separation, pair = closest_pair(frame.positions)
        _check(_same(data["closest_separation_m"], separation if pair is not None else None),
               f"incorrect closest separation at {now:g}s")
        checks["fleet_separations"] += 1
        if pair is not None and separation < criteria.clearance_m - 1e-9:
            reason = "clearance_violation"
            event = frame.event(reason)
            _check(tuple(event["vessels"]) == pair and _same(event["separation_m"], separation),
                   f"incorrect clearance violation at {now:g}s")
        else:
            for jid, job in jobs.items():
                if job.available is None and now + 1e-9 >= job.release:
                    if windows_logged:
                        event = frame.event("task_available", jid)
                        _check(_same(event.get("release_s"), job.release) and _same(event.get("deadline_s"), job.deadline),
                               f"declared time window disagrees for {jid}")
                        checks["availability_events"] += 1
                    job.available = now
            for jid, job in jobs.items():
                if job.start is None or job.closed or (job.deadline is not None and now > job.deadline + 1e-9):
                    continue
                frame.observe(job, criteria, dt)
                if job.valid and job.held + 1e-9 >= job.hold:
                    frame.free(frame.event("completed_and_released", jid), job, owners, last_release)
                    job.finish = now
                    checks["confirmations"] += 1
            for jid, job in jobs.items():
                if job.available is not None and not job.closed and job.deadline is not None and now + 1e-9 >= job.deadline:
                    event = frame.event("task_deadline", jid)
                    _check(_same(event.get("deadline_s"), job.deadline), f"wrong logged deadline for {jid}")
                    frame.free(event, job, owners, last_release)
                    job.expired = now
                    checks["job_deadlines"] += 1
            if all(j.closed for j in jobs.values()):
                reason = "task_deadline" if any(j.expired is not None for j in jobs.values()) else "completed"
            elif _same(now, duration):
                reason = "deadline"
                frame.event(reason)
            else:
                _assign(frame, jobs, owners, last_release, handoffs, criteria, duration)
        controls = data.get("control_for_next_interval", ())
        _check(reason is None or not controls, f"control interval after terminal frame at {now:g}s")
        for output in controls:
            vessel = output["vessel_id"]
            jid = owners.get(vessel)
            active_jid = jid if jid is not None and jobs[jid].start is not None else None
            _check(vessel in fleet and output["task_id"] == active_jid,
                   f"control record disagrees with {vessel}'s assignment at {now:g}s")
            checks["control_assignments"] += 1
        _check(not frame.events and not frame.measurements, f"unmatched event or observation at {now:g}s")
        _check((reason is not None) == (tick == len(frames) - 1), f"incorrect terminal frame at {now:g}s")

    completed = sum(j.finish is not None for j in jobs.values())
    _check(result["outcome"] == reason and result["total_tasks"] == len(jobs) and
           result["completed_tasks"] == completed and _same(result["elapsed_s"], now) and
           _same(result["batch_makespan_s"], now if reason == "completed" else None),
           "episode summary conflicts with reconstructed termination")
    summary = {s["id"]: s for s in result["tasks"]}
    _check(set(summary) == set(jobs) and len(summary) == len(result["tasks"]), "task summary IDs disagree")
    records = []
    for jid, job in jobs.items():
        row = summary[jid]
        _check(list(row["members"]) == job.staff and _same(row["start_s"], job.start) and
               _same(row["finish_s"], job.finish) and _same(row.get("expired_s"), job.expired) and
               _same(row.get("release_s", job.release), job.release) and
               _same(row.get("deadline_s", job.deadline), job.deadline) and
               _same(row.get("required_hold_s", job.hold), job.hold) and
               _same(row["elapsed_to_completion_s"], None if job.finish is None else job.finish - job.start),
               f"task summary conflicts with reconstructed service for {jid}")
        checks["summary_jobs"] += 1
        terminal = ("confirmed" if job.finish is not None else
                    "task_deadline" if job.expired is not None else reason)
        last = job.finish if job.finish is not None else job.expired if job.expired is not None else now
        outcome = ("completed" if job.finish is not None else "unstarted" if job.start is None else
                   "censored" if terminal == "deadline" else "failed")
        records.append({
            "job_id": jid, "outcome": outcome, "terminal_reason": terminal, "episode_outcome": reason,
            "release_s": job.release, "available_s": job.available, "deadline_s": job.deadline, "start_s": job.start,
            "last_observed_s": last, "observed_service_s": None if job.start is None else round(last - job.start, 10),
            "last_geometry_s": job.last_geometry, "first_valid_s": job.first_valid, "confirmed_s": job.finish,
            "formation_at_start": job.formation_at_start(),
            "first_valid_delay_s": None if job.first_valid is None else round(job.first_valid - job.start, 10),
            "valid_spans": job.valid_spans,
            "observed_recoveries": sum(span["next_valid_s"] is not None for span in job.valid_spans),
            "expired_s": job.expired, "initial_staff": job.initial, "final_staff": job.staff,
            "initial_staff_count": len(job.initial), "final_staff_count": len(job.staff),
            "interruptions": len(job.interruptions), "interruption_times_s": job.interruptions,
            "decision_features": job.start_features, "reinforcement_features": job.joins,
        })
    return {"checks": dict(checks), "jobs": records, "handoffs": handoffs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = audit_episode(*(json.loads(p.read_text(encoding="utf-8-sig")) for p in (args.scene, args.result)))
    text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        if args.output.resolve() in {args.scene.resolve(), args.result.resolve()}:
            parser.error("Output must differ from the source scene and episode")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
