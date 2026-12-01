from dataclasses import dataclass, field
from math import isfinite

from .allocation import AgentView, PublishedAllocator, TaskView
from .assessment import Criteria, closest_pair, geometry, maintained
from .tracks import TraceScene


@dataclass
class Job:
    id: str
    required: int
    service_s: float
    staffing_updates: tuple[tuple[float, int], ...] = ()
    release_s: float = 0.0
    deadline_s: float | None = None
    members: list[str] = field(default_factory=list)
    started_s: float | None = None
    finished_s: float | None = None
    expired_s: float | None = None
    label: str | None = None
    announced: bool = False
    valid: bool = False
    held_s: float = 0.0

    @property
    def closed(self):
        return self.finished_s is not None or self.expired_s is not None

    def remaining_sample_s(self):
        return 0.0 if self.closed else max(0.0, self.service_s - self.held_s)

    def requested_size(self, now):
        size = self.required
        if self.started_s is not None:
            for elapsed, requested in self.staffing_updates:
                if now + 1e-9 < self.started_s + elapsed:
                    break
                size = requested
        return size


def observe(job, positions, site_positions, criteria, now, delta):
    valid, count, gap = geometry(
        [positions[vessel] for vessel in job.members], site_positions[job.id], criteria
    )
    elapsed = maintained(job.held_s, job.valid, valid, delta)
    event = None
    if valid != job.valid:
        event = {
            "time_s": now,
            "kind": "hold_started" if valid else "hold_interrupted",
            "task": job.id,
            "previous_hold_s": job.held_s,
        }
    job.valid = valid
    job.held_s = elapsed
    measurement = {
        "task": job.id, "members": list(job.members), "qualifying_members": count,
        "largest_gap_deg": gap, "valid": valid, "held_s": elapsed,
    }
    return measurement, event


def assign_available(jobs, positions, motions, sites, scale, now, policy, events, record, mission):
    visible = [job for job in jobs if job.announced]
    open_jobs = [job for job in visible if not job.closed]
    occupied = {v: job for job in open_jobs for v in job.members}
    free = [v for v in positions if v not in occupied]
    changed = []
    for i, vessel in enumerate(free):
        # Finish filling a reservation before opening another. The policy chooses
        # among all new jobs that the available members could actually staff.
        eligible = [j for j in open_jobs if j.members and j.started_s is None]
        if not eligible:
            eligible = [
                j for j in open_jobs if (not j.members and j.required <= len(free) - i)
                or (j.started_s is not None and len(j.members) < j.requested_size(now))
            ]
        if not eligible:
            break
        agents = []
        for name, xy in positions.items():
            motion = motions.get(name, {})
            velocity = motion.get("velocity_xy_m_s")
            agents.append(AgentView(
                name, xy, name in occupied,
                occupied[name].remaining_sample_s() if mission and name in occupied else 0.0,
                motion.get("heading_rad"), tuple(velocity) if velocity is not None else None,
                motion.get("yaw_rate_rad_s"),
            ))
        tasks = [TaskView(j.id, sites[j.id], j.requested_size(now), len(j.members),
                          j.remaining_sample_s() if mission else j.service_s, j.closed,
                          now, j.release_s, j.deadline_s, j.held_s) for j in visible]
        chosen, probabilities = policy.choose(
            vessel, agents, tasks, [j.id for j in eligible], scale
        )
        job = next(j for j in eligible if j.id == chosen)
        if record:
            decision = {"time_s": now, "kind": "assigned", "task": chosen, "vessel": vessel,
                        "vessel_xy": positions[vessel], "probabilities": probabilities}
            if mission:
                decision["remaining_sample_s_by_task"] = {view.id: view.hold_seconds for view in tasks}
                decision["remaining_sample_s_by_vessel"] = {view.id: view.remaining_sample_s for view in agents}
            events.append(decision)
        job.members.append(vessel)
        occupied[vessel] = job
        if job.started_s is not None:
            if job not in changed:
                changed.append(job)
            if record:
                events.append({"time_s": now, "kind": "joined_active_task", "task": chosen,
                               "vessel": vessel, "current_members": list(job.members)})
        elif len(job.members) == job.required:
            job.started_s = now
            changed.append(job)
            if record:
                events.append({"time_s": now, "kind": "started", "task": chosen,
                               "members": list(job.members)})
    return changed


def run(raw, policy=None, controller=None, record=True):
    criteria = Criteria(**raw["criteria"])
    scene = TraceScene(raw, controller=controller)
    mission = ("mission" in raw
               or any({"release_s", "deadline_s", "hold_s"} & item.keys() for item in raw["tasks"])
               or any("survey_courses_rad" in vessel for vessel in raw["vessels"]))
    jobs = []
    for item in raw["tasks"]:
        required = item.get("team_size", criteria.min_members)
        if type(required) is not int or not criteria.min_members <= required <= criteria.max_members:
            raise ValueError(f"Invalid team_size for {item['id']}")
        updates = []
        for elapsed, requested in item.get("staffing_updates", []):
            last_elapsed, last_size = updates[-1] if updates else (0, required)
            if (not isfinite(elapsed) or elapsed <= last_elapsed or type(requested) is not int
                    or not last_size < requested <= criteria.max_members):
                raise ValueError(f"Invalid staffing update for {item['id']}")
            updates.append((elapsed, requested))
        release = float(item.get("release_s", 0.0))
        deadline = item.get("deadline_s")
        if deadline is not None:
            deadline = float(deadline)
        service = float(item.get("hold_s", criteria.hold_s))
        if (not isfinite(release) or release < 0 or not isfinite(service) or service <= 0
            or (deadline is not None and (not isfinite(deadline) or deadline < release))):
            raise ValueError(f"Invalid release, deadline, or sample duration for {item['id']}")
        jobs.append(Job(item["id"], required, service, tuple(updates), release, deadline,
                        label=item.get("label")))
    if not jobs or not scene.vessel_ids:
        raise ValueError("A scenario needs vessels and at least one task")
    scale = float(raw["coordinate_scale_m"])
    if not isfinite(scale) or scale <= 0:
        raise ValueError("coordinate_scale_m must be positive and finite")
    if policy is None:
        policy = PublishedAllocator()
    events, frames = [], []
    reason = "deadline"
    for tick in range(scene.last_tick + 1):
        now = round(tick * scene.dt, 10)
        positions, sites = scene.frame(tick)
        motions = scene.model_motion(tick) if record or mission else {}
        separation, pair = closest_pair(positions)
        measurements = []
        if record:
            frames.append({"time_s": now, "vessel_xy": positions, "vessel_motion": motions,
                           "site_xy": sites, "closest_separation_m": separation if pair is not None else None,
                           "observations": measurements})
        if pair is not None and separation < criteria.clearance_m - 1e-9:
            reason = "clearance_violation"
            if record:
                events.append({"time_s": now, "kind": reason, "vessels": pair,
                               "separation_m": separation})
            break

        for job in jobs:
            if not job.announced and now + 1e-9 >= job.release_s:
                job.announced = True
                if mission and record:
                    events.append({"time_s": now, "kind": "task_available", "task": job.id,
                                   "release_s": job.release_s, "deadline_s": job.deadline_s})

        for job in jobs:
            if (job.started_s is None or job.closed
                or (job.deadline_s is not None and now > job.deadline_s + 1e-9)):
                continue
            measurement, event = observe(job, positions, sites, criteria, now, scene.dt)
            if record:
                measurements.append(measurement)
            if record and event:
                events.append(event)
            if job.valid and job.held_s + 1e-9 >= job.service_s:
                job.finished_s = now
                if record:
                    events.append({"time_s": now, "kind": "completed_and_released", "task": job.id,
                                   "member_xy": {v: positions[v] for v in job.members}})

        for job in jobs:
            if (job.announced and not job.closed and job.deadline_s is not None
                and now + 1e-9 >= job.deadline_s):
                job.expired_s = now
                if record:
                    events.append({"time_s": now, "kind": "task_deadline", "task": job.id,
                                   "deadline_s": job.deadline_s, "members": list(job.members),
                                   "member_xy": {v: positions[v] for v in job.members}})
        if all(j.closed for j in jobs):
            reason = "task_deadline" if any(j.expired_s is not None for j in jobs) else "completed"
            break
        if tick < scene.last_tick:
            for job in assign_available(jobs, positions, motions, sites, scale, now, policy, events, record, mission):
                # A new assignment starts timing here. The preceding interval
                # belonged to another job or to an unassigned vessel.
                measurement, event = observe(job, positions, sites, criteria, now, 0.0)
                if record:
                    measurements.append(measurement)
                if record and event:
                    events.append(event)
            active = {v: j.id for j in jobs if j.started_s is not None and not j.closed
                      for v in j.members}
            scene.advance(tick, active)
            if record:
                control = scene.control_step_records(tick)
                if control:
                    frames[-1]["control_for_next_interval"] = control

    if record and reason == "deadline":
        events.append({"time_s": now, "kind": reason})
    return {
        "scenario": raw.get("name", "unnamed"),
        "motion_backend": scene.backend,
        "allocation_backend": getattr(policy, "backend", "HeteroMRTA AttentionNet, CPU"),
        "outcome": reason,
        "completed_tasks": sum(j.finished_s is not None for j in jobs),
        "total_tasks": len(jobs),
        "elapsed_s": now,
        "batch_makespan_s": now if reason == "completed" else None,
        "tasks": [{"id": j.id, "members": j.members, "start_s": j.started_s,
                   "finish_s": j.finished_s,
                   **({"label": j.label} if j.label else {}),
                   **({"release_s": j.release_s, "deadline_s": j.deadline_s,
                       "expired_s": j.expired_s, "required_hold_s": j.service_s} if mission else {}),
                   "elapsed_to_completion_s": (round(j.finished_s - j.started_s, 10)
                                               if j.finished_s is not None else None)}
                  for j in jobs],
        "events": events, "frames": frames,
    }
