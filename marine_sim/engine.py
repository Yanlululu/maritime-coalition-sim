from dataclasses import dataclass, field
from math import isfinite

from .allocation import AgentView, PublishedAllocator, TaskView
from .assessment import Criteria, closest_pair, geometry, maintained
from .tracks import TraceScene


@dataclass
class Job:
    id: str
    required: int
    members: list[str] = field(default_factory=list)
    started_s: float | None = None
    finished_s: float | None = None
    valid: bool = False
    held_s: float = 0.0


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


def assign_available(jobs, positions, sites, criteria, scale, now, policy, events):
    occupied = {v for job in jobs if job.finished_s is None for v in job.members}
    free = [v for v in positions if v not in occupied]
    started = []
    for i, vessel in enumerate(free):
        # Finish filling a reservation before opening another. The policy chooses
        # among all new jobs that the available members could actually staff.
        eligible = [j for j in jobs if j.members and j.started_s is None]
        if not eligible:
            eligible = [j for j in jobs if not j.members and j.required <= len(free) - i]
        if not eligible:
            break
        agents = [AgentView(v, xy, v in occupied) for v, xy in positions.items()]
        tasks = [TaskView(j.id, sites[j.id], j.required, len(j.members),
                          criteria.hold_s, j.finished_s is not None) for j in jobs]
        chosen, probabilities = policy.choose(
            vessel, agents, tasks, [j.id for j in eligible], scale
        )
        job = next(j for j in eligible if j.id == chosen)
        job.members.append(vessel)
        occupied.add(vessel)
        events.append({"time_s": now, "kind": "assigned", "task": chosen, "vessel": vessel,
                       "vessel_xy": positions[vessel], "probabilities": probabilities})
        if len(job.members) == job.required:
            job.started_s = now
            started.append(job)
            events.append({"time_s": now, "kind": "started", "task": chosen,
                           "members": list(job.members)})
    return started


def run(raw):
    criteria = Criteria(**raw["criteria"])
    scene = TraceScene(raw)
    jobs = []
    for item in raw["tasks"]:
        required = item.get("team_size", criteria.min_members)
        if type(required) is not int or not criteria.min_members <= required <= criteria.max_members:
            raise ValueError(f"Invalid team_size for {item['id']}")
        jobs.append(Job(item["id"], required))
    if not jobs or not scene.vessel_ids:
        raise ValueError("A scenario needs vessels and at least one task")
    scale = float(raw["coordinate_scale_m"])
    if not isfinite(scale) or scale <= 0:
        raise ValueError("coordinate_scale_m must be positive and finite")
    policy = PublishedAllocator()
    events, frames = [], []
    reason = "deadline"
    for tick in range(scene.last_tick + 1):
        now = round(tick * scene.dt, 10)
        positions, sites = scene.frame(tick)
        separation, pair = closest_pair(positions)
        measurements = []
        frames.append({"time_s": now, "vessel_xy": positions, "vessel_motion": scene.model_motion(tick),
                       "site_xy": sites,
                       "closest_separation_m": separation if pair is not None else None,
                       "observations": measurements})
        if pair is not None and separation < criteria.clearance_m - 1e-9:
            reason = "clearance_violation"
            events.append({"time_s": now, "kind": reason, "vessels": pair,
                           "separation_m": separation})
            break

        for job in jobs:
            if job.started_s is None or job.finished_s is not None:
                continue
            measurement, event = observe(job, positions, sites, criteria, now, scene.dt)
            measurements.append(measurement)
            if event:
                events.append(event)
            if job.valid and job.held_s + 1e-9 >= criteria.hold_s:
                job.finished_s = now
                events.append({"time_s": now, "kind": "completed_and_released", "task": job.id,
                               "member_xy": {v: positions[v] for v in job.members}})

        if all(j.finished_s is not None for j in jobs):
            reason = "completed"
            break
        if tick < scene.last_tick:
            for job in assign_available(jobs, positions, sites, criteria, scale, now, policy, events):
                # A new assignment starts timing here. The preceding interval
                # belonged to another job or to an unassigned vessel.
                measurement, event = observe(job, positions, sites, criteria, now, 0.0)
                measurements.append(measurement)
                if event:
                    events.append(event)
            active = {v: j.id for j in jobs if j.started_s is not None and j.finished_s is None
                      for v in j.members}
            scene.advance(tick, active)

    if reason == "deadline":
        events.append({"time_s": now, "kind": reason})
    return {
        "scenario": raw.get("name", "unnamed"),
        "motion_backend": scene.backend,
        "allocation_backend": "HeteroMRTA AttentionNet, published best_model, CPU",
        "outcome": reason,
        "completed_tasks": sum(j.finished_s is not None for j in jobs),
        "total_tasks": len(jobs),
        "elapsed_s": now,
        "batch_makespan_s": now if reason == "completed" else None,
        "tasks": [{"id": j.id, "members": j.members, "start_s": j.started_s,
                   "finish_s": j.finished_s,
                   "elapsed_to_completion_s": (round(j.finished_s - j.started_s, 10)
                                               if j.finished_s is not None else None)}
                  for j in jobs],
        "events": events, "frames": frames,
    }
