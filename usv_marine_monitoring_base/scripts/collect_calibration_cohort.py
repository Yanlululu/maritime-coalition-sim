"""Grouped physical task follow-up for a frozen controller, never formal cases.

The input state is the whole global observation before dispatch, or the current
observation at an intermediate landmark. It is an audit record, not an input
vector. Predictors must whitelist observable features and ignore simulator
parameters, future measurements, labels, scene IDs and source identifiers.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from math import dist
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.records import atomic_json, file_sha256
from data.thesis_protocol import collision_context, task_followup
from env.scenarios import canonical_bytes
from env.thesis import generate_batch
from env.world import COURSE_FRAME, World
from scheduling import run_mission
from scheduling.base import ScheduleDecision
from scheduling.dispatch_baseline import DispatchBaseline
from scripts.diagnose_thesis import weights

BUDGETS = (65., 85., 120., 210.)
ARMS = ("baseline", "initial_4", "initial_5", "initial_6", "first_reserve")


def design(split="train", start_index=2000, count=128):
    if split not in ("train", "dev") or count <= 0 or not 0 <= start_index <= 10000-count:
        raise ValueError("Require a nonempty dedicated train or development cohort")
    for i in range(count):
        # The scene generator chooses the fleet orientation by seed modulo
        # four. Cross this factor with both fleet sizes and all four budgets
        # in every block of 32 so neither becomes a proxy for orientation.
        family, block = i % 4, i // 32
        size = (family + i//4) % 2
        budget = (family + i//8) % 4
        n, m = ((6, 3), (9, 4))[size]
        arm = "baseline"
        if split == "train" and block % 2:
            arm = ARMS[1+(family+budget+2*size+block//2) % 4]
        yield generate_batch(n, m, start_index+i, split=split, deadline=BUDGETS[budget]), arm


class _Recorder:
    """Store the pre-command state. Interventions are explicit training arms only."""

    def __init__(self, scheduler, arm):
        self.scheduler = scheduler
        self.estimator = scheduler.estimator
        self.arm = arm
        self.used = False
        self.before = None

    def __getattr__(self, name):
        return getattr(self.scheduler, name)

    def schedule(self, state):
        self.before = state
        plan = self.scheduler.schedule(state)
        if self.used or self.arm == "baseline":
            return plan
        if self.arm.startswith("initial_"):
            if state["time"] != 0. or len(plan.new_coalitions) < 2:
                raise ValueError("First-dispatch intervention requires parallel triples")
            first, last = plan.new_coalitions[0], plan.new_coalitions[-1]
            target = state["targets"][first["target_id"]]
            extras = sorted(last["members"], key=lambda i: (dist(
                state["usvs"][i]["position"], target["position"]), i))
            crew = sorted(first["members"] + extras[:int(self.arm[-1])-3])
            decision = ScheduleDecision(
                new_coalitions=[dict(target_id=target["id"], members=crew), *plan.new_coalitions[1:-1]],
                pending_order=[last["target_id"], *plan.pending_order],
                pending_coalitions={last["target_id"]: last["members"], **plan.pending_coalitions})
        else:
            # At the first real release compare a different allocation regime:
            # a freed member helps an existing team instead of starting new work.
            idle = [u for u in state["usvs"] if u["status"] == "IDLE"
                    and u["release_time"] == state["time"]]
            active = [t for t in state["targets"] if len(t["members"]) == 3]
            if not idle or not active:
                return plan
            target = min(active, key=lambda t: t["id"])
            reserve = min(idle, key=lambda u: (dist(u["position"], target["position"]), u["id"]))
            deferred = {g["target_id"]:g["members"] for g in plan.new_coalitions}
            deferred.update(plan.pending_coalitions)
            decision = ScheduleDecision(
                reinforcements=[dict(target_id=target["id"], members=[reserve["id"]])],
                pending_order=list(deferred), pending_coalitions=deferred)
        self.used = True
        decision.metadata["training_intervention"] = self.arm
        return decision


def finish(row, world, releases):
    """A later focal reinforcement censors the original crew at its issue time."""
    j = row["target_id"]
    release = releases.get(j)
    end = release["time_s"] if release else None
    label = task_followup(row, world.dispatch_log, end, world.last_collision, world.assignments, world.time)
    if label["safe_confirmation"] is not True:
        release = None
    elif row["members"] != release["members"]:
        raise AssertionError("Release and observed crew differ")
    return dict(row, **label, completion_s=release["time_s"] if release else None,
                release_states=release["states"] if release else None,
                final_target_pos=release["target_pos"] if release else None,
                final_target_vel=release["target_vel"] if release else None)


def collect(scene, controller, scheduler, *, arm="baseline", dt=.05, world_class=World):
    if (scene["split"] not in ("train", "dev") or arm not in ARMS
            or (scene["split"] != "train" and arm != "baseline")):
        raise ValueError("Training interventions cannot enter development or formal cases")
    config = dict(dt_sim=dt, role_frame=COURSE_FRAME, integrator="midpoint")
    w = world_class(scene, config=config)
    if not w.config["safety_enabled"] or w.dt_control != .2 or any(
            t["deadline"] != w.horizon for t in w.target_specs):
        raise ValueError("Require guarded joint-deadline execution")
    source = dict(source_group=scene["design"]["source_group"], split=scene["split"],
                  seed=scene["seed"], deadline_s=w.horizon, scene_id=scene["id"])
    monitor = _Recorder(scheduler, arm)
    rows, releases, next_transit, hold_seen = {}, {}, {}, set()

    def record(state, j, event, members):
        prior = state["targets"][j]["members"]
        row = dict(**source, event=event, time_s=state["time"], target_id=j, state=state,
                   active=bool(prior), members_before=prior, members=sorted(members))
        # An intervention at this exact boundary takes precedence over a
        # coincident generic sample of a crew that no longer acts.
        rows[(state["time"], j)] = row

    def event(e):
        if e["kind"] in ("task_started", "task_reinforced"):
            j = e["target_id"]
            before = monitor.before
            if before["time"] != w.time or e["time"] != w.time:
                raise AssertionError("Dispatch advanced physical time")
            kind = "start" if e["kind"] == "task_started" else "reinforce"
            record(before, j, kind, w._crews[j].tolist())
            next_transit[j] = w.time + 12.
        elif e["kind"] == "task_completed":
            j, ids = e["target_id"], sorted(e["released_members"])
            if (j in releases or w.time != w.completion_times[j] or not 3 <= len(ids) <= 6
                    or not np.all(w.release_time[ids] == w.time) or not np.all(w.status[ids] == "IDLE")):
                raise AssertionError("Invalid physical release")
            # Capture now. A later integration step clears the exited target's velocity.
            releases[j] = dict(time_s=w.time, members=ids,
                states={str(i):w.state[i].tolist() for i in ids},
                target_pos=w.target_pos[j].tolist(), target_vel=w.target_vel[j].tolist())

    def sample(before, after, action):
        if w.done:
            return
        for t in after["targets"]:
            j = t["id"]
            if not t["members"] or t["confirmed"]:
                continue
            if w.time + 1e-9 >= next_transit[j]:
                record(after, j, "transit", t["members"])
                next_transit[j] += 12.
            if t["hold"] > 0. and j not in hold_seen:
                hold_seen.add(j)
                record(after, j, "first_hold", t["members"])

    result = run_mission(w, controller, monitor, event_callback=event, step_callback=sample)
    if (not w.done or result.constraint_violations or set(releases) != set(result.confirmed)
            or w.safety_filter.calls != w.control_steps):
        raise AssertionError("Invalid or truncated execution")
    measured = [finish(row, w, releases) for row in rows.values()]
    started = [r["target_id"] for r in measured if r["event"] == "start"]
    if len(set(started)) != len(started) or len(started) != np.isfinite(w.started_at).sum():
        raise AssertionError("Missing dispatch observations")
    return dict(**source, arm=arm, intervention_executed=monitor.used,
                scene_sha256=sha256(canonical_bytes(scene)).hexdigest(), config=w.config,
                dispatches=w.dispatch_log, events=result.events, releases=releases, reason=w.reason,
                elapsed_s=w.time, collision=w.last_collision, contact=collision_context(w.last_collision,w.assignments),
                hold_resets=w.hold_resets.tolist(), schedule_calls=result.schedule_calls,
                unstarted=np.flatnonzero(~np.isfinite(w.started_at)).tolist(),
                controls=w.control_steps, minimum_separation_m=w.minimum_separation,
                safety_interventions=w.safety_filter.interventions, rows=measured)


def job(args):
    from control.course_controller import CourseController
    scene, arm, out, assets = args
    policy = CourseController(weights(assets, 41), weight=.1)
    record = collect(scene, policy, DispatchBaseline(seed=41), arm=arm)
    path = out/"sources"/f"{scene['seed']}.json"
    atomic_json(path, record)
    print(scene["seed"], arm, record["reason"], len(record["rows"]), flush=True)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=("train", "dev"), default="train")
    p.add_argument("--start-index", type=int, default=2000)
    p.add_argument("--count", type=int, default=128)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    cases = list(design(a.split, a.start_index, a.count))
    a.out.mkdir(parents=True, exist_ok=False)
    plan = dict(schema="physical-course-calibration-v1", split=a.split, checkpoint_sha256=file_sha256(weights(a.assets,41)),
                controller="formation-course-v1", actor_weight=.1, scheduler="DispatchBaseline", seed=41,
                integrator="midpoint", dt_sim=.05, role_frame=COURSE_FRAME, script_sha256=file_sha256(__file__),
                world_sha256=file_sha256(ROOT/"env/world.py"), formal_evaluation=False, sources=[dict(id=s["id"], arm=arm,
                    source_group=s["design"]["source_group"], sha256=sha256(canonical_bytes(s)).hexdigest())
                    for s,arm in cases])
    atomic_json(a.out/"plan.json", plan)
    from evaluate_foundation import _worker_init
    with ProcessPoolExecutor(a.workers, initializer=_worker_init) as pool:
        files = list(pool.map(job, [(s, arm, a.out, a.assets) for s,arm in cases]))
    stats, events, labels, starts, interventions = Counter(), Counter(), Counter(), Counter(), Counter()
    for path in files:
        record = json.loads(path.read_bytes())
        stats[record["reason"]] += 1
        interventions[record["arm"]] += int(record["intervention_executed"])
        for r in record["rows"]:
            events[r["event"]] += 1
            labels[r["observation"]] += 1
            if r["event"] == "start":
                starts[len(r["members"])] += 1
    summary = dict(source_groups=len(cases), terminals=stats, events=events, observations=labels,
                   initial_sizes=starts, interventions=interventions, source_files={f.name:file_sha256(f) for f in files},
                   plan_sha256=file_sha256(a.out/"plan.json"))
    atomic_json(a.out/"summary.json", summary)


if __name__ == "__main__":
    main()
