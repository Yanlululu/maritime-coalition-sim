"""Trace measured collisions at the original control and integration resolutions.

Replay the logged dispatches exactly, with the original controller and guarded
physics. The scheduler is not reoptimized. The collision pair is selected for
logging only. Neither the pair nor any future outcome enters the controller.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.records import atomic_json, canonical_json, file_sha256
from env.dynamics import MASS, derivative, to_thrust
from env.scenarios import canonical_bytes
from env.thesis import SEEDS, generate_batch
from env.world import World
from scheduling.base import ScheduleDecision
from scheduling.execution import FleetExecutionController


def require(ok, message):
    if not ok:
        raise ValueError(message)


def swept_segment(a, b, radius):
    """Minimum range and first crossing of the safety circle on one accepted chord."""
    delta = b-a
    speed2 = float(delta @ delta)
    t = np.clip(-float(a @ delta)/speed2, 0., 1.) if speed2 else 0.
    distance = float(np.linalg.norm(a+t*delta))
    entry = None
    if distance < radius:
        if np.linalg.norm(a) <= radius:
            entry = 0.
        else:
            x = float(a @ delta)
            c = float(a @ a)-radius**2
            entry = c / (-x+np.sqrt(max(0., x*x-speed2*c)))
    return distance, t, entry


class TraceWorld(World):
    """Record each segment seen by the unchanged continuous collision check."""

    def _collision(self, old_boats, old_targets):
        result = super()._collision(old_boats, old_targets)
        # The constructor also validates the initial pose before tracing starts.
        if hasattr(self, "pair"):
            i, j, target = self.pair
            other = self.target_pos[j] if target else self.state[j, :2]
            before = old_boats[i] - (old_targets[j] if target else old_boats[j])
            after = self.state[i, :2]-other
            distance, t, entry = swept_segment(before, after, self.r_safe)
            dt = self.time-self.previous_time
            self.segments.append(dict(
                end_s=self.time, min_m=distance, minimum_s=self.previous_time+t*dt,
                entry_s=None if entry is None else self.previous_time+entry*dt,
                first_state=self.state[i].copy(), second_position=other.copy(),
                second_velocity=(self.target_vel[j] if target else self.boat_velocities()[j]).copy()))
            self.previous_time = self.time
        return result


def guard_geometry(world, raw):
    """Reconstruct the pair half-space and its exact maximum over the actuator box.

    An unconverged full projection does not by itself prove infeasibility.
    A negative maximum margin proves this single active linear constraint
    cannot be met even without the others. This is not a reachability proof
    for the nonlinear vessel or for a different control instant.
    """
    i, j, target = world.pair
    h = world.safety_filter.horizon
    position, velocity = world.state[:, :2], world.boat_velocities()
    relative = position[i] - (world.target_pos[j] if target else position[j])
    dv = velocity[i] - (world.target_vel[j] if target else velocity[j])
    distance = np.linalg.norm(relative)
    normal = relative/distance
    closing = -float(normal @ dv)
    tcpa = max(0., -float(relative @ dv)/max(1e-12, float(dv @ dv)))
    cpa = np.linalg.norm(relative+tcpa*dv)
    short_cpa = np.linalg.norm(relative+min(h, tcpa)*dv)
    safe = world.r_safe
    # The active course rule and the idle adapter have different triggers.
    miss = distance*abs(normal[0]*dv[1]-normal[1]*dv[0])/max(.01, np.linalg.norm(dv))
    warning = (np.clip((safe+4.-miss)/3., 0., 1.) * np.clip(closing/.8, 0., 1.)
               * np.clip((safe+4.+closing*3.2-distance)/6., 0., 1.))
    radial = safe*max(0., closing)/max(distance-safe, .25*safe)
    rates = derivative(world.state, to_thrust(raw), world.current)
    yaw, u, v, r = world.state[:, 2:].T
    c, s = np.cos(yaw), np.sin(yaw)
    ax, ay = rates[:, 3]-r*v, rates[:, 4]+r*u
    acceleration = np.column_stack((c*ax-s*ay, s*ax+c*ay))
    projected = position+h*velocity+.5*h*h*acceleration
    other = world.target_pos[j]+h*world.target_vel[j] if target else projected[j]
    gain = .5*h*h*750./MASS[0]*np.column_stack((c, s))
    row = np.zeros_like(raw)
    row[i] = normal @ gain[i]
    if not target:
        row[j] = -normal @ gain[j]
    margin = float(normal @ (projected[i]-other))-safe
    best = margin+float(np.sum(row*(np.sign(row)-raw)))
    return dict(range_m=distance, closing_mps=closing, tcpa_s=tcpa, cpa_m=cpa,
                course_warning=warning if world.assignments[i] >= 0 else None,
                idle_repulsion_mps=radial if world.assignments[i] < 0 else None,
                projected_risk=bool(closing > 0 and cpa < safe), guard_cpa_m=short_cpa,
                guard_active=bool(short_cpa <= safe+.1), raw_margin_m=margin, best_margin_m=best), row


def hull(world, details, uid):
    velocity = world.boat_velocities()[uid]
    return dict(id=uid, state=world.state[uid].copy(), velocity=velocity, speed_mps=np.linalg.norm(velocity),
                target_id=int(world.assignments[uid]), status=str(world.status[uid]),
                release_s=float(world.release_time[uid]), idle_override=bool(details["idle_override"][uid]),
                rule=details["boids"][uid], decision=details["decision"][uid], weight=details["theta"][uid, 0],
                policy=details["policy_action"][uid], requested=details["action"][uid])


def advance(world, fleet):
    i, j, target = world.pair
    details = fleet.action_details(world)
    request = details["action"]
    raw = np.clip(request, -1., 1.)
    frame, row = guard_geometry(world, raw)
    boats = [hull(world, details, uid) for uid in ([i] if target else [i, j])]
    frame.update(time_s=world.time, boats=boats, index=world.control_steps)
    if target:
        velocity = world.target_vel[j].copy()
        frame.update(target_pos=world.target_pos[j].copy(), target_velocity=velocity,
                     target_speed_mps=np.linalg.norm(velocity), target_members=world._crews[j].tolist())
    world.segments = []
    world.step(request)
    guard = world.safety_filter
    require(np.array_equal(world.last_raw_action, raw), "Pre-projection action changed")
    for boat in boats:
        uid = boat["id"]
        boat.update(projected=world.last_action[uid], thrust_n=world.last_thrust[uid],
                    changed=bool(guard.last_mask[uid]),
                    delta_norm=float(np.linalg.norm(world.last_action[uid]-raw[uid])))
    margin = frame["raw_margin_m"] + float(np.sum(row*(world.last_action-raw)))
    frame.update(end_s=world.time, segments=world.segments,
                 pair_intervention=any(b["changed"] for b in boats),
                 global_predicted_feasible=guard.last_prediction_feasible,
                 global_guard_cpa_m=guard.last_predicted_clearance, projected_margin_m=margin,
                 pair_constraint_unmet=frame["guard_active"] and margin < -1e-8,
                 pair_box_infeasible=frame["guard_active"] and frame["best_margin_m"] < -1e-8)
    if frame["guard_active"]:
        require(guard.last_prediction_feasible is not None, "Guard did not activate")
        if frame["pair_constraint_unmet"]:
            require(not guard.last_prediction_feasible, "Pair and global guard disagree")
    return frame


def summarize(frames, record, world):
    def point(frame):
        first = frame["boats"][0]
        return dict(time_s=frame["time_s"], lead_s=world.time-frame["time_s"], range_m=frame["range_m"],
                    closing_mps=frame["closing_mps"], speed_mps=first["speed_mps"],
                    other_speed_mps=frame["target_speed_mps"] if "target_pos" in frame
                    else frame["boats"][1]["speed_mps"],
                    assigned=first["target_id"], idle=first["idle_override"], guard_cpa_m=frame["guard_cpa_m"],
                    requested=first["requested"], projected=first["projected"], best_margin_m=frame["best_margin_m"],
                    projected_margin_m=frame["projected_margin_m"])

    def first(predicate):
        return next((point(f) for f in frames if predicate(f)), None)

    marks = dict(first_course_warning=first(lambda f: (f["course_warning"] or 0) > 0),
                 first_closing_cpa_inside=first(lambda f: f["projected_risk"]),
                 first_guard=first(lambda f: f["guard_active"]),
                 first_projected=first(lambda f: f["guard_active"] and f["pair_intervention"]),
                 first_unmet=first(lambda f: f["pair_constraint_unmet"]),
                 first_box_infeasible=first(lambda f: f["pair_box_infeasible"]),
                 final_control=point(frames[-1]))
    k = len(frames)
    while k and frames[k-1]["projected_risk"]:
        k -= 1
    marks["terminal_cpa_episode"] = point(frames[k]) if k < len(frames) else None
    segments = [s for f in frames for s in f["segments"]]
    minimum = min(segments, key=lambda s:s["min_m"])
    require(abs(minimum["min_m"]-record["collision"]["distance"]) < 1e-9, "Swept distance mismatch")
    guard = world.safety_filter
    return dict(scene_id=record["scene_id"], contact=record["contact"], collision=record["collision"],
                release_s=frames[-1]["boats"][0]["release_s"], controls=len(frames), physics=len(segments),
                min_pair_m=minimum["min_m"], min_s=minimum["minimum_s"], min_all_m=world.minimum_separation,
                first_entry_s=next(s["entry_s"] for s in segments if s["entry_s"] is not None),
                pair_guard_frames=sum(f["guard_active"] for f in frames),
                guarded_pair_changes=sum(f["guard_active"] and f["pair_intervention"] for f in frames),
                pair_unmet=sum(f["pair_constraint_unmet"] for f in frames),
                pair_infeasible=sum(f["pair_box_infeasible"] for f in frames),
                global_guard_frames=guard.risk_activations, global_infeasible=guard.infeasible_predictions,
                global_boat_interventions=guard.interventions, marks=marks)


def replay(record, controller):
    first = record["rows"][0]["state"]
    split = record["split"]
    scene = generate_batch(first["n_usv"], first["n_targets"], record["seed"]-SEEDS[split],
                           split=split, deadline=record["deadline_s"])
    require(sha256(canonical_bytes(scene)).hexdigest() == record["scene_sha256"], "Scene mismatch")
    world = TraceWorld(scene, config=record["config"])
    contact = record["collision"]
    world.pair = (contact["first"], contact["second"], contact["reason"] == "target_collision")
    world.previous_time = 0.
    schedule = {e["time"]:e["decision"] for e in record["events"] if e["kind"] == "schedule"}
    require(len(schedule) == record["schedule_calls"], "Repeated schedule at the same control instant")
    observed = defaultdict(list)
    for row in record["rows"]:
        observed[row["time_s"]].append(row["state"])
    fleet = FleetExecutionController(controller)
    frames, releases = [], {}
    while not world.done:
        for state in observed.pop(world.time, ()):
            require(canonical_json(state) == canonical_json(world.global_state()), "Physical snapshot diverged")
        if world.time in schedule:
            world.apply_decision(ScheduleDecision.from_dict(schedule.pop(world.time)))
        frames.append(advance(world, fleet))
        for j in world.last_completed:
            ids = np.flatnonzero(world.release_time == world.time)
            # A simultaneous release may span several tasks. Recover this
            # task's actual assignment from orders rather than using a prediction.
            members = sorted(i for d in world.dispatch_log if d["target_id"] == j for i in d["members"])
            require(set(members) <= set(ids), "Release time changed")
            releases[str(j)] = dict(time_s=world.time, members=members,
                states={str(i):world.state[i].tolist() for i in members},
                target_pos=world.target_pos[j].tolist(), target_vel=world.target_vel[j].tolist())
    require(not schedule and not observed and world.dispatch_log == record["dispatches"], "Order replay diverged")
    require(releases == record["releases"] and world.hold_resets.tolist() == record["hold_resets"],
            "Release or hold reset diverged")
    require(world.last_collision == contact and world.reason == record["reason"]
            and world.minimum_separation == record["minimum_separation_m"] and world.time == record["elapsed_s"]
            and world.control_steps == record["controls"] and world.safety_filter.calls == world.control_steps
            and world.safety_filter.interventions == record["safety_interventions"], "Terminal replay diverged")
    return summarize(frames, record, world), frames


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", nargs="+", type=int, help="By default replay every collision in this cohort")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--actor", type=Path)
    group.add_argument("--assets", type=Path)
    args = p.parse_args()
    from evaluate_foundation import _worker_init
    _worker_init()
    folder = args.folder
    plan = json.loads((folder/"plan.json").read_bytes())
    summary = json.loads((folder/"summary.json").read_bytes())
    require(summary["plan_sha256"] == file_sha256(folder/"plan.json") and not plan["formal_evaluation"]
            and plan["split"] in SEEDS, "Require unchanged train/dev cohort")
    require(not args.out.resolve().is_relative_to(folder.resolve()), "Write outside the historical cohort")
    policy = plan.get("controller", plan.get("policy"))
    if args.actor:
        from control.trained_course import TrainedCourseController
        require(policy in ("trained", TrainedCourseController.version), "Expected trained course actor")
        require(file_sha256(args.actor) == plan["checkpoint_sha256"], "Wrong checkpoint")
        controller = TrainedCourseController(args.actor)
    else:
        from control.course_controller import CourseController
        from scripts.diagnose_thesis import weights
        require(policy in ("transfer-0.10", CourseController.version), "Expected transfer controller")
        asset = weights(args.assets, plan["seed"])
        require(file_sha256(asset) == plan["checkpoint_sha256"], "Wrong transfer checkpoint")
        controller = CourseController(asset, weight=plan.get("actor_weight", .1))
    files = ["env/world.py", "env/safety.py", "env/dynamics.py", "env/targets.py", "env/geometry.py",
             "control/course_feedback.py", "control/guidance.py", "scheduling/execution.py",
             "control/trained_course.py" if args.actor else "control/course_controller.py"]
    implementation = {name:file_sha256(ROOT/name) for name in files}
    expected = plan.get("files", {"env/world.py":plan.get("world_sha256")})
    require(all(expected[k] == v for k, v in implementation.items() if k in expected), "Implementation mismatch")
    scenes = {s["id"]:s["sha256"] for s in plan["sources"]} if "sources" in plan else plan["scenes"]
    records = {}
    for name, digest in sorted(summary["source_files"].items()):
        path = folder/"sources"/name
        require(Path(name).name == name and file_sha256(path) == digest, "Source digest mismatch")
        r = json.loads(path.read_bytes())
        require(r["split"] == plan["split"] and scenes.get(r["scene_id"]) == r["scene_sha256"],
                "Unmatched source")
        if r["collision"] and (not args.seeds or r["seed"] in args.seeds):
            records[r["seed"]] = r, digest
    require(not args.seeds or set(records) == set(args.seeds), "Requested seed is missing or has no collision")
    args.out.mkdir(parents=True, exist_ok=False)
    results = {}
    for seed, (r, digest) in records.items():
        stats, frames = replay(r, controller)
        dst = args.out/f"{seed}.json"
        atomic_json(dst, dict(source_sha256=digest, config=r["config"], frames=frames,
                              lifecycle_orders=r["dispatches"], releases=r["releases"]))
        results[seed] = dict(stats, trace_sha256=file_sha256(dst), source_sha256=digest)
        print(seed, r["contact"], stats["pair_guard_frames"], stats["pair_infeasible"], flush=True)
    atomic_json(args.out/"summary.json", dict(
        schema="course-collision-replay-v1", plan_sha256=summary["plan_sha256"],
        cohort_sha256=file_sha256(folder/"summary.json"), controller=policy, checkpoint_sha256=plan["checkpoint_sha256"],
        script_sha256=file_sha256(__file__), implementation=implementation, results=results,
        scope="Logged orders, recomputed controller, unchanged physics. Focal pair chosen retrospectively.",
        definitions=dict(
            projected_risk="Closing, constant-velocity closest approach below safety radius, no time limit.",
            terminal_cpa_episode="Beginning of the uninterrupted projected risk through the final control decision.",
            guard="Closest approach over the original safety horizon at most safety radius plus 0.1 m.",
            margin="Projected separation along current normal minus safety radius, measured in metres.",
            pair_box_infeasible="Even the best allowed twin thrusts fail the active linearized pair constraint.",
            global_infeasible="Full guard fails its residual check after three projection passes.",
            entry="First crossing interpolated on an accepted physics segment. The logged stop is its endpoint.")))


if __name__ == "__main__":
    main()
