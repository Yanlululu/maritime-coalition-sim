"""Run the fixed development controller through physical release and reassignment."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from math import atan2, cos, dist, sin
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from control.controller import FusionController
from data.records import atomic_json, canonical_json, file_sha256
from data.thesis_protocol import with_batch_deadline
from env.scenarios import benchmark_scenes, validate_scene
from env.thesis import generate_batch
from env.world import World
from scheduling import run_mission
from scheduling.thesis_scheduler import ThesisScheduler
from scripts.diagnose_thesis import DEV, weights


def relay(n, speed):
    """Two moving targets, all boats initially outside the annulus.

    A controlled continuity check, not a draw from the v1.2 benchmark.
    """
    scene = generate_batch(n, 2, n, split="dev", deadline=190.)
    scene["id"] = scene["design"]["source_group"] = f"relay-dev-{n}-{speed}"
    scene["design"] = dict(deadline_protocol=scene["config"]["deadline_protocol"],
                           source_group=scene["id"], geometry="controlled_two_linear",
                           generator_version=3, diagnostic_only=True)
    scene["current"] = [0., 0.]
    angles = np.arange(n)*2*np.pi/n
    pos = np.column_stack([np.cos(angles), np.sin(angles)])*33.
    scene["usv_state"] = np.column_stack([pos, angles+np.pi, np.zeros((n,3))]).tolist()
    scene["target_pos"] = [[0., 0.], [60., 0.]]
    for j in range(2):
        scene["targets"][j] = dict(id=j, mode="linear", difficulty="low" if speed < 1. else "medium",
            agility=1., max_turn_rate=.07, max_speed=speed+.05, cruise_heading=0., cruise_speed=speed,
            acceleration_max=.3, response_time=1.5, deadline=190.)
        scene["target_velocity"][j] = [speed, 0.]
        scene["target_heading"][j] = 0.
    return validate_scene(scene)


def check_case(args):
    scene, model, root, out, run = args
    world = World(scene, config={"dt_sim": .025} if run==2 else None)
    path = weights(root, 41) if model == "ARBoids" else None
    controller = FusionController(path, baseline=model, seed=41)
    if path:
        contract = controller.actor.spec.metadata()
        if contract["schema"] != "marine-fusion-external-context-v5" or contract["packed_dim"] != 77:
            raise ValueError("Unexpected fusion observation")
    scheduler = ThesisScheduler(epsilon=.01, seed=41, draws=3)
    predictions, observations, actions, events, errors = {}, [], [], [], []
    # Compare the latest forecast strictly BEFORE confirmation with physical
    # pose. Also retain the first dispatch prediction for long-horizon error.
    def observe(e):
        kind = e["kind"]
        if kind == "schedule":
            decision = e["decision"]
            decoded = scheduler.last_decode
            if decoded is not None:
                for j, timing in decoded.timings.items():
                    if len(world._crews[j]):
                        predictions.setdefault(j, []).append((world.time, timing))
            events.append(dict(kind=kind, time=world.time, **decision))
        elif kind == "task_completed":
            j = e["target_id"]
            for i in e["released_members"]:
                if world.status[i] != "IDLE" or world.release_time[i] != world.time:
                    raise AssertionError("Physical release clock mismatch")
                if j not in predictions:
                    continue
                for origin, (when, pred) in zip(("first", "latest"), (predictions[j][0], predictions[j][-1])):
                    if i not in pred.release_states:
                        continue
                    nominal = pred.release_states[i]
                    delta = nominal["heading"] - world.state[i, 2]
                    errors.append(dict(origin=origin, target=j, member=i, age_s=world.time-when,
                        completion_abs_s=abs(world.time-pred.completion_time),
                        position_m=dist(nominal["position"], world.state[i, :2]),
                        heading_rad=abs(atan2(sin(delta),cos(delta))),
                        speed_vector_mps=dist(nominal["velocity"], world.boat_velocities()[i])))
            events.append(e)
        elif kind in ("usvs_released","task_started","task_reinforced"):
            events.append(e)

    def sample(before, after, action):
        observations.append(np.r_[world.time, world.state.ravel(), world.target_pos.ravel(),
                                  world.assignments, world.hold, world.confirmed])
        actions.append(np.r_[action.ravel(),world.last_action.ravel()])

    mission = run_mission(world, controller, scheduler, event_callback=observe, step_callback=sample)
    if mission.constraint_violations or not world.done:
        raise AssertionError("Physical or scheduling failure")
    digest = sha256(np.asarray(observations).tobytes() + np.asarray(actions).tobytes()).hexdigest()
    key = f'{scene["id"]}-{model}-{run}'
    directory = out / "raw"
    np.savez_compressed(directory/(key+".npz"), states=observations, actions=actions)
    atomic_json(directory/(key+".json"), dict(events=events, forecast_errors=errors, scene=scene))
    used, reuse = set(), 0
    for d in world.dispatch_log:
        if used.intersection(d["members"]):
            reuse += 1
        used.update(d["members"])
    schedules = [e for e in events if e["kind"]=="schedule"]
    return dict(scene=scene["id"], controller=model, dt_s=world.dt_sim,
                trace_sha256=digest, reason=world.reason, resets=world.hold_resets.tolist(),
                schedules=len(schedules),
                unsupported_with_pending=sum(bool(e["metadata"].get("waiting_for_supported_plan"))
                                              and bool(e["pending_order"]) for e in schedules),
                elapsed_s=world.time, constrained_errors=len(mission.constraint_violations),
                no_supported_plan=sum(bool(e["metadata"].get("waiting_for_supported_plan"))
                                      for e in events if e["kind"]=="schedule"),
                confirmations=mission.completion_times, reuse_events=reuse,
                dispatches=[(r["time"], r["target_id"], list(r["members"])) for r in world.dispatch_log],
                errors=errors)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/"raw").mkdir()
    sources = [relay(n, v) for n,v in product((3,4,5),(.7,1.3))]
    cases = [with_batch_deadline(s) for g in ("6_3","9_4") for _,s in list(benchmark_scenes(DEV,[g]))[:4]]
    jobs = [(s,m,args.assets,args.out,0) for s,m in product(sources+cases,("ARBoids","Boids"))]
    jobs += [(s,"ARBoids",args.assets,args.out,1) for s in sources]
    jobs += [(s,"ARBoids",args.assets,args.out,2) for s in sources]
    plan = dict(refinement="run 2: halve integration dt to .025, common .2 s control",
                model_sha256=file_sha256(weights(args.assets,41)), schema="marine-fusion-external-context-v5",
                uses_formal_scenes=False, scheduler="ThesisScheduler dispatch proxy, uncalibrated",
                cases=[(j[0]["id"],j[1],j[4]) for j in jobs])
    atomic_json(args.out/"plan.json", plan)
    from evaluate_foundation import _worker_init
    with ProcessPoolExecutor(args.workers,initializer=_worker_init) as pool:
        rows = list(pool.map(check_case, jobs))
    primary_end = len(rows) - 2*len(sources)
    main_rows = rows[:primary_end]
    repeats, refined = rows[primary_end:primary_end+len(sources)], rows[primary_end+len(sources):]
    errors = [e for r in main_rows for e in r["errors"]]
    report = {}
    for origin in ("first","latest"):
        selected = [e for e in errors if e["origin"] == origin]
        report[origin] = dict(member_forecasts=len(selected),
              medians={k:float(np.median([e[k] for e in selected])) for k in
                       ("age_s","completion_abs_s","position_m","heading_rad","speed_vector_mps")} if selected else {})
    for row in rows:
        row.pop("errors")
    for a,b in zip(main_rows[:len(sources)*2:2],repeats,strict=True):
        if canonical_json(a) != canonical_json(b):
            raise AssertionError("Inconsistent fixed-policy replay")
    final = dict(checkpoint=plan["model_sha256"], scheduler=plan["scheduler"], repeated_identical=len(sources),
                 release_error=report, cases=main_rows, refined=refined)
    atomic_json(args.out/"summary.json", final)
    print(json.dumps({k:v for k,v in final.items() if k not in ("cases", "refined")}))


if __name__ == "__main__":
    main()
