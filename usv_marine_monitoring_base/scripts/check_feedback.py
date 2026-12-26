"""Pair two integration steps for an untrained active feedback rule on dev only."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines.continuous_feedback import ContinuousFeedback
from data.records import atomic_json, atomic_npz, file_sha256
from data.thesis_protocol import collision_context
from env.scenarios import canonical_bytes
from env.world import World
from scheduling import EXECUTION_POLICY_VERSION, Fixed3Parallel, ensure_fleet_execution_controller
from scheduling.engine import mission_boundaries
from scripts.diagnose_execution import NUMERICAL_SCREEN, design, execution_files, sensitivity
from scripts.validate_relay import relay

STEPS = (.05, .025)


def scenes():
    for scene, _, arm, _, dt in design():
        if arm == "rolling" and dt == STEPS[0]:
            yield "dev", scene
    for n, speed in product((3, 4, 5), (.7, 1.3)):
        yield "relay", relay(n, speed)


def run(scene, dt, out):
    world = World(scene, config={"dt_sim": dt})
    if scene["split"] != "dev" or world.dt_control != .2 or not world.config["safety_enabled"]:
        raise ValueError("Expected guarded dev cases with fixed control interval")
    controller = ensure_fleet_execution_controller(ContinuousFeedback())
    driver = mission_boundaries(world, Fixed3Parallel())
    boundary = next(driver)
    trace = {k: [] for k in ("time", "state", "target_pos", "target_vel", "hold", "hold_resets",
                             "assignments", "confirmed", "action", "projected")}
    while True:
        for k in ("time", "state", "target_pos", "target_vel", "hold", "hold_resets", "assignments", "confirmed"):
            trace[k].append(np.copy(getattr(world, k)))
        if boundary.done:
            break
        command = controller.act(world)
        trace["action"].append(command)
        boundary = driver.send(command)
        trace["projected"].append(world.last_action.copy())
    if not world.done or boundary.result.constraint_violations:
        raise AssertionError("Unexpected mission termination or invalid dispatch")
    key = out/"raw"/f"{scene['id']}-{round(dt*1000)}ms"
    arrays = {name: np.asarray(values) for name, values in trace.items()}
    atomic_npz(str(key)+".npz", **arrays)
    contact = world.last_collision
    tasks = {i: dict(completion_s=float(t) if np.isfinite(t) else None, resets=int(world.hold_resets[i]))
             for i, t in enumerate(world.completion_times)}
    record = dict(scene=scene["id"], arm=controller.version, dt=dt, reason=world.reason, elapsed_s=world.time,
                  tasks=tasks, collision=collision_context(contact, world.assignments),
                  contact_ids=[contact["first"], contact["second"]] if contact else None)
    atomic_json(str(key)+".json", dict(result=record, scene=scene, config=world.config, collision=contact,
                                      dispatches=world.dispatch_log, lifecycle=world.lifecycle))
    return record, arrays


def pair(job):
    group, scene, out = job
    (coarse, a), (fine, b) = [run(scene, dt, out) for dt in STEPS]
    return dict(group=group, **sensitivity(coarse, fine, a, b))


def totals(rows):
    result = dict(scenes=len(rows), review_required=sum(r["review_required"] for r in rows))
    for side in ("coarse", "fine"):
        items = [r[side] for r in rows]
        result[side] = dict(dt_s=items[0]["dt_s"], terminal=dict(Counter(r["terminal"] for r in items)),
                            collisions=dict(Counter(r["context"] for r in items if r["context"])),
                            confirmations=sum(t is not None for r in items for t in r["confirmed_s"]),
                            targets=sum(len(r["confirmed_s"]) for r in items),
                            hold_resets=sum(sum(r["resets"]) for r in items))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cohorts = list(scenes())
    files = execution_files()
    for path in ("scripts/validate_relay.py", "scripts/diagnose_execution.py", "scripts/check_feedback.py",
                 "baselines/continuous_feedback.py"):
        files[path] = file_sha256(ROOT/path)
    plan = dict(controller=ContinuousFeedback.version, idle=EXECUTION_POLICY_VERSION,
                scheduler="Fixed3Parallel", control_s=.2, dt_s=STEPS, numerical_screen=NUMERICAL_SCREEN,
                cases={s["id"]: sha256(canonical_bytes(s)).hexdigest() for _, s in cohorts}, files=files)
    atomic_json(args.out/"plan.json", plan)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(pair, [(g, s, args.out) for g, s in cohorts]))
    totals_by_group = {g: totals([r for r in rows if r["group"] == g]) for g in ("dev", "relay")}
    summary = dict(plan=plan, totals=totals_by_group, cases=rows,
                   scope="Development only. Different active controller, no single-factor causal attribution.")
    atomic_json(args.out/"summary.json", summary)
    print(json.dumps(totals_by_group))


if __name__ == "__main__":
    main()
