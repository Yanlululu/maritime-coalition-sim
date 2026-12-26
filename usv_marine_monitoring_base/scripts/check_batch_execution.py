"""Prospective end-to-end diagnostic with one budget declared before generation."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from baselines.continuous_feedback import ContinuousFeedback
from data.records import atomic_json, file_sha256, implementation_fingerprint
from data.thesis_protocol import collision_context
from env.scenarios import canonical_bytes
from env.thesis import generate_batch
from env.world import World
from scheduling import run_mission
from scheduling.thesis_scheduler import ThesisScheduler

BUDGET = 210.
STEPS = (.05, .025)
# Four encounter families per scale, with disjoint source seeds.
DESIGN = [(n,m,i+offset) for n,m,offset in ((6,3,0),(9,4,100)) for i in range(4)]


def run(job):
    scene, dt = job
    world = World(scene, config={"dt_sim":dt})
    scheduler = ThesisScheduler(seed=41, epsilon=.01, draws=3)
    digest = sha256()
    def record(before, after, action):
        digest.update(np.r_[world.time, world.state.ravel(), world.target_pos.ravel(),
                           world.assignments, world.hold, world.confirmed, world.last_action.ravel()].tobytes())
    mission = run_mission(world, ContinuousFeedback(), scheduler, step_callback=record)
    if mission.constraint_violations or not world.done:
        raise AssertionError("Unexpected truncation or hard constraint violation")
    schedules = [e for e in mission.events if e["kind"] == "schedule"]
    first = {}
    reused = 0
    for d in world.dispatch_log:
        for i in d["members"]:
            if i in first:
                finish = mission.completion_times.get(first[i])
                if finish is None or finish > d["time"]:
                    raise AssertionError("Overlapping assignment")
                reused += 1
            first[i] = d["target_id"]
    return dict(scene=scene["id"], dt=dt, outcome=world.reason, time=world.time,
                confirmed=mission.completion_times, assignments=world.dispatch_log, reused_members=reused,
                resets=world.hold_resets.tolist(), collision=collision_context(world.last_collision,world.assignments),
                calls=len(schedules), unsupported=sum(not e["decision"]["metadata"]["valid"] for e in schedules),
                trace_sha256=digest.hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    scenes = [generate_batch(*d, split="dev", deadline=BUDGET) for d in DESIGN]
    jobs = [(s,dt) for dt in STEPS for s in scenes]
    plan = dict(dev_only=True, D=BUDGET, controller=ContinuousFeedback.version,
                scheduler="ThesisScheduler", estimator="DispatchProxy", calibrated=False,
                steps=STEPS, sources={s["id"]:sha256(canonical_bytes(s)).hexdigest() for s in scenes},
                implementation=implementation_fingerprint(ROOT)["sha256"],
                controller_sha256=file_sha256(ROOT/"baselines/continuous_feedback.py"),
                script_sha256=file_sha256(__file__))
    atomic_json(args.out/"plan.json", plan)
    with ProcessPoolExecutor(args.workers) as pool:
        records = list(pool.map(run, jobs))
    totals = {}
    for dt in STEPS:
        cases = [r for r in records if r["dt"] == dt]
        totals[str(dt)] = dict(outcomes=Counter(r["outcome"] for r in cases),
                  confirmations=sum(len(r["confirmed"]) for r in cases),
                  reuse_cases=sum(r["reused_members"] > 0 for r in cases),
                  unsupported=sum(r["unsupported"] for r in cases), calls=sum(r["calls"] for r in cases))
    atomic_json(args.out/"summary.json", dict(plan=plan, totals=totals, cases=records))
    print(totals)
