"""Paired, exploratory external-target intervention; never changes frozen actors."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines.observable_clearance import ExternalClearance
from control.controller import FusionController
from data.records import atomic_json, file_sha256
from data.thesis_protocol import with_batch_deadline, collision_context
from env.scenarios import benchmark_scenes
from env.world import World
from evaluate_foundation import _worker_init
from scheduling import run_mission, Fixed3Parallel
from scripts.diagnose_thesis import DEV, weights


def evaluate(job):
    source, root, guarded, dt = job
    world = World(with_batch_deadline(source), config={"dt_sim":dt})
    controller = FusionController(weights(root,41), baseline="ARBoids",seed=41)
    if guarded:
        controller = ExternalClearance(controller)
    mission = run_mission(world,controller,Fixed3Parallel())
    return dict(source=source["id"], intervention=guarded, dt=dt, outcome=world.reason,
                elapsed_s=world.time, confirmed=mission.confirmed,
                collision=collision_context(world.last_collision,world.assignments),
                changed_member_steps=getattr(controller,"overrides",0),
                guard_interventions=world.safety_filter.interventions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=2)
    args = parser.parse_args()
    sources = [s for group in ("6_3","9_4") for _,s in list(benchmark_scenes(DEV,[group]))[:4]]
    jobs = [(s,args.assets,enabled,dt) for s in sources for dt in (.05,.025) for enabled in (False,True)]
    args.out.mkdir(exist_ok=False)
    atomic_json(args.out/"plan.json",dict(controller=ExternalClearance.version, raw_actor=file_sha256(weights(args.assets,41)),
        selection="Exploratory repeat of the same eight dev cases. No model selection or formal use.",
        grid=[(s["id"],enabled,dt) for s,_,enabled,dt in jobs]))
    with ProcessPoolExecutor(args.workers,initializer=_worker_init) as pool:
        records = list(pool.map(evaluate,jobs))
    totals = {}
    for dt in (.05,.025):
        for enabled in (False,True):
            arm = [r for r in records if r["intervention"] == enabled and r["dt"] == dt]
            totals[f"{dt}-{'yield' if enabled else 'raw'}"] = dict(
                outcomes=Counter(r["collision"] or r["outcome"] for r in arm),
                confirmed=sum(len(r["confirmed"]) for r in arm))
    atomic_json(args.out/"summary.json",dict(totals=totals,episodes=records))
    print(totals)
