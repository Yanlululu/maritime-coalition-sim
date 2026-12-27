"""Re-run the same training sources under a separately trained course actor.

The learned Adapter chooses its own mix. The script accepts only committed
course-SAC inference format, never a legacy actor or a fixed transfer weight.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control.trained_course import TrainedCourseController
from data.records import atomic_json, file_sha256
from env.scenarios import canonical_bytes
from env.world import COURSE_FRAME
from scheduling.dispatch_baseline import DispatchBaseline
from scripts.collect_calibration_cohort import collect, design


def job(args):
    scene, arm, out, actor, digest, guard = args
    if file_sha256(actor) != digest:
        raise ValueError("Actor changed during collection")
    policy = TrainedCourseController(actor)
    if policy.weight is not None or file_sha256(actor) != digest:
        raise ValueError("Expected the frozen learned Adapter")
    if guard:
        from env.encounter_guard import EncounterWorld
        result = collect(scene, policy, DispatchBaseline(seed=41), arm=arm, world_class=EncounterWorld)
    else:
        result = collect(scene, policy, DispatchBaseline(seed=41), arm=arm)
    path = out/"sources"/f"{scene['seed']}.json"
    atomic_json(path, result)
    print(scene["seed"], arm, result["reason"], len(result["rows"]), flush=True)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--actor", required=True, type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start-index", type=int, default=2000)
    p.add_argument("--count", type=int, default=128)
    p.add_argument("--encounter-guard", action="store_true", help="Collect a separate guarded training cohort")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.workers < 1:
        p.error("Positive process count required")
    sources = list(design("train", args.start_index, args.count))
    digest = file_sha256(args.actor)
    plan = dict(schema="physical-course-calibration-v1", split="train", checkpoint_sha256=digest,
                controller=TrainedCourseController.version, actor_weight=None,
                scheduler="DispatchBaseline", seed=41, integrator="midpoint", dt_sim=.05,
                role_frame=COURSE_FRAME, script_sha256=file_sha256(__file__),
                collector_sha256=file_sha256(ROOT/"scripts/collect_calibration_cohort.py"),
                actor_code_sha256=file_sha256(ROOT/"control/trained_course.py"),
                world_sha256=file_sha256(ROOT/"env/world.py"), formal_evaluation=False,
                sources=[dict(id=scene["id"], arm=arm, source_group=scene["design"]["source_group"],
                              sha256=sha256(canonical_bytes(scene)).hexdigest()) for scene, arm in sources])
    if args.encounter_guard:
        from env.encounter_guard import VERSION
        plan.update(safety_projection=VERSION, guard_sha256=file_sha256(ROOT/"env/encounter_guard.py"))
    args.out.mkdir(parents=True, exist_ok=False)
    atomic_json(args.out/"plan.json", plan)
    from evaluate_foundation import _worker_init
    with ProcessPoolExecutor(args.workers, initializer=_worker_init) as pool:
        files = list(pool.map(job, [(s, arm, args.out, args.actor, digest, args.encounter_guard) for s, arm in sources]))
    stats, events, labels, starts, interventions = Counter(), Counter(), Counter(), Counter(), Counter()
    for expected, path in zip(plan["sources"], files, strict=True):
        record = json.loads(path.read_bytes())
        if (record["source_group"] != expected["source_group"] or record["scene_sha256"] != expected["sha256"]
                or record["config"].get("safety_projection") != plan.get("safety_projection")
                or record["split"] != "train" or record["arm"] != expected["arm"]):
            raise ValueError("Source deviated from fixed training plan")
        stats[record["reason"]] += 1
        interventions[record["arm"]] += int(record["intervention_executed"])
        for row in record["rows"]:
            events[row["event"]] += 1
            labels[row["observation"]] += 1
            if row["event"] == "start":
                starts[len(row["members"])] += 1
    atomic_json(args.out/"summary.json", dict(source_groups=len(files), terminals=stats,
        events=events, observations=labels, initial_sizes=starts, interventions=interventions,
        source_files={f.name:file_sha256(f) for f in files}, plan_sha256=file_sha256(args.out/"plan.json")))


if __name__ == "__main__":
    main()
