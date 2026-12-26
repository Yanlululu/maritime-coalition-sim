"""Isolate a change of safety projection in fresh, paired development missions.

These are physical reruns. Results from models calibrated under the original
guard cannot be used as efficacy estimates under the changed guard.
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from data.records import atomic_json, file_sha256
from env.course_guard import VERSION
from env.scenarios import canonical_bytes
from scripts.evaluate_course_stack import design
from scripts.run_thesis_batch import run


def pair(job):
    scene, actor, expected, out = job
    if file_sha256(actor)!=expected:
        raise ValueError("Actor changed during the experiment")
    record=dict(scene=scene["id"],seed=scene["seed"],budget=scene["config"]["horizon"])
    for kind in ("reactive","rate"):
        folder=out/str(scene["seed"])/kind
        observed=run(scene,folder,trained_course=actor,clearance_guard=kind=="rate")
        record[kind]=dict(reason=observed["reason"],confirmed=len(observed["confirmed"]),
            elapsed_s=observed["simulated_s"],min_distance=observed["min_distance"],
            unresolved=observed["unresolved_constraints"],interventions=observed["safety_interventions"],
            sha256=file_sha256(folder/"observed.json"))
    print(record["seed"],record["reactive"]["reason"],record["rate"]["reason"],flush=True)
    return record


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--actor",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--start-index",type=int,default=8200)
    p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    scenes=list(design(args.start_index,1))
    digest=file_sha256(args.actor)
    args.out.mkdir(parents=True,exist_ok=False)
    plan=dict(protocol=VERSION,actor=digest,control="course-trained-sac-v1",strategy="compare",
              estimator="MotionProxy",formal=False,script_sha256=file_sha256(__file__),
              scenes={s["id"]:sha256(canonical_bytes(s)).hexdigest() for s in scenes})
    atomic_json(args.out/"plan.json",plan)
    from evaluate_foundation import _worker_init
    with ProcessPoolExecutor(args.workers,initializer=_worker_init) as pool:
        rows=list(pool.map(pair,[(s,args.actor,digest,args.out) for s in scenes]))
    counts={k:Counter(r[k]["reason"] for r in rows) for k in ("reactive","rate")}
    transitions=Counter(r["reactive"]["reason"]+" to "+r["rate"]["reason"] for r in rows)
    atomic_json(args.out/"summary.json",dict(counts=counts,transitions=transitions,rows=rows,
                                            plan_sha256=file_sha256(args.out/"plan.json")))
    print(counts,transitions)


if __name__=="__main__":
    main()
