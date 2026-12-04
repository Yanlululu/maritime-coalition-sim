"""Independent pre-freeze physical pilot; every attempted outcome is retained."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse,concurrent.futures,hashlib,json,os,time
from datetime import datetime,timezone
import numpy as np
from env.world import World
from env.scenarios import generate_scene
from control.guidance import fields


def one(job):
    n,seed=job
    tier=('low','medium','high')[seed%3]
    world=World(generate_scene(n,1,seed,split='dev',difficulty=tier))
    start=time.perf_counter()
    while not world.done:
        world.step(fields(world)['boids'])
    return dict(n_usv=n,seed=seed,tier=tier,reason=world.reason,time=world.time,
                deadline=world.target_specs[0]['deadline'],hold_resets=int(world.hold_resets[0]),
                safety_interventions=world.safety_filter.interventions,
                wall_seconds=time.perf_counter()-start)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--count',type=int,default=24)
    parser.add_argument('--seed-start',type=int,default=20_200_000)
    parser.add_argument('--workers',type=int,default=4)
    a=parser.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parents[1]
    files=['env/world.py','env/safety.py','env/scenarios.py','env/targets.py','control/guidance.py']
    meta=dict(created_at_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,
              source_sha256={p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in files},
              purpose='independent physics calibration, never formal evaluation',count_per_size=a.count)
    (a.out/'protocol.json').write_text(json.dumps(meta,indent=2))
    jobs=[(n,a.seed_start+i) for n in (3,4,5,6) for i in range(a.count)]
    rows=[]
    with (a.out/'episodes.jsonl').open('w') as log,concurrent.futures.ProcessPoolExecutor(a.workers) as pool:
        for row in pool.map(one,jobs):
            rows.append(row);log.write(json.dumps(row)+'\n');log.flush()
    summary=[]
    for n in (3,4,5,6):
        group=[r for r in rows if r['n_usv']==n];safe=[r for r in group if r['reason']=='safe_success']
        high=[r for r in group if r['tier']=='high']
        summary.append(dict(n_usv=n,count=len(group),safe_rate=len(safe)/len(group),
                            collision_rate=sum(r['reason'].endswith('collision') for r in group)/len(group),
                            high_safe_rate=sum(r['reason']=='safe_success' for r in high)/len(high),
                            successful_mean_time=float(np.mean([r['time'] for r in safe])) if safe else None))
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
