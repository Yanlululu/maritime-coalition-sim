"""Small disjoint development experiment; results never substitute benchmarks."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def episode(spec):
    os.environ['OMP_NUM_THREADS'] = '1'
    import numpy as np
    import torch
    torch.set_num_threads(1)
    from env import World
    from env.scenarios import generate_scene
    from control.controller import FusionController
    from scheduling import NearestDistance, GenericALNS, run_mission
    n, m, seed, config, checkpoint, baseline, scheduler_name = spec
    world = World(generate_scene(n, m, seed, 'validation'), config=config)
    controller = FusionController(checkpoint, baseline=baseline)
    start = time.perf_counter()
    trace = []
    inference = []
    def record():
        if not trace or world.time - trace[-1]['time'] >= 1. - 1.e-8 or world.done:
            trace.append(dict(time=world.time, state=world.state.tolist(), targets=world.target_pos.tolist(),
                              hold=world.hold.tolist(), gaps=world.gaps.tolist(), counts=world.valid_counts.tolist(),
                              assignments=world.assignments.tolist()))
    if m == 1:
        events = []
        while not world.done:
            tick = time.perf_counter()
            action = controller.act(world)
            inference.append(time.perf_counter() - tick)
            world.step(action)
            record()
    else:
        result = run_mission(world, controller, GenericALNS(seed=seed) if scheduler_name == 'GenericALNS' else NearestDistance(),
                             step_callback=lambda *args: record())
        events = result.events
    return dict(n_usv=n, n_targets=m, seed=seed, baseline=baseline, scheduler=scheduler_name,
                reason=world.reason, time=world.time, confirmed=world.confirmed.tolist(),
                min_separation=world.minimum_separation, physics_steps=world.physics_steps,
                safety_interventions=world.safety_filter.interventions, control_steps=world.control_steps,
                elapsed=time.perf_counter()-start, inference_ms=float(np.mean(inference)*1000) if inference else None,
                config=config, trace=trace, events=events)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--single-count',type=int,default=6)
    p.add_argument('--multi-count',type=int,default=3)
    p.add_argument('--checkpoint')
    p.add_argument('--baseline',default='Boids')
    p.add_argument('--config',default='{}')
    p.add_argument('--scheduler',default='NearestDistance')
    p.add_argument('--seed-offset',type=int,default=0)
    a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    tasks=[]
    for n in (3,4,5,6):
        tasks += [(n,1,330000+n*100+i+a.seed_offset,json.loads(a.config),a.checkpoint,a.baseline,a.scheduler) for i in range(a.single_count)]
    for n,m in ((6,3),(9,4)):
        tasks += [(n,m,440000+n*100+i+a.seed_offset,json.loads(a.config),a.checkpoint,a.baseline,a.scheduler) for i in range(a.multi_count)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool, (out/'episodes.jsonl').open('a',encoding='utf8') as log:
        for future in as_completed([pool.submit(episode,t) for t in tasks]):
            result=future.result()
            identity=f"{result['n_usv']}_{result['n_targets']}_{result['seed']}"
            (out/(identity+'.json')).write_text(json.dumps(result,allow_nan=False),encoding='utf8')
            brief={k:v for k,v in result.items() if k not in ('trace','events')}
            log.write(json.dumps(brief,allow_nan=False)+'\n');log.flush()
            print(json.dumps(brief,allow_nan=False),flush=True)


if __name__=='__main__':
    main()
