"""Predeclared same-state configuration data, including external active coalitions.

This produces development/training futures, not a success-probability dataset.
Unavailable landmarks and errors remain in an immutable attempt ledger. Every
candidate plan is fixed before evaluating that state's first future.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
import math
import multiprocessing as mp
from pathlib import Path
from data.records import atomic_json,file_sha256
from env.scenarios import generate_scene
from .evidence import new_run,resume_run,source_receipt
from .protocol import adapt_scene


def _worker(job):
    import torch
    from control.controller import FusionController
    from env.world import World
    from scheduling.base import ScheduleDecision
    from scheduling.execution import ensure_fleet_execution_controller
    from .configurations import collect_group,candidate_grid,ranking_metrics,verify_group
    torch.set_num_threads(1)
    if source_receipt()['source_sha256']!=job['source_sha256']:
        raise ValueError('Source changed after the experiment was declared')
    if file_sha256(job['checkpoint'])!=job['checkpoint_sha256']:
        raise ValueError('Checkpoint changed after declaration')
    directory=Path(job['out'])
    if directory.exists() and job.get('resume') and (directory/'unavailable.json').is_file():
        prior=json.loads((directory/'unavailable.json').read_text())
        if prior.get('job_identity') != job['job_identity']:
            raise ValueError('Unavailable attempt does not match the original sampling plan')
        return {k:v for k,v in prior.items() if k!='snapshot'}
    world=World(job['scene'])
    m=job['m']
    if job['external']:
        world.apply_decision(ScheduleDecision(new_coalitions=[{'target_id':0,'members':list(range(m))},
          {'target_id':1,'members':list(range(m,m+3))}]))
    if job.get('profile') is not None:
        from .controllers import ProfiledFusionController
        controller=ProfiledFusionController(job['checkpoint'],baseline='ARBoids')
    else:
        controller=FusionController(job['checkpoint'],baseline='ARBoids')
    controller=ensure_fleet_execution_controller(controller)
    while not world.done:
        reached=(world.hold[0]/world.T_hold>=job.get('hold_fraction',0.)
                 if job.get('hold_fraction',0.)>0 else world.time>=job['warmup']-1e-10)
        if reached or world.time>=job['landmark_cap']-1e-10:
            break
        world.step(controller.act(world),max_dt=job['landmark_cap']-world.time)
    if world.done or world.confirmed[0]:
        from data.records import encode_snapshot
        path=Path(job['out']);path.mkdir(parents=True,exist_ok=False)
        record={'id':job['id'],'available':False,'terminal_time':float(world.time),
                'reason':world.reason,'physics_steps':world.physics_steps,'requested_time':job['warmup'],
                'job_identity':job['job_identity']}
        atomic_json(path/'unavailable.json',{**record,'snapshot':encode_snapshot(world.save_state())})
        return record
    candidates=candidate_grid(world,seed=job['candidate_seed'],random_lambdas=job['random_lambdas'])
    result=collect_group(world,controller,candidates,job['out'],horizon=job['horizon'],purpose=job['purpose'],resume=job.get('resume',False))
    if not result['complete']:
        return {'id':job['id'],'available':True,'complete':False,'result':result}
    rows=verify_group(job['out'])
    # ETA is a transparent non-learned comparator, not a fitted cost estimate.
    metrics=ranking_metrics(rows,[r['geometric_eta_sum'] for r in rows])
    metrics.pop('rmse')  # ETA seconds and J are not the same prediction units.
    metrics['score_semantics']='geometric ETA ordering, not a calibrated J estimate'
    return {'id':job['id'],'available':True,'complete':True,'result':result,
            'geometric_ranking':metrics,'group_key':rows[0]['group_key']}


def run(output,checkpoint,*,states=12,horizon=5.,workers=4,split='dev',seed_start=None,random_lambdas=4,profile='task-guidance-v3',resume=False):
    output=Path(output);checkpoint=Path(checkpoint).resolve()
    if not checkpoint.is_file():raise FileNotFoundError(checkpoint)
    if states<1 or not 1<=workers<=8 or split not in ('train','dev'):
        raise ValueError('Positive state count, workers 1..8, train/dev only')
    if not math.isfinite(horizon) or horizon <= 0 or random_lambdas < 0:
        raise ValueError('Positive finite horizon and nonnegative random candidate count required')
    from .profiles import PROFILES
    if profile not in PROFILES:
        raise ValueError('Research collection requires an explicit verified execution profile')
    # Reject initialization, wrong-policy and incompatible-source checkpoints
    # before declaring hundreds of jobs or creating partial experiment folders.
    from .controllers import ProfiledFusionController
    policy = ProfiledFusionController(checkpoint, baseline='ARBoids')
    if policy.expected_profile != profile:
        raise ValueError('Collection profile differs from the trained feedback policy')
    del policy
    if seed_start is None:
        seed_start = 28151000 if split == 'train' else 29151000
    purpose='training' if split=='train' else 'development'
    jobs=[]
    for index in range(states):
        m=3+index%4;block=index//4;external=bool((block+block//8)%2)
        landmark=block%8
        warmup=(0.,6.,12.,24.,36.,48.,0.,0.)[landmark]
        hold_fraction=(.25 if landmark==6 else .6 if landmark==7 else 0.)
        cap=(60. if landmark==6 else 72. if landmark==7 else warmup)
        seed=seed_start+index
        source=generate_scene(m+3 if external else m,2 if external else 1,seed,split=split,
                              difficulty=('low','medium','high')[index%3])
        # Generated offline source family, explicitly not the frozen benchmark.
        deadline=240. if external else source['config']['horizon']
        scene=adapt_scene(source,batch_deadline_s=deadline,purpose=purpose)
        if profile is not None:
            from .profiles import apply_profile
            scene=apply_profile(scene,profile)
        jobs.append({'id':index,'m':m,'external':external,'scene':scene,
            'warmup':warmup,'hold_fraction':hold_fraction,'landmark_cap':cap,'candidate_seed':seed+137,
            'random_lambdas':random_lambdas,'horizon':horizon,'purpose':purpose,'profile':profile,
            'checkpoint':str(checkpoint),'checkpoint_sha256':file_sha256(checkpoint),
            'out':str(output.resolve()/f'state-{index:05d}')})
    definition={'experiment':'same-state-thesis-configurations-v2',
        'source_population':'generated train/dev physical scenes; not frozen evaluation',
        'protocol':'balanced size blocks; 0/6/12/24/36/48-second or 25/60-percent hold landmarks; hold caps 60/72 seconds; all attempts retained',
        'formal_evaluation':False,'states':states,'jobs':jobs,'workers':workers,'control_profile':profile,
        'failure_handling':'unavailable stays unavailable; no rewind, replenishment or outcome filtering',
        'candidate_rule':'all six permutations for m=3; geometry top6 plus 4 random for m>3; five uniform lambda and declared random vectors'}
    manifest=(resume_run(output,definition,resource_keys=('workers',)) if resume else new_run(output,definition))
    from data.records import canonical_json
    import hashlib
    for job in jobs:
        job['job_identity']=hashlib.sha256(canonical_json(job)).hexdigest()
        job['source_sha256']=manifest['source_sha256']
        job['resume']=resume
    results=[];errors=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
        pending={pool.submit(_worker,j):j['id'] for j in jobs}
        for future in as_completed(pending):
            try:
                item=future.result();results.append(item)
                print(json.dumps({'state':item['id'],'available':item['available'],'complete':item.get('complete')}),flush=True)
            except Exception as exc:
                errors.append({'id':pending[future],'type':type(exc).__name__,'message':str(exc)})
    result={'schema':'thesis-config-collection-v1','declared_attempts':len(jobs),
        'attempts_accounted':len(results)+len(errors),'execution_errors':errors,
        'unavailable_states':sum(not r['available'] for r in results),
        'labeled_states':sum(r.get('complete',False) for r in results),
        'labels':sum(r.get('result',{}).get('completed',0) for r in results),
        'complete':not errors and len(results)==len(jobs) and all(r.get('complete',True) for r in results),
        'source_sha256':manifest['source_sha256'],'states':sorted(results,key=lambda r:r['id']),
        'dataset_status':'versioned task-control configuration data; held-out formal evaluation not executed'}
    atomic_json(output/'collection.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--states',type=int,default=12);parser.add_argument('--horizon',type=float,default=5.)
    parser.add_argument('--workers',type=int,default=4);parser.add_argument('--split',choices=['train','dev'],default='dev')
    parser.add_argument('--seed-start',type=int,help='Defaults to the reserved train/dev source range for --split');parser.add_argument('--random-lambdas',type=int,default=4)
    parser.add_argument('--resume',action='store_true',help='Continue the identical declared experiment; never replace failed physical outcomes')
    parser.add_argument('--profile',choices=['legacy-guidance-v1','task-guidance-v2','task-guidance-v3'],default='task-guidance-v3')
    args=parser.parse_args();result=run(args.out,args.checkpoint,states=args.states,horizon=args.horizon,
        workers=args.workers,split=args.split,seed_start=args.seed_start,random_lambdas=args.random_lambdas,profile=args.profile,resume=args.resume)
    print(json.dumps({k:v for k,v in result.items() if k!='states'}))
    if not result['complete']:raise SystemExit(1)

if __name__=='__main__':main()
