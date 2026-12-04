"""Paired physical diagnostic of a pure-SAC initial action prior, no learning."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, copy, hashlib, json, math, os, shutil, sys, time

ROOT = Path('/root/autodl-tmp/usv_foundation_v12')
OUT = ROOT/'results/v12/dev/initial_thrust_exposure001'
ARMS = {'zero_N': -1/3, 'positive_250N': 0., 'positive_400N': .2}

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')
def now(): return datetime.now(timezone.utc).isoformat()
def guard():
    used=lambda:int(dict(line.split() for line in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())['usage_usec'])/1e6
    while True:
        a,t=used(),time.monotonic(); time.sleep(1)
        row={'at_utc':now(), 'other_idle_stage_cores':(used()-a)/(time.monotonic()-t),
             'RAM_available_bytes':int(Path('/sys/fs/cgroup/memory.max').read_text())-int(Path('/sys/fs/cgroup/memory.current').read_text()),
             'disk_available_bytes':shutil.disk_usage(OUT).free}
        if row['RAM_available_bytes']<4*2**30 or row['disk_available_bytes']<2**30:
            raise RuntimeError('Own diagnostic stopped for resource pressure')
        with (OUT/'resources.jsonl').open('a') as stream: stream.write(json.dumps(row)+'\n')
        if row['other_idle_stage_cores']+1<=18: return
        time.sleep(15)

def prepare():
    assert {p.name for p in OUT.iterdir()}=={'harness.py'}, 'Fresh evidence directory required'
    code=OUT/'code'; code.mkdir(); sources={}
    for folder in ('env','control','scheduling'):
        (code/folder).mkdir()
        for p in sorted((ROOT/folder).glob('*.py')):
            rel=p.relative_to(ROOT); shutil.copyfile(p,code/rel); sources[rel.as_posix()]=sha(p)
    cases=[]
    for m in (3,4,5,6):
        choices={d:[] for d in ('low','medium','high')}
        for path in sorted((ROOT/f'data/benchmarks_v12/train/{m}_1').glob('*.json')):
            scene=json.loads(path.read_text()); difficulty=scene['targets'][0]['difficulty']
            if len(choices[difficulty])<2:
                choices[difficulty].append({'relative':path.relative_to(ROOT).as_posix(), 'sha256':sha(path),
                                           'difficulty':difficulty,'n_usv':m,'geometry':scene['design']['geometry']})
        assert all(len(c)==2 for c in choices.values())
        cases.extend(x for d in choices.values() for x in d)
    protocol={'schema':'usv-pure-initial-action-exposure-v1','at_utc':now(), 'cases':cases,
        'source_sha256':sources,'harness_sha256':sha(__file__), 'policy_seed':41,'noise_seed_base':197000,
        'arms':ARMS,'L_agi_values':[.4,1.], 'episodes':144, 'RL_updates':0, 'BC_updates':0,
        'changed_variable':'Only initial two Decision-mean biases, atan h of the declared normalized thrust',
        'common_random_numbers':'Same initialized network except mean bias; identical per-case Torch seed in each arm',
        'frozen_physics':'Original train JSON, natural deadline, safety and reward; .4 is original early training curriculum, 1 is full difficulty',
        'hypothesis':'A zero-force initial mean may reduce annular visitation after the uniformly random warmup ends',
        'screen':'An alternative must raise pooled member-in-annulus time by at least25percent and improve at least3of4 fleet sizes, while adding at most2 collision episodes against zero_N at each L_agi; exposure screen only, no convergence claim',
        'selection':'Any passing alternative supports a separately registered RL experiment only; no main-policy adoption',
        'formal_evaluation':False, 'no_test_scene_reads':True, 'no_teacher_or_rule_features':True}
    write(OUT/'protocol.json',protocol)
    print(json.dumps({'prepared':True,'protocol_sha256':sha(OUT/'protocol.json'),'episodes':144}))

def run(cpu):
    assert cpu in os.sched_getaffinity(0)
    os.sched_setaffinity(0,{cpu})
    os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    protocol=json.loads((OUT/'protocol.json').read_text()); assert sha(__file__)==protocol['harness_sha256']
    for rel,digest in protocol['source_sha256'].items(): assert sha(OUT/'code'/rel)==digest
    sys.path.insert(0,str(OUT/'code'))
    import numpy as np
    import torch
    from control.sac import LowerPolicy,pack_observation
    from control.features import observe
    from env.world import World
    torch.set_num_threads(1); torch.manual_seed(protocol['policy_seed'])
    actor=LowerPolicy(policy_mode='sac',trim_action=-1/3,initial_log_std=-.5,theta_noise='gaussian')
    initial={k:v.detach().clone() for k,v in actor.state_dict().items()}
    write(OUT/'receipt.json',{'pid':os.getpid(),'pgid':os.getpgrp(),'cpu':cpu,'at_utc':now(),'protocol_sha256':sha(OUT/'protocol.json')})
    (OUT/'trajectories').mkdir(); records=[]; started=time.monotonic()
    for agility in protocol['L_agi_values']:
        for ci,case in enumerate(protocol['cases']):
            path=ROOT/case['relative']; assert sha(path)==case['sha256']; scene=json.loads(path.read_text())
            for arm,trim in ARMS.items():
                guard(); actor.load_state_dict(initial)
                with torch.no_grad(): actor.mean.bias.fill_(math.atanh(trim))
                torch.manual_seed(protocol['noise_seed_base']+ci+1000*int(agility==1.))
                world=World(scene,{'L_agi':agility}); returns=0.; exposure=0.; progress=0.; steps=0; max_hold=0.
                times=[world.time]; states=[world.state.copy()]; targets=[world.target_pos.copy()]; actions=[]; valid=[]
                while not world.done:
                    packed=pack_observation(observe(world,mode='sac'))
                    action=actor.behavior(packed,explore=True)[:,:2]
                    before=world.time; reward=world.step(action); elapsed=world.time-before
                    distance=np.linalg.norm(world.state[:,:2]-world.target_pos[0],axis=1)
                    count=int(np.sum((distance>=world.r_min)&(distance<=world.r_max)))
                    exposure+=elapsed*count/world.n_usv; progress+=elapsed*int(count>=3); returns+=float(np.mean(reward))
                    max_hold=max(max_hold,float(world.hold[0])); steps+=1
                    times.append(world.time); states.append(world.state.copy()); targets.append(world.target_pos.copy()); actions.append(action); valid.append(count)
                relative=f'trajectories/{int(agility*10):02d}_{ci:02d}_{arm}.npz'
                np.savez_compressed(OUT/relative,time=times,state=states,target=targets,raw_action=actions,valid_count=valid)
                row={'arm':arm,'L_agi':agility,'case_index':ci,'scene':case,'reason':world.reason,'physical_seconds':world.time,
                    'World_steps':steps,'return':returns,'member_annulus_seconds':exposure,'valid_at_least3_seconds':progress,
                    'maximum_actual_hold_seconds':max_hold,'trajectory':relative,'trajectory_sha256':sha(OUT/relative)}
                records.append(row)
                with (OUT/'records.jsonl').open('a') as stream:stream.write(json.dumps(row,allow_nan=False)+'\n')
    summary=[];screens={}
    for agility in protocol['L_agi_values']:
        for arm in ARMS:
            rows=[r for r in records if r['L_agi']==agility and r['arm']==arm]
            summary.append({'arm':arm,'L_agi':agility,'episodes':len(rows),'successes':sum(r['reason']=='safe_success' for r in rows),
                'collisions':sum(r['reason'].endswith('collision') for r in rows),
                'member_annulus_seconds':sum(r['member_annulus_seconds'] for r in rows),
                'valid_at_least3_seconds':sum(r['valid_at_least3_seconds'] for r in rows),
                'maximum_actual_hold_seconds':max(r['maximum_actual_hold_seconds'] for r in rows)})
    for arm in list(ARMS)[1:]:
        points=[]
        for agility in protocol['L_agi_values']:
            a=next(r for r in summary if r['arm']=='zero_N' and r['L_agi']==agility)
            b=next(r for r in summary if r['arm']==arm and r['L_agi']==agility)
            better_sizes=sum(sum(r['member_annulus_seconds'] for r in records if r['arm']==arm and r['L_agi']==agility and r['scene']['n_usv']==m)>
                sum(r['member_annulus_seconds'] for r in records if r['arm']=='zero_N' and r['L_agi']==agility and r['scene']['n_usv']==m) for m in (3,4,5,6))
            points.append(b['member_annulus_seconds']>=1.25*a['member_annulus_seconds'] and better_sizes>=3 and b['collisions']<=a['collisions']+2)
        screens[arm]=all(points)
    write(OUT/'summary.json',{'at_utc':now(),'protocol_sha256':sha(OUT/'protocol.json'),'episodes':len(records),
        'World_steps':sum(r['World_steps'] for r in records),'RL_updates':0,'BC_updates':0,'wall_seconds':time.monotonic()-started,
        'by_arm_and_agility':summary,'exposure_screen_met':screens,'formal_evaluation':False,'main_change_adopted':False,
        'records_sha256':sha(OUT/'records.jsonl')})
    print((OUT/'summary.json').read_text())

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('command',choices=['prepare','run']); parser.add_argument('--cpu',type=int)
    args=parser.parse_args(); prepare() if args.command=='prepare' else run(args.cpu)
