"""Isolated present-geometry role-refresh inference probe; no learner updates."""
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = Path('/root/autodl-tmp/usv_foundation_v12')
OUT = ROOT/'results/v12/dev/local_role_refresh_probe001'
MODEL = ROOT/'results/v12/main_training_attempt003/fusion_seed_41/averaged_checkpoints/average_000500000.pt'
ARMS = ('initial_local_roles', 'periodic_local_roles')
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
now = lambda: datetime.now(timezone.utc).isoformat()

def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')

def prepare():
    assert set(p.name for p in OUT.iterdir()) == {'harness.py'}
    cases=[]
    for group in ('3_1','4_1','5_1','6_1','6_3','9_4'):
        for i in range(6 if group.endswith('_1') else 4):
            relative=f'{group}/{i:03d}.json'
            path=ROOT/'data/benchmarks_v12/dev'/relative
            cases.append(dict(relative=relative,sha256=sha(path),group=group))
    files={str(p.relative_to(ROOT)):sha(p) for folder in ('env','control','scheduling','data')
           for p in sorted((ROOT/folder).glob('*.py'))}
    files['evaluate_foundation.py']=sha(ROOT/'evaluate_foundation.py')
    write(OUT/'protocol.json',dict(schema='usv-local-role-refresh-probe-v1',at_utc=now(),
        harness_sha256=sha(__file__),source_sha256=files,cases=cases,
        checkpoint=str(MODEL),checkpoint_sha256=sha(MODEL),
        motivating_audit_sha256=sha(ROOT/'results/v12/dev/reference_motion_audit001/summary.json'),
        arms=list(ARMS),controllers=['Boids','ARBoids'],multitarget_scheduler='Fixed3Parallel',
        episodes=128,optimizer_updates=0,
        candidate='Repeat the existing initial local angular-order rule at the configured1s period: closest current bearing to target front is role0, remaining roles follow clockwise order. No ETA, assignment-cost optimizer, target model, forecast or trajectory search.',
        unchanged=['source scene bytes','Fossen/thruster parameters','target motion','deadlines','hold/collision/safety logic','full trained Actor weights','all continuous control parameters'],
        interpretation='One frozen averaged Actor transferred to a local configuration-rule variant, plus a rule-only pair. Not a newly trained ARBoids model or evidence for a final performance band.',
        screen=dict(candidate_AR_single_safe_gain_min=2,candidate_AR_single_collision_increase_max=0,
            candidate_AR_multi_collision_increase_max=0,
            multi_improvement='at least1 additional safe mission OR at least2 additional confirmed targets',
            actual_role_changes_required=True,constraint_violations=0),
        automatic_adoption=False,formal_release_eligible=False,formal_evaluation=False,
        CPU_affinity=[197],quota_target=18,available_RAM_min_GiB=4,free_disk_min_GiB=2))
    print(json.dumps(dict(prepared=True,protocol_sha256=sha(OUT/'protocol.json'),World_steps=0)))

def verify():
    p=json.loads((OUT/'protocol.json').read_text())
    assert sha(__file__)==p['harness_sha256'] and sha(MODEL)==p['checkpoint_sha256']
    for name,value in p['source_sha256'].items(): assert sha(ROOT/name)==value,name
    for case in p['cases']: assert sha(ROOT/'data/benchmarks_v12/dev'/case['relative'])==case['sha256']
    return p

def usage():
    return int(dict(x.split() for x in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())['usage_usec'])/1.e6

def guard():
    while True:
        a,t=usage(),time.monotonic(); time.sleep(1)
        cores=(usage()-a)/(time.monotonic()-t)
        memory=int(Path('/sys/fs/cgroup/memory.max').read_text())-int(Path('/sys/fs/cgroup/memory.current').read_text())
        if memory<4*2**30 or shutil.disk_usage(OUT).free<2*2**30:
            raise RuntimeError('Diagnostic stopped for shared RAM/disk headroom')
        if cores+1<=18:return
        time.sleep(15)

def run_arm(arm):
    p=verify();os.sched_setaffinity(0,{197});os.nice(5)
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    sys.path.insert(0,str(ROOT))
    import numpy as np
    import control.controller as module
    events=[]
    original=module.FusionController
    if arm==ARMS[1]:
        class LocalRoleController(original):
            def action_details(self,world):
                if not self._frozen_configuration:
                    for j,ids in enumerate(world._crews):
                        if not len(ids) or world.confirmed[j] or j in self._frozen_targets:continue
                        old=world.coalition_configs[j]
                        if world.time+1.e-9<old.get('local_refreshed_at',-np.inf)+world.dt_config:continue
                        delta=world.state[ids,:2]-world.target_pos[j]
                        angle=np.arctan2(delta[:,1],delta[:,0]);heading=world.target_reference_heading(j)
                        wrap=lambda x:(x+np.pi)%(2*np.pi)-np.pi
                        order=np.argsort(np.mod(heading-angle,2*np.pi),kind='stable')
                        front=int(np.argmin(np.abs(wrap(angle-heading))))
                        order=np.roll(order,-int(np.flatnonzero(order==front)[0]))
                        proposed=np.empty(len(ids),dtype=int);proposed[order]=np.arange(len(ids))
                        previous=list(old['pi'])
                        if proposed.tolist()!=previous:
                            world.set_coalition_config(proposed,old.get('lambdas'),target_id=j)
                            events.append(dict(time=float(world.time),target_id=j,member_ids=ids.tolist(),
                                previous_pi=previous,pi=proposed.tolist(),reference_heading=float(heading),
                                before_mean_abs_phase=float(np.abs(wrap(heading-2*np.pi*np.asarray(previous)/len(ids)-angle)).mean()),
                                after_mean_abs_phase=float(np.abs(wrap(heading-2*np.pi*proposed/len(ids)-angle)).mean())))
                        world.coalition_configs[j]['local_refreshed_at']=float(world.time)
                return super().action_details(world)
        module.FusionController=LocalRoleController
    from evaluate_foundation import _worker_init,_run_episode
    _worker_init();records=[]
    directory=OUT/arm;directory.mkdir(exist_ok=False)
    for case in p['cases']:
        for method in p['controllers']:
            if len(records)%4==0:guard()
            scene=json.loads((ROOT/'data/benchmarks_v12/dev'/case['relative']).read_text())
            single=scene['n_targets']==1;events.clear();index=len(records)
            job=dict(out=str(directory),record_path=f'records/{index:03d}.json',
                fingerprint=sha(OUT/'protocol.json'),scene=scene,scene_sha256=case['sha256'],
                mode='single' if single else 'multi',method=method if single else 'Fixed3Parallel',
                group=case['group'],controller_baseline=method,controller_role=f'development_{arm}_probe',
                trained_seed=41,checkpoint=None if method=='Boids' else str(MODEL),
                checkpoint_sha256=None if method=='Boids' else p['checkpoint_sha256'],
                device='cpu',alns_iterations=16,efficacy_calibration=None)
            r=_run_episode(job)
            row={k:r[k] for k in ('reason','elapsed_s','confirmed_count','control_calls','physics_steps','constraint_violations')}
            row.update(arm=arm,controller=method,group=case['group'],scene=case['relative'],
                source_scene_sha256=case['sha256'],role_changes=len(events),
                record_path=str((directory/job['record_path']).relative_to(OUT)))
            write(directory/f'role_events/{index:03d}.json',events)
            records.append(row)
            with (directory/'episodes.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    verify();print(json.dumps(dict(arm=arm,episodes=len(records),finished=True)),flush=True)

def compare():
    p=verify();summaries={};all_rows=[]
    for arm in ARMS:
        rows=[json.loads(x) for x in (OUT/arm/'episodes.jsonl').read_text().splitlines()]
        assert len(rows)==64;all_rows.extend(rows)
    for method in p['controllers']:
        arms={}
        for arm in ARMS:
            selected=[r for r in all_rows if r['controller']==method and r['arm']==arm]
            arms[arm]={}
            for mode in ('single','multi'):
                rows=[r for r in selected if r['group'].endswith('_1')==(mode=='single')]
                arms[arm][mode]=dict(episodes=len(rows),terminal_counts=dict(Counter(r['reason'] for r in rows)),
                    safe=sum(r['reason']=='safe_success' for r in rows),
                    collisions=sum(r['reason'].endswith('collision') for r in rows),
                    confirmed_targets=sum(r['confirmed_count'] for r in rows),
                    constraint_violations=sum(r['constraint_violations'] for r in rows),
                    role_changes=sum(r['role_changes'] for r in rows))
        summaries[method]=arms
    a,b=(summaries['ARBoids'][arm] for arm in ARMS)
    passed=(b['single']['safe']>=a['single']['safe']+2 and
        b['single']['collisions']<=a['single']['collisions'] and b['multi']['collisions']<=a['multi']['collisions'] and
        (b['multi']['safe']>=a['multi']['safe']+1 or b['multi']['confirmed_targets']>=a['multi']['confirmed_targets']+2) and
        b['single']['role_changes']+b['multi']['role_changes']>0 and
        all(r['constraint_violations']==0 for r in all_rows))
    write(OUT/'summary.json',dict(at_utc=now(),protocol_sha256=sha(OUT/'protocol.json'),
        summaries=summaries,episodes=len(all_rows),diagnostic_screen_met=passed,
        World_steps=sum(r['control_calls'] for r in all_rows),physics_steps=sum(r['physics_steps'] for r in all_rows),
        optimizer_updates=0,formal_release_eligible=False,automatic_adoption=False,
        records_sha256={arm:sha(OUT/arm/'episodes.jsonl') for arm in ARMS}))
    print(json.dumps(dict(summary_sha256=sha(OUT/'summary.json'),summaries=summaries,diagnostic_screen_met=passed)))

def run():
    verify();guard()
    write(OUT/'launch_receipt.json',dict(at_utc=now(),pid=os.getpid(),pgid=os.getpgrp(),
        protocol_sha256=sha(OUT/'protocol.json'),CPU_affinity=[197]))
    for arm in ARMS:subprocess.run([sys.executable,__file__,'run_arm','--arm',arm],check=True)
    compare()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','run','run_arm','compare'])
    parser.add_argument('--arm',choices=ARMS);args=parser.parse_args()
    if args.command=='run_arm':run_arm(args.arm)
    else:globals()[args.command]()
