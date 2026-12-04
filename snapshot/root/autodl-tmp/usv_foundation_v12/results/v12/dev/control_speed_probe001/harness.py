"""Bounded controller-only transfer probe; reuse an explicit completed control."""
from pathlib import Path
from datetime import datetime,timezone
from collections import Counter
import argparse,hashlib,json,os,shutil,sys,time
ROOT=Path('/root/autodl-tmp/usv_foundation_v12')
OUT=ROOT/'results/v12/dev/control_speed_probe001'
PRIOR=ROOT/'results/v12/dev/local_role_refresh_probe001'
MODEL=ROOT/'results/v12/main_training_attempt003/fusion_seed_41/averaged_checkpoints/average_000500000.pt'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
now=lambda:datetime.now(timezone.utc).isoformat()
def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')
def prepare():
    assert {p.name for p in OUT.iterdir()}=={'harness.py'}
    prior=json.loads((PRIOR/'protocol.json').read_text())
    assert sha(PRIOR/'summary.json')=='698075396c49269ceec4b8f9665ee57f65d16b62fdad39ce153434818f67246b'
    assert all(sha(ROOT/k)==v for k,v in prior['source_sha256'].items())
    write(OUT/'protocol.json',dict(schema='usv-controller-speed-transfer-probe-v1',at_utc=now(),
        harness_sha256=sha(__file__),source_sha256=prior['source_sha256'],cases=prior['cases'],
        checkpoint=str(MODEL),checkpoint_sha256=sha(MODEL),controllers=['Boids','ARBoids'],
        control_records=str(PRIOR/'initial_local_roles/episodes.jsonl'),control_records_sha256=sha(PRIOR/'initial_local_roles/episodes.jsonl'),
        control_protocol_sha256=sha(PRIOR/'protocol.json'),
        intervention='Change only Boids desired-ground-speed clipping from2.2 to3.0m/s, below the unchanged3.333m/s straight-hull equilibrium. Apply only during rule-field calculation and restore the configuration immediately. Existing initial local roles remain fixed.',
        rationale='High-tier observed target cruise speed can exceed the2.2m/s rule-command cap. Test whether this controller setting contributes to poor real closure; not a proof of feasibility or an environment change.',
        unchanged=['source scene bytes and target parameters','natural deadlines','Fossen mass/drag/thrust saturation','0.5s observed-CV safety','hold and collision criteria','Actor weights','role matching','scheduler'],
        control_reuse='Completed control uses the exact same source/Actor/cases. This is a later development comparison against a known control, not a simultaneous prospective rerun. A transferred Actor can be sensitive to changed Boids feature distribution.',
        candidate_episodes=64,optimizer_updates=0,scheduler='Fixed3Parallel',
        screen=dict(AR_single_safe_not_lower=True,AR_single_collisions_not_higher=True,AR_multi_collisions_not_higher=True,
            AR_multi_benefit='at least1 additional safely completed mission OR at least2 additional confirmed targets',constraint_violations=0),
        automatic_adoption=False,formal_evaluation=False,formal_release_eligible=False,CPU_affinity=[197],total_quota_target=18))
    print(json.dumps(dict(protocol_sha256=sha(OUT/'protocol.json'),prepared=True)))
def verify():
    p=json.loads((OUT/'protocol.json').read_text())
    assert sha(__file__)==p['harness_sha256'] and sha(MODEL)==p['checkpoint_sha256']
    assert sha(p['control_records'])==p['control_records_sha256']
    for name,digest in p['source_sha256'].items():assert sha(ROOT/name)==digest,name
    for c in p['cases']:assert sha(ROOT/'data/benchmarks_v12/dev'/c['relative'])==c['sha256']
    return p
def usage():return int(dict(s.split() for s in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())['usage_usec'])/1e6
def guard():
    while True:
        a,t=usage(),time.monotonic();time.sleep(1);cores=(usage()-a)/(time.monotonic()-t)
        available=int(Path('/sys/fs/cgroup/memory.max').read_text())-int(Path('/sys/fs/cgroup/memory.current').read_text())
        if available<4*2**30 or shutil.disk_usage(OUT).free<2*2**30:raise RuntimeError('Shared memory/disk headroom exhausted')
        if cores+1<=18:return dict(total_cores=cores,available_RAM_GiB=available/2**30)
        time.sleep(15)
def run():
    p=verify();os.sched_setaffinity(0,{197});os.nice(5)
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    admission=guard();sys.path.insert(0,str(ROOT))
    import numpy as np
    import control.guidance as guidance
    original=guidance.fields;calls=0;above_old=0
    def fields(world):
        nonlocal calls,above_old
        present='boids_max_speed' in world.config;old=world.config.get('boids_max_speed')
        try:
            world.config['boids_max_speed']=3.0
            result=original(world)
        finally:
            if present:world.config['boids_max_speed']=old
            else:world.config.pop('boids_max_speed')
        calls+=1;above_old+=int(np.any(np.linalg.norm(result['desired_velocity'],axis=1)>2.2+1e-9))
        return result
    guidance.fields=fields
    from env.world import World
    from data.records import snapshot_hash
    # Controller evaluation may produce different actions, but must not mutate
    # scene parameters, state, clocks, hold, targets or safety configuration.
    check_scene=json.loads((ROOT/'data/benchmarks_v12/dev'/p['cases'][0]['relative']).read_text())
    world=World(check_scene);before=snapshot_hash(world.save_state());fields(world)
    assert snapshot_hash(world.save_state())==before
    write(OUT/'preflight.json',dict(controller_observation_preserves_full_snapshot=True,World_steps=0,optimizer_updates=0))
    from evaluate_foundation import _worker_init,_run_episode
    _worker_init();records=[];directory=OUT/'candidate';directory.mkdir(exist_ok=False)
    write(OUT/'launch_receipt.json',dict(at_utc=now(),pid=os.getpid(),pgid=os.getpgrp(),admission=admission,protocol_sha256=sha(OUT/'protocol.json')))
    for case in p['cases']:
        for method in p['controllers']:
            if len(records)%4==0:guard()
            scene=json.loads((ROOT/'data/benchmarks_v12/dev'/case['relative']).read_text())
            single=scene['n_targets']==1;calls=above_old=0
            job=dict(out=str(directory),record_path=f'records/{len(records):03d}.json',fingerprint=sha(OUT/'protocol.json'),
                scene=scene,scene_sha256=case['sha256'],mode='single' if single else 'multi',
                method=method if single else 'Fixed3Parallel',group=case['group'],controller_baseline=method,
                controller_role='development_controller_speed_probe',trained_seed=41,checkpoint=None if method=='Boids' else str(MODEL),
                checkpoint_sha256=None if method=='Boids' else p['checkpoint_sha256'],device='cpu',alns_iterations=16,efficacy_calibration=None)
            r=_run_episode(job)
            row={k:r[k] for k in ('reason','elapsed_s','confirmed_count','control_calls','physics_steps','constraint_violations')}
            row.update(controller=method,group=case['group'],scene=case['relative'],source_scene_sha256=case['sha256'],
                command_calls=calls,calls_above_old_speed_cap=above_old,record_path=job['record_path'])
            records.append(row)
            with (directory/'episodes.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    verify();assert len(records)==64
    reference=[json.loads(s) for s in Path(p['control_records']).read_text().splitlines()]
    summaries={}
    for method in p['controllers']:
        summaries[method]={}
        for label,source in (('control',reference),('candidate',records)):
            summaries[method][label]={}
            for mode in ('single','multi'):
                selected=[r for r in source if r['controller']==method and r['group'].endswith('_1')==(mode=='single')]
                summaries[method][label][mode]=dict(episodes=len(selected),safe=sum(r['reason']=='safe_success' for r in selected),
                    collisions=sum(r['reason'].endswith('collision') for r in selected),confirmed=sum(r['confirmed_count'] for r in selected),
                    terminal_counts=dict(Counter(r['reason'] for r in selected)),constraint_violations=sum(r['constraint_violations'] for r in selected))
    a,b=[summaries['ARBoids'][x] for x in ('control','candidate')]
    passed=(b['single']['safe']>=a['single']['safe'] and b['single']['collisions']<=a['single']['collisions'] and
        b['multi']['collisions']<=a['multi']['collisions'] and
        (b['multi']['safe']>=a['multi']['safe']+1 or b['multi']['confirmed']>=a['multi']['confirmed']+2) and
        all(r['constraint_violations']==0 for r in records))
    write(OUT/'summary.json',dict(at_utc=now(),summaries=summaries,diagnostic_screen_met=passed,candidate_episodes=len(records),
        World_steps=sum(r['control_calls'] for r in records),physics_steps=sum(r['physics_steps'] for r in records),
        optimizer_updates=0,protocol_sha256=sha(OUT/'protocol.json'),candidate_records_sha256=sha(directory/'episodes.jsonl'),
        formal_release_eligible=False,automatic_adoption=False))
    print(json.dumps(dict(summary_sha256=sha(OUT/'summary.json'),summaries=summaries,diagnostic_screen_met=passed)))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','run'));args=parser.parse_args()
    try:globals()[args.action]()
    except BaseException as e:
        if (OUT/'protocol.json').exists() and not (OUT/'interrupted.json').exists():write(OUT/'interrupted.json',dict(at_utc=now(),error=type(e).__name__,message=str(e)))
        raise
