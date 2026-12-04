"""Three-policy development replication of a controller-only speed setting."""
from pathlib import Path
from datetime import datetime,timezone
from collections import Counter
import argparse,copy,hashlib,json,os,shutil,subprocess,sys,time
ROOT=Path('/root/autodl-tmp/usv_foundation_v12')
OUT=ROOT/'results/v12/dev/control_speed_replication001'
PILOT=ROOT/'results/v12/dev/control_speed_probe001'
MAIN=ROOT/'results/v12/main_training_attempt003'
CPUS=(196,197,199,203)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
digest=lambda x:hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
now=lambda:datetime.now(timezone.utc).isoformat()
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def prepare():
    assert {p.name for p in OUT.iterdir()}=={'harness.py'}
    assert sha(PILOT/'summary.json')=='2c580f844902b698dfb0c030e51022cfe8537a04c15a08410516f1a5f2373998'
    assert json.loads((PILOT/'summary.json').read_text())['diagnostic_screen_met']
    source=json.loads((PILOT/'protocol.json').read_text())['source_sha256']
    assert all(sha(ROOT/k)==v for k,v in source.items())
    cases={}
    for m in (3,4,5,6):
        for p in sorted((ROOT/f'data/benchmarks_v12/dev/{m}_1').glob('*.json')):
            cases[sha(p)]=(p,json.loads(p.read_text()))
    assert len(cases)==400
    jobs=[];references=[];models={}
    def add(scene,hashed,method,seed,cap,model=None,source_job=None):
        k=len(jobs);job=dict(out=str(OUT/f'worker_{k%4}'),record_path=f'records/{k:04d}.json',scene=scene,scene_sha256=hashed,
            mode='single' if scene['n_targets']==1 else 'multi',method=method,group=f"{scene['n_usv']}_{scene['n_targets']}",
            controller_baseline='Boids' if method=='Boids' else 'ARBoids',controller_role='development_controller_speed_replication',
            trained_seed=seed,checkpoint=model,checkpoint_sha256=sha(model) if model else None,
            device='cpu',alns_iterations=16,efficacy_calibration=None,cap=cap,index=k)
        if source_job:
            for field in ('alns_iterations','efficacy_calibration'):job[field]=source_job.get(field,job[field])
        jobs.append(job)
    for hashed,(path,scene) in cases.items():
        for cap in (2.2,3.0):add(scene,hashed,'Boids',0,cap)
    for seed in (41,73,109):
        directory=MAIN/f'fusion_seed_{seed}';model=str(directory/'averaged_checkpoints/average_000500000.pt');models[seed]=dict(path=model,sha256=sha(model))
        row=next(r for r in map(json.loads,(directory/'averaged_validation.jsonl').read_text().splitlines()) if r['step']==500000)
        assert len(row['records'])==100
        for r in row['records']:
            path,scene=cases[r['scenario_sha256']];add(scene,r['scenario_sha256'],'ARBoids',seed,3.0,model)
            references.append(dict(seed=seed,group=f"{r['n_usv']}_1",method='ARBoids',scene_sha256=r['scenario_sha256'],
                reason=r['reason'],elapsed_s=r['elapsed_s'],confirmed_count=r['confirmed'],constraint_violations=0,
                source=str(directory/'averaged_validation.jsonl'),source_row_sha256=digest(row)))
        manifest=directory/'multi_dev_000500000/evaluation_manifest.json'
        multijobs=json.loads(manifest.read_text())['jobs'];assert len(multijobs)==32
        for j in multijobs:
            record=Path(j['out'])/j['record_path'];r=json.loads(record.read_text())
            assert r['constraint_violations']==0
            add(j['scene'],j['scene_sha256'],j['method'],seed,3.0,model,j)
            references.append(dict(seed=seed,group=j['group'],method=j['method'],scene_sha256=j['scene_sha256'],
                reason=r['reason'],elapsed_s=r['elapsed_s'],confirmed_count=r['confirmed_count'],constraint_violations=r['constraint_violations'],
                source=str(record),source_sha256=sha(record)))
    assert len(jobs)==1196 and len(references)==396
    write(OUT/'jobs.json',jobs);write(OUT/'references.json',references)
    write(OUT/'protocol.json',dict(schema='usv-controller-speed-development-replication-v1',at_utc=now(),harness_sha256=sha(__file__),
        source_sha256=source,models=models,jobs_sha256=sha(OUT/'jobs.json'),references_sha256=sha(OUT/'references.json'),
        dev_manifest_sha256=sha(ROOT/'data/benchmarks_v12/dev/manifest.json'),pilot_summary_sha256=sha(PILOT/'summary.json'),
        hypothesis='Replicate the observed speed-cap transfer gain before changing any production controller or training recipe.',
        intervention='Boids desired-ground-speed clipping2.2 versus3.0m/s only. Temporary control-field setting restored immediately. Physical parameters, target models, deadlines, safety, roles, rewards and Actor weights unchanged.',
        populations='Boids: all400 frozen single dev scenes, both caps rerun. Fusion: same100 single+32 multi dev jobs per each of3 fixed500k averaged Actors; previous exact same-source2.2 records are explicitly reused.',
        disclosure='Development reuse and earlier pilot overlap are explicit, not held-out replication. This is controller transfer, not retraining or convergence evidence. No formal eval/holdout outcomes read.',
        candidate_World_episodes=1196,optimizer_updates=0,CPUs=list(CPUS),total_CPU_limit=18,minimum_RAM_GiB=4,minimum_disk_GiB=2,
        screen=dict(single_per_seed_safe_loss_max=3,single_per_seed_extra_collisions_max=1,
            multi_improved_seed_min=2,multi_confirmed_gain_per_improved_seed_min=4,multi_collision_reduction_per_improved_seed_min=2,
            zero_constraint_violations=True),formal_release_eligible=False,automatic_adoption=False))
    print(json.dumps(dict(prepared=True,episodes=len(jobs),protocol_sha256=sha(OUT/'protocol.json'))))
def verify():
    p=json.loads((OUT/'protocol.json').read_text());assert sha(__file__)==p['harness_sha256']
    for k,v in p['source_sha256'].items():assert sha(ROOT/k)==v
    for name,key in (('jobs.json','jobs_sha256'),('references.json','references_sha256')):assert sha(OUT/name)==p[key]
    for model in p['models'].values():assert sha(model['path'])==model['sha256']
    assert sha(ROOT/'data/benchmarks_v12/dev/manifest.json')==p['dev_manifest_sha256']
    return p
def resources():
    return dict(RAM_GiB=(int(Path('/sys/fs/cgroup/memory.max').read_text())-int(Path('/sys/fs/cgroup/memory.current').read_text()))/2**30,
        disk_GiB=shutil.disk_usage(OUT).free/2**30)
def worker(index):
    verify();os.sched_setaffinity(0,{CPUS[index]});os.nice(5)
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    sys.path.insert(0,str(ROOT));import control.guidance as guidance
    original=guidance.fields;cap=2.2
    def fields(world):
        present='boids_max_speed' in world.config;old=world.config.get('boids_max_speed')
        try:world.config['boids_max_speed']=cap;return original(world)
        finally:
            if present:world.config['boids_max_speed']=old
            else:world.config.pop('boids_max_speed')
    guidance.fields=fields
    from evaluate_foundation import _worker_init,_run_episode
    _worker_init();directory=OUT/f'worker_{index}';directory.mkdir(exist_ok=False)
    for job in json.loads((OUT/'jobs.json').read_text())[index::4]:
        guard=resources();assert guard['RAM_GiB']>=4 and guard['disk_GiB']>=2,guard
        cap=job['cap'];job['fingerprint']=sha(OUT/'protocol.json');r=_run_episode(job)
        row={k:r[k] for k in ('reason','elapsed_s','confirmed_count','control_calls','physics_steps','constraint_violations')}
        row.update(index=job['index'],cap=cap,seed=job['trained_seed'],group=job['group'],method=job['method'],
            scene_sha256=job['scene_sha256'],source_record=job['record_path'])
        with (directory/'episodes.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    verify()
def summarize():
    rows=[json.loads(s) for i in range(4) for s in (OUT/f'worker_{i}/episodes.jsonl').read_text().splitlines()];assert len(rows)==1196
    refs=json.loads((OUT/'references.json').read_text());allrows=rows+[dict(r,cap=2.2) for r in refs]
    def stat(selected):return dict(episodes=len(selected),safe=sum(r['reason']=='safe_success' for r in selected),
        collisions=sum(r['reason'].endswith('collision') for r in selected),confirmed=sum(r['confirmed_count'] for r in selected),
        terminal_counts=dict(Counter(r['reason'] for r in selected)),constraint_violations=sum(r['constraint_violations'] for r in selected))
    boids={str(cap):{f'{m}_1':stat([r for r in rows if r['method']=='Boids' and r['cap']==cap and r['group']==f'{m}_1']) for m in (3,4,5,6)} for cap in (2.2,3.0)}
    fusion={str(seed):{str(cap):{mode:stat([r for r in allrows if r['method']!='Boids' and r['seed']==seed and r['cap']==cap and r['group'].endswith('_1')==(mode=='single')]) for mode in ('single','multi')} for cap in (2.2,3.0)} for seed in (41,73,109)}
    singles=[];multis=[]
    for values in fusion.values():
        a,b=values['2.2'],values['3.0'];singles.append(b['single']['safe']>=a['single']['safe']-3 and b['single']['collisions']<=a['single']['collisions']+1)
        multis.append(b['multi']['confirmed']>=a['multi']['confirmed']+4 and b['multi']['collisions']<=a['multi']['collisions']-2)
    passed=all(singles) and sum(multis)>=2 and all(r['constraint_violations']==0 for r in rows)
    write(OUT/'summary.json',dict(at_utc=now(),boids=boids,fusion=fusion,diagnostic_screen_met=passed,episodes=len(rows),
        World_steps=sum(r['control_calls'] for r in rows),optimizer_updates=0,formal_release_eligible=False,automatic_adoption=False,
        protocol_sha256=sha(OUT/'protocol.json'),record_sha256={str(i):sha(OUT/f'worker_{i}/episodes.jsonl') for i in range(4)}))
    print(json.dumps(dict(summary_sha256=sha(OUT/'summary.json'),boids=boids,fusion=fusion,diagnostic_screen_met=passed)))
def run():
    verify();usage=lambda:int(dict(s.split() for s in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())['usage_usec'])/1e6
    while True:
        u,t=usage(),time.monotonic();time.sleep(2);cores=(usage()-u)/(time.monotonic()-t);guard=resources()
        assert guard['RAM_GiB']>=6 and guard['disk_GiB']>=3,guard
        if cores+4<=18:break
        time.sleep(15)
    write(OUT/'launch_receipt.json',dict(at_utc=now(),pid=os.getpid(),pgid=os.getpgrp(),admission=dict(cores=cores,**guard)))
    processes=[];handles=[]
    try:
        for i in range(4):
            out=(OUT/f'worker{i}.stdout').open('x');err=(OUT/f'worker{i}.stderr').open('x');handles.extend((out,err))
            processes.append(subprocess.Popen([sys.executable,'-u',__file__,'worker','--index',str(i)],stdout=out,stderr=err))
        for p in processes:
            if p.wait()!=0:raise RuntimeError('Replication worker failed; inspect retained stderr')
    finally:
        for p in processes:
            if p.poll() is None:p.terminate();p.wait()
        for f in handles:f.close()
    summarize()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('prepare','run','worker'));p.add_argument('--index',type=int);a=p.parse_args()
    try:worker(a.index) if a.action=='worker' else globals()[a.action]()
    except BaseException as e:
        if (OUT/'protocol.json').exists() and not (OUT/'interrupted.json').exists():write(OUT/'interrupted.json',dict(at_utc=now(),error=type(e).__name__,message=str(e)))
        raise
