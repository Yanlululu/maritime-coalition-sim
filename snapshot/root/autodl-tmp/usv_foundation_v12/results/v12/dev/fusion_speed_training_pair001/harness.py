"""Fresh matched fusion training: controller speed cap only; private dev study."""
from pathlib import Path
from datetime import datetime,timezone
from collections import Counter
import argparse,copy,hashlib,json,os,shutil,signal,subprocess,sys,threading,time,traceback
ROOT=Path('/root/autodl-tmp/usv_foundation_v12')
OUT=ROOT/'results/v12/dev/fusion_speed_training_pair001'
MAIN=ROOT/'results/v12/main_training_attempt003'
ARMS=('speed_2p2','speed_3p0');CPUS={ARMS[0]:[196,203],ARMS[1]:[197,199]}
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
now=lambda:datetime.now(timezone.utc).isoformat()
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def emit(p,x):
    with p.open('a') as f:f.write(json.dumps(x,allow_nan=False)+'\n')
def prepare():
    assert {p.name for p in OUT.iterdir()}=={'harness.py'}
    replication=ROOT/'results/v12/dev/control_speed_replication001/summary.json'
    assert sha(replication)=='071de246260e911f46670836712910c9af8da2332689d488a6d5905ae2d6bb1f'
    assert not json.loads(replication.read_text())['diagnostic_screen_met']
    config=json.loads((MAIN/'configs/fusion_seed_41.json').read_text())
    for key in ('observer_protocol','observer_harness_sha256'):config.pop(key,None)
    assert config['mission_training'] and config['world_config']=={} and config['imitation_updates']==4000 and config['imitation_steps']==3000
    config.update(steps=200000,experiment_role='pilot',device='cuda:0',threads=1,workers=2,worlds=2,
        cuda_memory_fraction=.10,early_stop_plateau=False,validation_workers=2,validation_every=20000,
        checkpoint_every=20000,log_every=1000)
    write(OUT/'requested_config.json',config)
    originals={p.relative_to(ROOT).as_posix():sha(p) for folder in ('env','control','scheduling','data') for p in sorted((ROOT/folder).glob('*.py'))}
    originals['evaluate_foundation.py']=sha(ROOT/'evaluate_foundation.py')
    sources={}
    for arm in ARMS:
        code=OUT/arm/'code';code.mkdir(parents=True)
        for name in originals:
            destination=code/name;destination.parent.mkdir(exist_ok=True);shutil.copyfile(ROOT/name,destination)
        if arm==ARMS[1]:
            p=code/'control/guidance.py';text=p.read_text();old='config.get("boids_max_speed", 2.2)';assert text.count(old)==1
            p.write_text(text.replace(old,'config.get("boids_max_speed", 3.0)'))
        sources[arm]={name:sha(code/name) for name in originals}
    assert [k for k in originals if sources[ARMS[0]][k]!=sources[ARMS[1]][k]]==['control/guidance.py']
    cases=json.loads((MAIN/'multi_dev_cases.json').read_text());assert len(cases)==32;write(OUT/'multi_cases.json',cases)
    write(OUT/'protocol.json',dict(schema='usv-fresh-fusion-speed-training-pair-v1',at_utc=now(),harness_sha256=sha(__file__),
        source_sha256=sources,config_sha256=sha(OUT/'requested_config.json'),multi_cases_sha256=sha(OUT/'multi_cases.json'),
        manifests={s:sha(ROOT/f'data/benchmarks_v12/{s}/manifest.json') for s in ('train','dev')},
        antecedent_replication_sha256=sha(replication),antecedent_screen='FAIL; no direct transfer adopted',
        rationale='All3 frozen transferred Actors improved single completion with3.0m/s but multi gains were inconsistent. Test fresh joint adaptation, not presume transfer success or relabel its failed screen.',
        intervention='Only Boids desired-ground-speed cap2.2 versus3.0m/s differs. Both BC and RL use their declared controller setting. No physical/target/deadline/safety/hold or role-matching change.',
        from_scratch=True,checkpoint_loaded=False,seed=41,World_steps_per_arm=200000,RL_updates_per_arm=98001,
        separately_counted_BC_World_steps_per_arm=3000,separately_counted_BC_updates_per_arm=4000,
        architecture='Unchanged full512 MOE/Decision/conditional Gaussian Adapter/twin Critic, external-context-v5.',
        common='Same frozen train/dev,80k agility curriculum,50/50single/multi World steps,uniform active-vessel Replay200k,batch256,1SACupdate/2World steps; all original rewards, optimizers and entropy objectives.',
        initial_comparison='Actual pre-BC network and CPU/CUDA RNG digests must match. Later episode sequences can diverge from different physical durations; no paired transition identity after interventions is claimed.',
        validation='Raw policies on100 fixed single dev every20k.32 common multi jobs per arm at180k and200k after training. No Actor averaging or peak selection.',
        screen=dict(points=[180000,200000],candidate_single_safe_gain_min=5,candidate_single_extra_collisions_max=1,
            candidate_multi_safe_min=2,candidate_multi_confirmed_gain_min=6,candidate_multi_collision_reduction_min=3,
            candidate_mean_lambda_range=[.15,.85],zero_constraints=True),
        resource=dict(CPU_affinity=CPUS,GPU=0,GPU_fraction_each=.10,minimum_RAM_GiB=4,minimum_GPU_free_MiB=4096,minimum_disk_GiB=2,total_CPU_target=18),
        formal_release_eligible=False,automatic_adoption=False,automatic_extension=False,convergence_claim=False))
    print(json.dumps(dict(prepared=True,protocol_sha256=sha(OUT/'protocol.json'))))
def verify():
    p=json.loads((OUT/'protocol.json').read_text());assert sha(__file__)==p['harness_sha256']
    assert sha(OUT/'requested_config.json')==p['config_sha256'] and sha(OUT/'multi_cases.json')==p['multi_cases_sha256']
    for arm,files in p['source_sha256'].items():
        for name,value in files.items():assert sha(OUT/arm/'code'/name)==value,(arm,name)
    for split,value in p['manifests'].items():assert sha(ROOT/f'data/benchmarks_v12/{split}/manifest.json')==value
    return p
def configure(arm,cuda):
    os.sched_setaffinity(0,set(CPUS[arm]));os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='0' if cuda else '',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    sys.path.insert(0,str(OUT/arm/'code'))
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    if cuda:torch.cuda.set_per_process_memory_fraction(.10,0)
def tensor_digest(state):
    h=hashlib.sha256()
    for name,tensor in sorted(state.items()):
        a=tensor.detach().cpu().contiguous().numpy();h.update(name.encode());h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()
def resources():
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],text=True).strip().splitlines()[0]
    util,used,total=map(int,raw.split(','))
    return dict(RAM_GiB=(int(Path('/sys/fs/cgroup/memory.max').read_text())-int(Path('/sys/fs/cgroup/memory.current').read_text()))/2**30,
        disk_bytes=shutil.disk_usage(OUT).free,GPU_free_MiB=total-used,GPU_utilization=util)
def guard(arm,step,initial=False):
    usage=lambda:int(dict(x.split() for x in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())['usage_usec'])/1e6
    while True:
        a,t=usage(),time.monotonic();time.sleep(1);cores=(usage()-a)/(time.monotonic()-t);r=resources()
        emit(OUT/f'resources_{arm}.jsonl',dict(at_utc=now(),step=step,total_idle_stage_cores=cores,**r))
        if r['RAM_GiB']<4 or r['disk_bytes']<2*2**30 or r['GPU_free_MiB']<4096:raise RuntimeError('Own training stopped for shared RAM/disk/GPU headroom')
        if cores+(4 if initial else 2)<=18 and (not initial or r['GPU_free_MiB']>=6144):return r
        time.sleep(15)
def train_arm(arm):
    verify();configure(arm,True);admission=guard(arm,0,True)
    import torch
    from control.train import train
    stop=threading.Event()
    def watch():
        bad=0
        while not stop.wait(30):
            r=resources();bad=bad+1 if r['RAM_GiB']<4 or r['disk_bytes']<2*2**30 or r['GPU_free_MiB']<4096 else 0
            if bad>=2:os.kill(os.getpid(),signal.SIGINT);return
    t=threading.Thread(target=watch,daemon=True);t.start()
    def observer(event,sac,settings,step,run,measured):
        if event=='boundary':guard(arm,step)
        if event=='initialized':
            write(OUT/arm/'initial_identity.json',dict(actor=tensor_digest(sac.actor.state_dict()),critic=tensor_digest(sac.critic.state_dict()),target=tensor_digest(sac.target.state_dict()),
                CPU_RNG=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),CUDA_RNG=hashlib.sha256(torch.cuda.get_rng_state().cpu().numpy().tobytes()).hexdigest(),RL_updates=sac.updates,BC_updates=0))
        if event=='initialized':
            # Explicitly measure the random policy before the separately logged BC.
            from control.train import validate
            before=torch.get_rng_state().clone();row=validate(sac.actor,settings,0)
            assert torch.equal(before,torch.get_rng_state());write(OUT/arm/'pre_BC_validation.json',row)
    write(OUT/arm/'launch_receipt.json',dict(at_utc=now(),pid=os.getpid(),pgid=os.getpgrp(),admission=admission,protocol_sha256=sha(OUT/'protocol.json')))
    try:train(json.loads((OUT/'requested_config.json').read_text()),OUT/arm/'run',observer=observer)
    finally:stop.set();t.join(timeout=1)
    verify()
def multi_arm(arm):
    p=verify();configure(arm,False)
    from evaluate_foundation import _run_episode
    for step in (180000,200000):
        model=OUT/arm/f'run/checkpoints/validation_{step:09d}.pt';records=[];directory=OUT/arm/f'multi_{step:06d}';directory.mkdir()
        for i,c in enumerate(json.loads((OUT/'multi_cases.json').read_text())):
            scene_path=ROOT/'data/benchmarks_v12/dev'/c['relative'];assert sha(scene_path)==c['sha256']
            job=dict(out=str(directory),record_path=f'records/{i:03d}.json',fingerprint=sha(OUT/'protocol.json'),scene=json.loads(scene_path.read_text()),scene_sha256=c['sha256'],
                mode='multi',method=c['method'],group=c['relative'].split('/')[0],controller_baseline='ARBoids',controller_role='development_fresh_speed_training',
                trained_seed=41,checkpoint=str(model),checkpoint_sha256=sha(model),device='cpu',alns_iterations=16,efficacy_calibration=None)
            records.append(_run_episode(job))
        write(directory/'summary.json',dict(step=step,episodes=32,safe=sum(r['reason']=='safe_success' for r in records),collisions=sum(r['reason'].endswith('collision') for r in records),
            confirmed=sum(r['confirmed_count'] for r in records),constraint_violations=sum(r['constraint_violations'] for r in records),terminal_counts=dict(Counter(r['reason'] for r in records))))
    verify()
def compare():
    verify();identities=[json.loads((OUT/a/'initial_identity.json').read_text()) for a in ARMS];assert identities[0]==identities[1]
    rows={}
    for arm in ARMS:
        summary=json.loads((OUT/arm/'run/summary.json').read_text());assert summary['step']==200000 and summary['SAC_updates']==98001 and summary['bc_updates']==4000 and summary['bc_env_steps']==3000
        rows[arm]={r['step']:r for r in map(json.loads,(OUT/arm/'run/validation.jsonl').read_text().splitlines())}
    points=[]
    for step in (180000,200000):
        a,b=[rows[arm][step] for arm in ARMS];ma,mb=[json.loads((OUT/arm/f'multi_{step:06d}/summary.json').read_text()) for arm in ARMS]
        assert sorted((r['n_usv'],r['scenario_sha256']) for r in a['records'])==sorted((r['n_usv'],r['scenario_sha256']) for r in b['records'])
        checks=dict(single_safe_gain=b['successes']>=a['successes']+5,single_collision_limit=b['collisions']<=a['collisions']+1,
            multi_safe_min=mb['safe']>=2,multi_confirmed_gain=mb['confirmed']>=ma['confirmed']+6,multi_collision_reduction=mb['collisions']<=ma['collisions']-3,
            noncollapse=.15<=b['fusion_weight_mean']<=.85,zero_constraints=ma['constraint_violations']==mb['constraint_violations']==0)
        points.append(dict(step=step,control_single={k:a[k] for k in ('successes','collisions','timeouts','fusion_weight_mean')},candidate_single={k:b[k] for k in ('successes','collisions','timeouts','fusion_weight_mean')},
            control_multi=ma,candidate_multi=mb,checks=checks,passed=all(checks.values())))
    write(OUT/'comparison.json',dict(at_utc=now(),points=points,diagnostic_screen_met=all(r['passed'] for r in points),protocol_sha256=sha(OUT/'protocol.json'),
        final_weight_sha256={arm:sha(OUT/arm/'run/lower.pt') for arm in ARMS},formal_release_eligible=False,automatic_adoption=False,convergence_claim=False))
    print((OUT/'comparison.json').read_text())
def run():
    verify();write(OUT/'launch_receipt.json',dict(at_utc=now(),pid=os.getpid(),pgid=os.getpgrp(),protocol_sha256=sha(OUT/'protocol.json')))
    for action in ('train_arm','multi_arm'):
        procs=[];handles=[]
        try:
            for arm in ARMS:
                o=(OUT/f'{arm}_{action}.stdout').open('x');e=(OUT/f'{arm}_{action}.stderr').open('x');handles.extend((o,e))
                procs.append(subprocess.Popen([sys.executable,'-u',__file__,action,'--arm',arm],stdout=o,stderr=e))
            while any(proc.poll() is None for proc in procs):
                if any(proc.poll() not in (None,0) for proc in procs):raise RuntimeError(f'{action} failed; retained child logs')
                time.sleep(5)
            if any(proc.returncode!=0 for proc in procs):raise RuntimeError(f'{action} failed; retained child logs')
        finally:
            for proc in procs:
                if proc.poll() is None:proc.terminate();proc.wait()
            for f in handles:f.close()
    compare()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('prepare','run','train_arm','multi_arm'));p.add_argument('--arm',choices=ARMS);a=p.parse_args()
    try:globals()[a.action](a.arm) if a.action.endswith('_arm') else globals()[a.action]()
    except BaseException as exc:
        if (OUT/'protocol.json').exists() and not (OUT/'interrupted.json').exists():write(OUT/'interrupted.json',dict(at_utc=now(),error=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
        raise
