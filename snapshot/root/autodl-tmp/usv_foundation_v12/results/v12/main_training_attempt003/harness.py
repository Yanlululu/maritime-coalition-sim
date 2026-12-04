"""Registered scratch fusion training with actual dev measurements and fixed averaging.

No dev observation enters Replay. The observer never changes the live learner,
its RNG, physical state, reward, schedule or optimizer. Parameter averaging is
an explicitly labelled inference policy, never smoothing of measured outcomes.
"""
from pathlib import Path
from datetime import datetime,timezone
from collections import deque,Counter
import argparse,copy,hashlib,json,os,shutil,signal,sys,tarfile,threading,time,traceback
ROOT=Path('/root/autodl-tmp/usv_foundation_v12')
OUT=ROOT/'results/v12/main_training_attempt003'
SOURCE=ROOT/'results/v12/dev/external_context_candidate001/code'
PREFLIGHT=ROOT/'results/v12/dev/external_context_closed_loop001/summary.json'
SEEDS=(41,73,109)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf8') as f:json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
def emit(p,obj):
    with Path(p).open('a',encoding='utf8') as f:f.write(json.dumps(obj,ensure_ascii=False,allow_nan=False)+'\n')
def prepare():
    assert set(p.name for p in OUT.iterdir())=={'harness.py','source.tar.gz'}
    assert sha(OUT/'source.tar.gz')=='80c4eb56607a0b5b16628d1b82cf84aca33673cba94d2e1f8791ca32a0463071'
    assert sha(PREFLIGHT)=='bfbcf41c76c26d991aab123dd1710c7d1acc726fa0e1ce5b2064c6343caa079d'
    assert json.loads(PREFLIGHT.read_text())['interface_checks_passed']
    code=OUT/'code';code.mkdir()
    with tarfile.open(OUT/'source.tar.gz') as archive:
        for member in archive.getmembers():
            path=Path(member.name)
            assert not path.is_absolute() and '..' not in path.parts and member.isfile()
            destination=code/path;destination.parent.mkdir(parents=True,exist_ok=True)
            with archive.extractfile(member) as stream,destination.open('xb') as f:shutil.copyfileobj(stream,f)
    change=json.loads((code/'LONG_TRAIN_CHANGE.json').read_text())
    assert change['changed']==['control/train.py']
    assert all(sha(code/k)==v for k,v in change['after'].items())
    assert all(sha(SOURCE/k)==v for k,v in change['before'].items())
    shutil.copyfile(ROOT/'evaluate_foundation.py',code/'evaluate_foundation.py')
    configurations={}
    for seed in SEEDS:
        original=ROOT/f'results/v12/main_training_attempt002/fusion_seed_{seed}/config.json'
        c=json.loads(original.read_text())
        for key in ('baseline','observation_schema','foundation_version','training_source_sha256','library_evidence'):c.pop(key,None)
        assert c['seed']==seed and c['policy_mode']=='fusion' and c['imitation_updates']==4000 and c['imitation_steps']==3000
        assert c['capacity']==200000 and c['warmup']==4000 and c['curriculum_steps']==80000
        c.update(steps=1200000,experiment_role='main',mission_training=True,
            mission_training_schedulers=['Fixed3Parallel','NearestDistance'],
            observation_schema='marine-fusion-external-context-v5',threads=2,workers=2,worlds=2,
            validation_workers=2,validation_every=20000,checkpoint_every=20000,log_every=1000,
            early_stop_plateau=False,plateau_min_steps=400000,plateau_min_updates=198001,
            train_library=str(ROOT/'data/benchmarks_v12/train'),dev_library=str(ROOT/'data/benchmarks_v12/dev'),
            observer_harness_sha256=sha(__file__),
            observer_protocol={'pre_BC_validation':True,'actor_snapshot_every':10000,'actor_average_window':5,
                'actor_average_validation_every':20000,'multi_dev_every':100000,'multi_dev_cases':32,
                'final_selection_rule':'final rolling five-actor parameter mean; no best-score selection',
                'update_semantics':'ordinary raw-actor SAC; averaged actors never generate training actions'})
        write(OUT/f'configs/fusion_seed_{seed}.json',c);configurations[str(seed)]=sha(OUT/f'configs/fusion_seed_{seed}.json')
    cases=json.loads((ROOT/'results/v12/dev/context_mission_paired001/protocol.json').read_text())['cases']
    cases=[c for c in cases if c['mode']=='multi'];assert len(cases)==32
    write(OUT/'multi_dev_cases.json',cases)
    files={p.relative_to(OUT).as_posix():sha(p) for p in code.rglob('*') if p.is_file()}
    files.update({f'configs/fusion_seed_{seed}.json':value for seed,value in configurations.items()})
    files['multi_dev_cases.json']=sha(OUT/'multi_dev_cases.json')
    protocol={'schema':'usv-v12-main-mixed-mission-training-v1','created_at_utc':now(),'harness_sha256':sha(__file__),
        'from_scratch':True,'seeds':list(SEEDS),'world_steps_per_seed':1200000,'RL_updates_per_seed':598001,
        'BC_world_steps_per_seed':3000,'BC_updates_per_seed':4000,'checkpoint_loaded':False,
        'observation_schema':'marine-fusion-external-context-v5',
        'rationale':['legacy training never experienced multiple targets; current nearest contexts duplicate own entities',
            'short continuation did not pass its fixed screen; do not represent it as solved',
            'three-seed fixed last-five parameter averaging improved pooled dev safe counts181to205/300, collision10to8',
            'longer independently initialized mixed-task training tests adequate exposure; no claim that budget implies convergence'],
        'changes_vs_attempt002':['external-only current obstacle kinematics in fusion (own crew/target remain encoded)',
            '50percent single and50percent actual multi-target World steps via the unified mission engine',
            '1.2M World-step budget; raw-actor minimum plateau assessment400k/198001updates',
            'separate measured preBC baseline; transparent fixed rolling-parameter-average diagnostics'],
        'unchanged':['frozen scenarios and natural deadlines','full Fossen physics','target dynamics and sustained confirmation',
            'reactive safety horizon<=0.5s','original common reward','MOE/Decision/Adapter and twin512width critics',
            'optimizer rates, entropy objectives, replay size200k, update ratio and80k agility curriculum'],
        'single_dev':'100 fixed cases total25per size every20k, plus real preBC and postBC measurements',
        'multi_dev':'same predeclared32 cases/method jobs every100k using the fixed averaged policy; natural terminal only',
        'formal_eval_episodes':0,'final_holdout_read':False,'automatic_release':False,
        'final_average_plateau_required':True,'no_failed_screen_relabeling':True,
        'preflight_sha256':sha(PREFLIGHT),'files':files,
        'manifests':{s:sha(ROOT/f'data/benchmarks_v12/{s}/manifest.json') for s in ('train','dev','eval')},
        'resource':{'affinity_cores_per_job':3,'total_target_quota_cores':18,'minimum_available_RAM_GiB':4,'minimum_free_disk_GiB':1}}
    write(OUT/'protocol.json',protocol)
    print(json.dumps({'prepared':True,'protocol_sha256':sha(OUT/'protocol.json'),'World_steps':0,'optimizer_updates':0}))
def verify():
    p=json.loads((OUT/'protocol.json').read_text())
    assert sha(__file__)==p['harness_sha256']
    for rel,expected in p['files'].items():
        if sha(OUT/rel)!=expected:raise RuntimeError('Bound source/config changed: '+rel)
    for split,expected in p['manifests'].items():
        if sha(ROOT/f'data/benchmarks_v12/{split}/manifest.json')!=expected:raise RuntimeError('Frozen split changed')
    return p
def resources():
    import psutil
    available=int(Path('/sys/fs/cgroup/memory.max').read_text())-int(Path('/sys/fs/cgroup/memory.current').read_text())
    return {'memory_available':min(available,psutil.virtual_memory().available),'disk_free':shutil.disk_usage(OUT).free}
def used_cores(seconds=2):
    usage=lambda:int(dict(x.split() for x in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())['usage_usec'])
    a,t=usage(),time.monotonic();time.sleep(seconds)
    return (usage()-a)/1e6/(time.monotonic()-t)
def evaluator_initialize():
    os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    sys.path.insert(0,str(OUT/'code'))
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
def evaluator_episode(job):
    from evaluate_foundation import _run_episode
    return _run_episode(job)
class Observer:
    def __init__(self,seed):self.seed=seed;self.window=deque(maxlen=5);self.history=[];self.last_snapshot=-1
    def capture(self,sac,step,run):
        import torch
        if step<=0 or step%10000 or step==self.last_snapshot:return
        path=run/f'monitor_actor_snapshots/actor_{step:09d}.pt';path.parent.mkdir(exist_ok=True)
        data={'format':'usv-raw-actor-monitor-v1','step':step,'RL_updates':sac.updates,
            'actor':{k:v.detach().cpu().clone() for k,v in sac.actor.state_dict().items()},
            'actor_config':sac.actor.distribution_config(),'protocol_sha256':sha(OUT/'protocol.json')}
        with path.open('xb') as f:torch.save(data,f)
        self.window.append({'path':str(path),'step':step,'sha256':sha(path)});self.last_snapshot=step
    def __call__(self,event,sac,settings,step,run,measured):
        import numpy as np,torch
        from control.train import validate,empirical_plateau
        if event=='initialized':
            if step!=0:raise ValueError('This registered experiment starts from scratch only')
            before=torch.get_rng_state().clone()
            row=validate(sac.actor,settings,0)
            assert torch.equal(before,torch.get_rng_state())
            row.update(event='random_initialization_validation',initialization_phase='before_behavior_cloning',BC_updates=0,BC_env_steps=0,SAC_updates=0)
            write(run/'random_initial_validation.json',row)
            with (run/'random_initial_actor.pt').open('xb') as f:torch.save({'actor':sac.actor.state_dict(),'actor_config':sac.actor.distribution_config(),'BC_updates':0,'RL_updates':0},f)
            emit(run/'observer.jsonl',{'event':'pre_BC_measured','at_utc':now(),'successes':row['successes'],'collisions':row['collisions'],'BC_updates':0,'RL_updates':0})
            return
        if event=='boundary':
            self.capture(sac,step,run)
            while True:
                r={**resources(),'other_idle_stage_cores':used_cores(),'at_utc':now(),'step':step,'own_max_cores':3}
                if r['memory_available']<4*2**30 or r['disk_free']<2**30:raise RuntimeError('Own training stopped for RAM/disk headroom')
                if r['other_idle_stage_cores']+3<=18:break
                emit(run/'runtime_resources.jsonl',dict(r,event='resource_pause',physics_advanced=False));time.sleep(15)
            emit(run/'runtime_resources.jsonl',r);return
        if event=='finished':
            report=empirical_plateau(self.history,settings)
            write(run/'averaged_policy_summary.json',{'step':step,'RL_updates':sac.updates,'policy_rule':settings['observer_protocol'],
                'actual_measured_history':self.history,'empirical_plateau':report,'selected_by_rule':'last_five_parameter_mean',
                'selected_checkpoint':f'averaged_checkpoints/average_{step:09d}.pt' if len(self.window)==5 else None,
                'formal_evaluation':False,'release_approved':False})
            return
        if event!='validation':raise ValueError(event)
        self.capture(sac,step,run)
        if len(self.window)<5:return
        expected=list(range(step-40000,step+1,10000))
        assert [r['step'] for r in self.window]==expected
        rng_before=torch.get_rng_state().clone()
        snapshots=[]
        for row in self.window:
            assert sha(row['path'])==row['sha256']
            snapshots.append(torch.load(row['path'],map_location='cpu',weights_only=True)['actor'])
        average={k:torch.stack([s[k].double() for s in snapshots]).mean(dim=0).to(v.dtype) for k,v in snapshots[0].items()}
        raw_checkpoint=run/f'checkpoints/validation_{step:09d}.pt'
        derived=torch.load(raw_checkpoint,map_location='cpu',weights_only=True)
        derived['training']['actor']=average
        derived['policy_postprocessing']={'kind':'rolling_actor_parameter_mean','window':copy.deepcopy(list(self.window)),
            'raw_checkpoint_sha256':sha(raw_checkpoint),'no_optimizer_updates':True,'no_metric_smoothing':True,
            'protocol_sha256':sha(OUT/'protocol.json')}
        derived['checkpoint_kind']='inference_only'
        checkpoint=run/f'averaged_checkpoints/average_{step:09d}.pt';checkpoint.parent.mkdir(exist_ok=True)
        with checkpoint.open('xb') as f:torch.save(derived,f)
        actor=copy.deepcopy(sac.actor);actor.load_state_dict(average);actor.eval()
        row=validate(actor,settings,step);row.update(SAC_updates=sac.updates,BC_updates=settings['imitation_updates'],
            policy_postprocessing=derived['policy_postprocessing'],checkpoint_sha256=sha(checkpoint))
        compact={k:v for k,v in row.items() if k not in ('records','policy_postprocessing')}
        self.history.append(compact);row['empirical_plateau']=empirical_plateau(self.history,settings)
        emit(run/'averaged_validation.jsonl',row)
        if step%100000==0:self.multi(run,step,checkpoint,settings)
        assert torch.equal(rng_before,torch.get_rng_state()),'Read-only observer consumed learner RNG'
        assert all(torch.equal(v,original) for v,original in zip(sac.actor.state_dict().values(),snapshots[-1].values())), 'Observer modified live learner'
        emit(run/'observer.jsonl',{'event':'averaged_policy_measured','step':step,'at_utc':now(),'successes':row['successes'],
            'collisions':row['collisions'],'empirical_plateau':row['empirical_plateau'],'checkpoint_sha256':sha(checkpoint)})
    def multi(self,run,step,checkpoint,settings):
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing as mp
        cases=json.loads((OUT/'multi_dev_cases.json').read_text());destination=run/f'multi_dev_{step:09d}';destination.mkdir()
        checksum=sha(checkpoint);jobs=[]
        for i,c in enumerate(cases):
            path=ROOT/'data/benchmarks_v12/dev'/c['relative'];assert sha(path)==c['sha256'];scene=json.loads(path.read_text())
            jobs.append({'out':str(destination),'record_path':f"records/{i:03d}_{c['method']}.json",
                'fingerprint':hashlib.sha256((sha(OUT/'protocol.json')+checksum+str(self.seed)).encode()).hexdigest(),
                'scene':scene,'scene_sha256':c['sha256'],'mode':'multi','method':c['method'],'group':c['relative'].split('/')[0],
                'controller_baseline':'ARBoids','controller_role':'main_development_fixed_parameter_average',
                'trained_seed':self.seed,'checkpoint':str(checkpoint),'checkpoint_sha256':checksum,'device':'cpu',
                'alns_iterations':16,'efficacy_calibration':None})
        write(destination/'evaluation_manifest.json',{'formal_evaluation':False,'jobs':jobs,'protocol_sha256':sha(OUT/'protocol.json')})
        with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn'),initializer=evaluator_initialize) as pool:
            records=list(pool.map(evaluator_episode,jobs))
        row={'step':step,'seed':self.seed,'episodes':len(records),'terminal_counts':dict(Counter(r['reason'] for r in records)),
            'safe_successes':sum(r['safe_success'] for r in records),'collisions':sum(r['reason'].endswith('collision') for r in records),
            'confirmed_targets':sum(r['confirmed_count'] for r in records),'constraint_violations':sum(r['constraint_violations'] for r in records),
            'reinforcements':sum(r['reinforcement_count'] for r in records),'checkpoint_sha256':checksum,'formal_evaluation':False}
        assert row['constraint_violations']==0;write(destination/'summary.json',row);emit(run/'multi_validation.jsonl',row)
def run(seed,cpus):
    verify();assert seed in SEEDS and len(cpus)==3 and len(set(cpus))==3 and set(cpus)<=os.sched_getaffinity(0)
    launch=OUT/f'launches/fusion_seed_{seed}';launch.mkdir(parents=True,exist_ok=False)
    r={**resources(),'already_used_cores':used_cores(3),'cpus':cpus,'at_utc':now()}
    r['admitted']=r['memory_available']>=4*2**30 and r['disk_free']>=2*2**30 and r['already_used_cores']+3<=18
    write(launch/'admission.json',r)
    if not r['admitted']:raise RuntimeError('Resource admission failed; no training started')
    os.sched_setaffinity(0,cpus);os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    sys.path.insert(0,str(OUT/'code'))
    from control.train import train
    c=json.loads((OUT/f'configs/fusion_seed_{seed}.json').read_text())
    write(launch/'receipt.json',{'pid':os.getpid(),'pgid':os.getpgrp(),'cpus':cpus,'at_utc':now(),
        'protocol_sha256':sha(OUT/'protocol.json'),'from_scratch':True,'checkpoint_loaded':False})
    run_dir=OUT/f'fusion_seed_{seed}'
    stop=threading.Event()
    def watch():
        bad=0
        while not stop.wait(30):
            r=resources();bad=bad+1 if r['memory_available']<4*2**30 or r['disk_free']<2**30 else 0
            if bad>=2:os.kill(os.getpid(),signal.SIGINT);return
    t=threading.Thread(target=watch,daemon=True);t.start()
    try:train(c,run_dir,observer=Observer(seed))
    except BaseException:write(run_dir/'interrupted.json',{'at_utc':now(),'error':traceback.format_exc(),'automatic_resume':False});raise
    finally:stop.set();t.join(timeout=1)
    verify();write(run_dir/'ARTIFACTS_SHA256.json',{p.relative_to(run_dir).as_posix():sha(p) for p in run_dir.rglob('*') if p.is_file()})
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','run']);parser.add_argument('--seed',type=int);parser.add_argument('--cpus',type=int,nargs=3)
    a=parser.parse_args();prepare() if a.command=='prepare' else run(a.seed,a.cpus)
