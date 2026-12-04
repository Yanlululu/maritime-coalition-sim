"""Bounded uniform large-batch SAC continuation, conditional on prior screens."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, copy, hashlib, importlib.util, json, math, os, sys, time, traceback

ROOT=Path('/root/autodl-tmp/usv_foundation_v12')
OUT=ROOT/'results/v12/dev/large_batch_conditional001'
PAIR=ROOT/'results/v12/dev/uniform_reuse_pair001'
PAIR_SHA='112869901ca9632f02efae21bb080b9c1d21b3ab4f1e1286d23660fec473a3db'
START,BUDGET=600000,30000
FORMAT='usv-private-large-batch-continuation-v1'
def now():return datetime.now(timezone.utc).isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
    with Path(p).open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def emit(f,x):f.write(json.dumps(x,allow_nan=False)+'\n');f.flush()
def prepare():
    assert {p.name for p in OUT.iterdir()}=={'harness.py'}
    assert sha(PAIR/'protocol.json')==PAIR_SHA
    original=json.loads((PAIR/'protocol.json').read_text())
    assert not (PAIR/'comparison.json').exists(), 'Register before dependency outcomes'
    assert sha(original['parent'])==original['parent_sha256']
    write(OUT/'protocol.json',{'schema':'usv-large-batch-conditional-v1','created_at_utc':now(),
        'harness_sha256':sha(__file__),'dependency_protocol_sha256':PAIR_SHA,
        'parent':original['parent'],'parent_sha256':original['parent_sha256'],
        'source_sha256':original['source_sha256'],'support_sha256':original['support_sha256'],
        'manifest_sha256':original['manifest_sha256'],'parent_step':START,'parent_RL_updates':298001,
        'change':'Uniform Replay batch256->1024, preserving0.5 complete SAC updates per new World step.',
        'rationale':'Separate batch variance from update-frequency effects. Original upstream ARBoids uses batch4096; rare terminal residuals are large in current Replay. Neither observation proves a causal failure.',
        'upstream_configuration':'https://raw.githubusercontent.com/taojy687/ARBoids/67bfd8577c94b1e3a52deca4e77006eba1739c82/train/configs/train.yaml',
        'new_World_steps':BUDGET,'new_RL_updates':15000,'batch_size':1024,'Replay_rows_sampled':15360000,
        'comparison_sample_budget':'15k*1024 equals the prior higher-reuse arm60k*256. Optimizer and target-network update counts deliberately differ; compute-time equivalence is not claimed.',
        'comparison_control':str(PAIR/'original_half_update'),
        'initial_state':'Same immutable600k Actor/critics/targets/optimizers/Replay/PyTorch RNG/episode RNG as both prior arms; same independent Replay RNG197. Both studies start fresh physical workers; no live-world exact-resume claim.',
        'unchanged':['full67-value pure physical observations','full512 neural networks','BC0/no teacher',
            'uniform Replay distribution','reward/physics/target model','frozen train/dev cases and natural deadlines',
            'short0.5s safety','learning rates/gamma/tau/entropy targets','target agility1'],
        'validation_local_steps':[0,10000,20000,30000],'screen_steps':[20000,30000],
        'screen':{'safe_min_per100':5,'safe_improvement_vs_original_half_update_min':5,
            'collisions_max_per100':20,'additional_collisions_vs_control_max':3,'distinct_success_scene_seeds_min':3},
        'conditional_queue':'Run only after both prior arms naturally finish and the registered higher-update-reuse screen fails. If that screen passes, or it was skipped because positive-thrust passed, record NOT_RUN. Interrupted dependencies stop this job.',
        'CPU_affinity':[196,203],'minimum_RAM_GiB':4,'total_quota_limit_cores':18,
        'BC_updates':0,'formal_release_eligible':False,'automatic_adoption':False,'automatic_extension':False,
        'inference':'Exploratory conditional development screen; no multiple-comparison-adjusted efficacy claim or convergence claim.'})
    print(json.dumps({'prepared':True,'protocol_sha256':sha(OUT/'protocol.json'),'World_steps':0,'RL_updates':0}))
def verify():
    p=json.loads((OUT/'protocol.json').read_text())
    assert sha(__file__)==p['harness_sha256'] and sha(PAIR/'protocol.json')==p['dependency_protocol_sha256']
    assert sha(p['parent'])==p['parent_sha256'] and sha(PAIR/'support.py')==p['support_sha256']
    for name,digest in p['source_sha256'].items():assert sha(PAIR/'code'/name)==digest,name
    for split,digest in p['manifest_sha256'].items():assert sha(ROOT/f'data/benchmarks_v12/{split}/manifest.json')==digest
    return p
def run_when_ready():
    p=verify();os.sched_setaffinity(0,{196,203})
    write(OUT/'queue_receipt.json',{'at_utc':now(),'pid':os.getpid(),'pgid':os.getpgrp(),'protocol_sha256':sha(OUT/'protocol.json')})
    while not (PAIR/'comparison.json').is_file():
        if (PAIR/'not_run.json').exists():
            write(OUT/'not_run.json',{'at_utc':now(),'reason':'Upstream positive-thrust screen passed; dependent comparison was not run','World_steps':0});return
        if (PAIR/'interrupted.json').exists():raise RuntimeError('Dependency interrupted; no automatic substitute')
        time.sleep(30)
    dependency=json.loads((PAIR/'comparison.json').read_text())
    assert dependency['protocol_sha256']==PAIR_SHA
    if dependency['diagnostic_screen_met']:
        write(OUT/'not_run.json',{'at_utc':now(),'reason':'Higher-update-reuse screen passed; no automatic extra tuning','World_steps':0});return
    os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    spec=importlib.util.spec_from_file_location('large_batch_support',PAIR/'support.py')
    h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h);h.OUT=OUT
    with (OUT/'resource_admission.jsonl').open('x') as log:admission=h.guard(log,'before_allocation',[196,203])
    sys.path.insert(0,str(PAIR/'code'))
    import numpy as np,torch
    from control.sac import SharedSAC
    from control.train import Replay,validate
    from control.collectors import ProcessCollector
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    parent=torch.load(p['parent'],map_location='cpu',weights_only=True)
    assert parent['step']==START and parent['training']['updates']==298001 and parent['imitation_updates']==parent['imitation_env_steps']==0
    cfg=copy.deepcopy(parent['config']);cfg.update(workers=2,worlds=2,threads=2,validation_workers=2,batch_size=1024,
        train_library=str(ROOT/'data/benchmarks_v12/train'),dev_library=str(ROOT/'data/benchmarks_v12/dev'))
    assert cfg['policy_mode']=='sac' and cfg['imitation_steps']==cfg['imitation_updates']==0
    learner=SharedSAC(cfg);learner.restore(copy.deepcopy(parent['training']))
    replay=Replay(cfg['capacity'],67);replay.restore(parent['replay'])
    scene_rng=np.random.default_rng();scene_rng.bit_generator.state=copy.deepcopy(parent['numpy_rng'])
    replay_rng=np.random.default_rng(197);torch.set_rng_state(parent['torch_cpu_rng'].clone())
    identity={'learner':h.digest(learner.training_state()),'Replay':h.digest(replay.state_dict()),
        'episode_rng':h.digest(scene_rng.bit_generator.state),'torch_rng':h.digest(torch.get_rng_state())}
    assert identity==json.loads((PAIR/'original_half_update/initial_identity.json').read_text())
    write(OUT/'initial_identity.json',identity)
    write(OUT/'launch_receipt.json',{'at_utc':now(),'admission':admission,'protocol_sha256':sha(OUT/'protocol.json'),
        'dependency_comparison_sha256':sha(PAIR/'comparison.json'),'effective_config':cfg})
    (OUT/'raw').mkdir();local=updates=chunk=0;raw=[];started=time.monotonic()
    def measure():
        row=validate(learner.actor,cfg,START+local);row.update(local_step=local,new_RL_updates=updates,BC_updates=0,batch_size=1024)
        with (OUT/'validation.jsonl').open('a') as f:emit(f,row)
        with (OUT/f'actor_{local:06d}.pt').open('xb') as f:torch.save({'format':FORMAT,'actor':learner.actor.state_dict(),
            'actor_config':learner.actor.distribution_config(),'parent_sha256':p['parent_sha256'],'local_step':local,
            'new_RL_updates':updates,'formal_release_eligible':False},f)
        return row
    with (OUT/'training.jsonl').open('x',buffering=1) as log:
        initial=measure();reference=json.loads((PAIR/'parent_validation.json').read_text())
        key=lambda r:(r['n_usv'],r['scenario_seed'],r['scenario_sha256'],r['reason'],r['elapsed_s'])
        assert sorted(map(key,initial['records']))==sorted(map(key,reference['records']))
        with ProcessCollector(cfg,scene_rng,learner.actor,parent['episodes_started']) as collector:
            while local<BUDGET:
                if local%1000==0:h.guard(log,f'large_batch:{local}',[196,203])
                transitions=collector.batch(START+local,BUDGET-local)
                for worker,row in enumerate(transitions):
                    count=len(row['state']);local+=1
                    t={'state':row['state'].copy(),'action':row['joint'].copy(),'reward':np.asarray(row['rewards'],np.float32).reshape(count,1),
                        'successor':row['successor'].copy(),'terminal':np.full((count,1),float(row['terminal']),np.float32),
                        'worker_index':worker,'absolute_step':START+local}
                    assert all(np.isfinite(t[k]).all() for k in h.KEYS)
                    raw.append(t);replay.add(t['state'],t['action'],t['reward'][:,0],t['successor'],row['terminal'])
                    if row['terminal']:emit(log,{**row['record'],'local_step':local})
                    if local%2==0:
                        losses=learner.update(replay.sample(1024,replay_rng,learner.device));updates+=1
                        assert all(math.isfinite(x) for x in losses.values())
                if local%1000==0:emit(log,{'event':'progress','local_step':local,'new_RL_updates':updates,'wall_seconds':time.monotonic()-started,**losses})
                if local%2000==0:h.raw_save(OUT/'raw',chunk,raw);raw=[];chunk+=1
                if local%10000==0:measure()
            for row in collector.unfinished_records(START+local):emit(log,{**row,'local_step':local,'administrative_censor_not_terminal':True})
    if raw:h.raw_save(OUT/'raw',chunk,raw)
    assert updates==15000
    with (OUT/'final_full.pt').open('xb') as f:torch.save({'format':FORMAT,'training':learner.training_state(),'replay':replay.state_dict(),
        'episode_rng':scene_rng.bit_generator.state,'replay_rng':replay_rng.bit_generator.state,'torch_rng':torch.get_rng_state(),
        'parent_sha256':p['parent_sha256'],'new_World_steps':local,'new_RL_updates':updates,'BC_updates':0,'formal_release_eligible':False},f)
    reference={r['local_step']:r for r in map(json.loads,(PAIR/'original_half_update/validation.jsonl').read_text().splitlines())}
    results=[r for r in map(json.loads,(OUT/'validation.jsonl').read_text().splitlines()) if r['local_step']>0]
    points=[]
    for r in results:
        a=reference[r['local_step']];seeds={v['scenario_seed'] for v in r['records'] if v['reason']=='safe_success'}
        passed=r['successes']>=5 and r['successes']>=a['successes']+5 and r['collisions']<=20 and r['collisions']<=a['collisions']+3 and len(seeds)>=3
        points.append({'local_step':r['local_step'],'original_safe':a['successes'],'original_collisions':a['collisions'],
            'large_batch_safe':r['successes'],'large_batch_collisions':r['collisions'],'distinct_safe_scenes':len(seeds),'screen_passed':passed})
    verify()
    write(OUT/'comparison.json',{'at_utc':now(),'points':points,'diagnostic_screen_met':all(r['screen_passed'] for r in points[-2:]),
        'protocol_sha256':sha(OUT/'protocol.json'),'World_steps':local,'RL_updates':updates,'BC_updates':0,
        'final_full_sha256':sha(OUT/'final_full.pt'),'formal_release_eligible':False,'automatic_adoption':False,'convergence_claim':False})
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','run_when_ready']);args=parser.parse_args()
    try:{'prepare':prepare,'run_when_ready':run_when_ready}[args.command]()
    except BaseException:
        if (OUT/'protocol.json').exists() and not (OUT/'interrupted.json').exists():write(OUT/'interrupted.json',{'at_utc':now(),'error':traceback.format_exc()})
        raise
