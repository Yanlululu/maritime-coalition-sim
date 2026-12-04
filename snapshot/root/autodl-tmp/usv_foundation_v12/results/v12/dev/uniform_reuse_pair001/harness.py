"""Exact-state paired SAC continuation: uniform replay at two update budgets."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,copy,hashlib,importlib.util,json,math,os,shutil,sys,time,traceback
ROOT=Path('/root/autodl-tmp/usv_foundation_v12')
OUT=ROOT/'results/v12/dev/uniform_reuse_pair001'
SOURCE=ROOT/'results/v12/dev/own_success_replay_paired001'
MAIN=ROOT/'results/v12/main_training_attempt002/sac_seed_41'
PARENT=MAIN/'lower.pt'
DEPENDENCY=ROOT/'results/v12/dev/positive_thrust_prior_pilot001'
START,BUDGET=600000,30000
ARMS=('original_half_update','two_updates_per_world')
FORMAT='usv-private-uniform-reuse-pair-v1'
def now():return datetime.now(timezone.utc).isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
    with Path(p).open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def emit(f,x):f.write(json.dumps(x,allow_nan=False)+'\n');f.flush()
def prepare():
    assert {p.name for p in OUT.iterdir()}=={'harness.py'}
    cfg=json.loads((MAIN/'config.json').read_text());expected=cfg['training_source_sha256']
    originals={name:SOURCE/'code'/name for name in expected}
    originals['control/train.py']=ROOT/'results/v12/dev/adjacent_checkpoint_average001/code/control/train.py'
    assert all(sha(originals[name])==digest for name,digest in expected.items())
    code=OUT/'code';code.mkdir();sources={}
    for folder in ('env','control','scheduling','data'):
        (code/folder).mkdir()
        for src in sorted((SOURCE/'code'/folder).glob('*.py')):
            rel=src.relative_to(SOURCE/'code');original=originals.get(rel.as_posix(),src)
            shutil.copyfile(original,code/rel);sources[rel.as_posix()]=sha(original)
    assert all(sources[k]==v for k,v in expected.items())
    shutil.copyfile(SOURCE/'harness.py',OUT/'support.py')
    ref=next(r for r in (json.loads(x) for x in (MAIN/'validation.jsonl').read_text().splitlines()) if r['step']==START)
    write(OUT/'parent_validation.json',ref)
    write(OUT/'protocol.json',{'schema':'usv-uniform-replay-update-budget-pair-v1','created_at_utc':now(),
        'harness_sha256':sha(__file__),'support_sha256':sha(OUT/'support.py'),'source_sha256':sources,
        'parent':str(PARENT),'parent_sha256':sha(PARENT),'parent_step':START,'parent_RL_updates':298001,
        'parent_validation_sha256':sha(OUT/'parent_validation.json'),
        'manifest_sha256':{s:sha(ROOT/f'data/benchmarks_v12/{s}/manifest.json') for s in ('train','dev')},
        'rationale':'Existing uniform shared Replay has0.11updates per inserted vessel row (about28sampled rows per insertion). Test whether extra standard SAC reuse improves physical task learning; this is not a claim that the existing ratio is a software bug.',
        'arms':{'original_half_update':{'new_World_steps':BUDGET,'new_RL_updates':15000},
                'two_updates_per_world':{'new_World_steps':BUDGET,'new_RL_updates':60000}},
        'scientific_change':'Fourfold complete SAC update budget:0.5 ->2optimizer updates per actual World step; Actor, critics, entropy temperatures and target updates all follow the unchanged original update function.',
        'unchanged':['uniform full256 Replay sampling','original full67-value physical observations','full512 networks','original reward','frozen train/dev scenarios','target agility1','natural deadlines','0.5s safety','all learning rates/discount/tau/entropy targets'],
        'initial_state':'Exact same600k full Actor/critic/target/optimizers/Replay/PyTorch RNG and episode RNG. Fresh physical worlds in both arms, because live worker states were not stored; no claim of uninterrupted exact trajectory continuation.',
        'new_replay_rng_seed':197,'BC_updates':0,'teacher_or_Boids_calls':0,
        'validation_local_steps':[0,10000,20000,30000],'screen_steps':[20000,30000],
        'screen':{'safe_min_per100':5,'safe_improvement_over_control_min':5,'collisions_max_per100':20,
                  'additional_collisions_vs_control_max':3,'distinct_success_scene_seeds_min':3},
        'conditional_queue':'Start only after the positive-thrust pilot naturally completes and its registered screen fails. If that pilot passes, record NOT_RUN and leave algorithm selection to subsequent review.',
        'dependency_protocol_sha256':'8ffb6f173959ae34262e20092f6f13adbf07d381c689b720a197e1d64c151845',
        'CPU_affinity':[196,203],'resource_limit_cores':18,'minimum_RAM_GiB':4,
        'formal_release_eligible':False,'automatic_adoption':False,'automatic_extension':False})
    print(json.dumps({'prepared':True,'protocol_sha256':sha(OUT/'protocol.json'),'World_steps':0,'updates':0}))
def verify():
    p=json.loads((OUT/'protocol.json').read_text())
    assert sha(__file__)==p['harness_sha256'] and sha(PARENT)==p['parent_sha256']
    assert sha(OUT/'support.py')==p['support_sha256']
    assert sha(OUT/'parent_validation.json')==p['parent_validation_sha256']
    for key,value in p['source_sha256'].items():assert sha(OUT/'code'/key)==value,key
    for split,value in p['manifest_sha256'].items():assert sha(ROOT/f'data/benchmarks_v12/{split}/manifest.json')==value
    return p
def support():
    spec=importlib.util.spec_from_file_location('replay_pair_support',OUT/'support.py');module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module);module.OUT=OUT
    return module
def run_arm(arm,parent,p,h):
    import numpy as np,torch
    from control.sac import SharedSAC
    from control.train import Replay,validate
    from control.collectors import ProcessCollector
    out=OUT/arm;out.mkdir();(out/'raw').mkdir()
    cfg=copy.deepcopy(parent['config']);cfg.update(workers=2,worlds=2,threads=2,validation_workers=2,
        train_library=str(ROOT/'data/benchmarks_v12/train'),dev_library=str(ROOT/'data/benchmarks_v12/dev'))
    assert cfg['policy_mode']=='sac' and cfg['imitation_steps']==cfg['imitation_updates']==0
    sac=SharedSAC(cfg);sac.restore(copy.deepcopy(parent['training']))
    replay=Replay(cfg['capacity'],67);replay.restore(parent['replay'])
    scene_rng=np.random.default_rng();scene_rng.bit_generator.state=copy.deepcopy(parent['numpy_rng'])
    replay_rng=np.random.default_rng(197);torch.set_rng_state(parent['torch_cpu_rng'].clone())
    identity={'learner':h.digest(sac.training_state()),'Replay':h.digest(replay.state_dict()),
        'episode_rng':h.digest(scene_rng.bit_generator.state),'torch_rng':h.digest(torch.get_rng_state())}
    assert identity['learner']==h.digest(parent['training'])
    write(out/'initial_identity.json',identity)
    local=updates=chunk=0;raw=[];started=time.monotonic()
    def measure():
        row=validate(sac.actor,cfg,START+local);row.update(local_step=local,new_RL_updates=updates,BC_updates=0,arm=arm)
        with (out/'validation.jsonl').open('a') as f:emit(f,row)
        with (out/f'actor_{local:06d}.pt').open('xb') as f:torch.save({'format':FORMAT,'actor':sac.actor.state_dict(),
            'actor_config':sac.actor.distribution_config(),'local_step':local,'new_RL_updates':updates,
            'parent_sha256':p['parent_sha256'],'formal_release_eligible':False},f)
        return row
    with (out/'training.jsonl').open('x',buffering=1) as log:
        h.guard(log,'initial_validation',[196,203]);initial=measure();ref=json.loads((OUT/'parent_validation.json').read_text())
        key=lambda r:(r['n_usv'],r['scenario_seed'],r['scenario_sha256'],r['reason'],r['elapsed_s'])
        assert sorted(map(key,initial['records']))==sorted(map(key,ref['records'])), 'Initial actual outcomes differ from exact parent'
        with ProcessCollector(cfg,scene_rng,sac.actor,parent['episodes_started']) as collector:
            while local<BUDGET:
                if local%1000==0:h.guard(log,f'{arm}:{local}',[196,203])
                transitions=collector.batch(START+local,BUDGET-local)
                for worker,row in enumerate(transitions):
                    count=len(row['state']);local+=1
                    t={'state':row['state'].copy(),'action':row['joint'].copy(),'reward':np.asarray(row['rewards'],np.float32).reshape(count,1),
                        'successor':row['successor'].copy(),'terminal':np.full((count,1),float(row['terminal']),np.float32),
                        'worker_index':worker,'absolute_step':START+local}
                    assert all(np.isfinite(t[k]).all() for k in h.KEYS)
                    raw.append(t);replay.add(t['state'],t['action'],t['reward'][:,0],t['successor'],row['terminal'])
                    if row['terminal']:emit(log,{**row['record'],'local_step':local})
                    repeats=(int(local%2==0) if arm=='original_half_update' else 2)
                    for _ in range(repeats):
                        losses=sac.update(replay.sample(256,replay_rng,sac.device));updates+=1
                        assert all(math.isfinite(x) for x in losses.values())
                if local%1000==0:emit(log,{'event':'progress','local_step':local,'new_RL_updates':updates,'wall_seconds':time.monotonic()-started,**losses})
                if local%2000==0:h.raw_save(out/'raw',chunk,raw);raw=[];chunk+=1
                if local%10000==0:
                    measured=measure();emit(log,{'event':'validation','local_step':local,'safe':measured['successes'],'collisions':measured['collisions']})
            for row in collector.unfinished_records(START+local):emit(log,{**row,'local_step':local,'administrative_censor_not_terminal':True})
    if raw:h.raw_save(out/'raw',chunk,raw)
    assert updates==p['arms'][arm]['new_RL_updates']
    with (out/'final_full.pt').open('xb') as f:torch.save({'format':FORMAT,'training':sac.training_state(),'replay':replay.state_dict(),
        'episode_rng':scene_rng.bit_generator.state,'replay_rng':replay_rng.bit_generator.state,'torch_rng':torch.get_rng_state(),
        'parent_sha256':p['parent_sha256'],'new_World_steps':local,'new_RL_updates':updates,'BC_updates':0,'formal_release_eligible':False},f)
    write(out/'summary.json',{'World_steps':local,'RL_updates':updates,'BC_updates':0,'full_checkpoint_sha256':sha(out/'final_full.pt')})
def run_when_ready():
    p=verify();os.sched_setaffinity(0,{196,203})
    write(OUT/'queue_receipt.json',{'at_utc':now(),'pid':os.getpid(),'pgid':os.getpgrp(),'protocol_sha256':sha(OUT/'protocol.json')})
    while not (DEPENDENCY/'comparison.json').is_file():
        if (DEPENDENCY/'interrupted.json').exists():raise RuntimeError('Dependency interrupted; no automatic substitution')
        time.sleep(30)
    assert sha(DEPENDENCY/'protocol.json')==p['dependency_protocol_sha256']
    comparison=json.loads((DEPENDENCY/'comparison.json').read_text())
    assert comparison['protocol_sha256']==p['dependency_protocol_sha256']
    if comparison['diagnostic_screen_met']:
        write(OUT/'not_run.json',{'at_utc':now(),'reason':'Positive-thrust pilot passed; await independent main-training choice','World_steps':0});return
    os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    h=support()
    with (OUT/'resource_admission.jsonl').open('a',buffering=1) as log:admission=h.guard(log,'before_learner_allocation',[196,203])
    sys.path.insert(0,str(OUT/'code'));import torch
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    parent=torch.load(PARENT,map_location='cpu',weights_only=True)
    assert parent['step']==START and parent['training']['updates']==298001 and parent['imitation_updates']==parent['imitation_env_steps']==0
    assert all(p['source_sha256'][k]==v for k,v in parent['config']['training_source_sha256'].items())
    write(OUT/'launch_receipt.json',{'at_utc':now(),'pid':os.getpid(),'cpus':[196,203],'resources':admission,'parent_sha256':sha(PARENT)})
    for arm in ARMS:run_arm(arm,parent,p,h)
    assert json.loads((OUT/ARMS[0]/'initial_identity.json').read_text())==json.loads((OUT/ARMS[1]/'initial_identity.json').read_text())
    points=[];by={arm:{r['local_step']:r for r in (json.loads(x) for x in (OUT/arm/'validation.jsonl').read_text().splitlines())} for arm in ARMS}
    for step in (10000,20000,30000):
        a,b=(by[arm][step] for arm in ARMS);seeds={r['scenario_seed'] for r in b['records'] if r['reason']=='safe_success'}
        passed=b['successes']>=5 and b['successes']>=a['successes']+5 and b['collisions']<=20 and b['collisions']<=a['collisions']+3 and len(seeds)>=3
        points.append({'local_step':step,'control_safe':a['successes'],'control_collisions':a['collisions'],
            'higher_reuse_safe':b['successes'],'higher_reuse_collisions':b['collisions'],'distinct_safe_scenes':len(seeds),'screen_passed':passed})
    verify();write(OUT/'comparison.json',{'at_utc':now(),'points':points,'diagnostic_screen_met':all(r['screen_passed'] for r in points[-2:]),
        'protocol_sha256':sha(OUT/'protocol.json'),'formal_release_eligible':False,'automatic_adoption':False,'convergence_claim':False})
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','run_when_ready']);args=parser.parse_args()
    try:{'prepare':prepare,'run_when_ready':run_when_ready}[args.command]()
    except BaseException:
        if (OUT/'protocol.json').exists() and not (OUT/'interrupted.json').exists():write(OUT/'interrupted.json',{'at_utc':now(),'error':traceback.format_exc()})
        raise
