"""Bounded paired pure-SAC continuation: uniform FIFO vs own-success retention.

Preserves complete original Actor/Critic/SAC updates. Successful data come only
from this independently initialized pure policy's actual train World transitions.
There is no teacher regression, reward relabeling, or dev/eval Replay insertion.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,copy,hashlib,json,os,shutil,sys,time,traceback
ROOT=Path('/root/autodl-tmp/usv_foundation_v12')
OUT=ROOT/'results/v12/dev/own_success_replay_paired001'
SOURCE=ROOT/'results/v12/dev/scene_sampling_curriculum_pilot001'
PARENT=SOURCE/'retained_full/at_120000_full.pt'
PARENT_SHA='725001f97832634edf3c1da503d2fb447a790707c1eefa1e2e3fdbf196fe165f'
SUPPORT=ROOT/'results/v12/dev/pure_success_replay_reconstruction001'
START,BUDGET=120000,80000
ARMS=('uniform_fifo','own_success_mixture')
FORMAT='usv-private-own-success-replay-pair-v1'
KEYS=('state','action','reward','successor','terminal')
def now():return datetime.now(timezone.utc).isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
    with p.open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def emit(f,x):f.write(json.dumps(x,allow_nan=False)+'\n');f.flush()
def digest(value):
    import numpy as np,torch
    h=hashlib.sha256()
    def walk(v):
        if isinstance(v,torch.Tensor):walk(v.detach().cpu().numpy())
        elif isinstance(v,np.ndarray):h.update(str(v.dtype).encode());h.update(str(v.shape).encode());h.update(v.tobytes())
        elif isinstance(v,dict):
            for k in sorted(v,key=str):h.update(str(k).encode());walk(v[k])
        elif isinstance(v,(tuple,list)):
            for x in v:walk(x)
        else:h.update(repr(v).encode())
    walk(value);return h.hexdigest()
def resources():
    import psutil
    return {'memory_available':min(psutil.virtual_memory().available,
        int(Path('/sys/fs/cgroup/memory.max').read_text())-int(Path('/sys/fs/cgroup/memory.current').read_text())),
        'disk_free':shutil.disk_usage(OUT).free}
def used_cores():
    usage=lambda:int(dict(x.split() for x in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())['usage_usec'])
    u,t=usage(),time.monotonic();time.sleep(1)
    return (usage()-u)/1e6/(time.monotonic()-t)
def guard(f,stage,cpus):
    while True:
        row={**resources(),'other_idle_stage_cores':used_cores(),'stage':stage,'at_utc':now()}
        if row['memory_available']<4*2**30 or row['disk_free']<2**30:raise RuntimeError('Own paired study stopped for resource pressure')
        if row['other_idle_stage_cores']+len(cpus)<=18:return row
        emit(f,{'event':'resource_pause',**row});time.sleep(15)
def prepare():
    if {p.name for p in OUT.iterdir()}!={'harness.py'}:raise FileExistsError('Fresh directory required')
    assert sha(PARENT)==PARENT_SHA
    code=OUT/'code';code.mkdir();sources={}
    for folder in ('env','control','scheduling','data'):
        (code/folder).mkdir()
        for p in sorted((SOURCE/'code'/folder).glob('*.py')):
            rel=p.relative_to(SOURCE/'code');shutil.copyfile(p,code/rel);sources[rel.as_posix()]=sha(p)
    rows=[json.loads(x) for x in (SOURCE/'run/validation.jsonl').read_text().splitlines() if x]
    ref=next(r for r in rows if r['step']==START)
    write(OUT/'parent_validation.json',ref)
    bank=SUPPORT/'actual_transitions_120000.npz';shutil.copyfile(bank,OUT/'initial_own_success.npz')
    shutil.copyfile(SUPPORT/'detail_120000.json',OUT/'initial_success_provenance.json')
    protocol={'schema':'usv-own-success-replay-paired-v1','at_utc':now(),'harness_sha256':sha(__file__),
        'parent':str(PARENT),'parent_sha256':PARENT_SHA,'parent_actual_step':START,
        'parent_source_study_protocol_sha256':sha(SOURCE/'protocol.json'),
        'initial_success_sha256':sha(OUT/'initial_own_success.npz'),
        'initial_success_provenance_sha256':sha(OUT/'initial_success_provenance.json'),
        'parent_validation_sha256':sha(OUT/'parent_validation.json'),'source_sha256':sources,
        'manifest_sha256':{s:sha(ROOT/f'data/benchmarks_v12/{s}/manifest.json') for s in ('train','dev')},
        'arms':list(ARMS),'new_World_steps_per_arm':BUDGET,'new_RL_updates_per_arm':40000,'BC_updates':0,
        'sampling':'uniform256 FIFO versus224 uniform FIFO+32 uniform own-success rows; both retain at most100 actual successful episode chunks',
        'initial_success':'486 actual transitions from one three-vessel L_agi=1 train completion; no40k/easier-curriculum data bank',
        'rng':'parent physical-episode NumPy RNG and PyTorch RNG restored in both arms; a new separate Replay RNG seed197 is common to both arms',
        'reset':'parent Replay/optimizer retained; fresh physical episodes in both arms, not a bit-exact continuation of unsaved live workers',
        'curriculum':'absolute120k..200k, uniform all400 frozen single train scenes, L_agi1; natural terminals and deadlines',
        'unchanged':['dynamics','targets','safety','reward','observation','network architecture','optimizer settings','SAC gradient objective'],
        'bias_disclosure':'mixture deliberately changes the state-action training sampling distribution; no importance-correction or unbiased-uniform-objective claim',
        'validation_steps':[0,20000,40000,60000,80000],'validation':'100fixed dev cases,25per size, every listed point and every arm',
        'screen':{'steps':[60000,80000],'safe_min':10,'collisions_max':20,'unique_safe_scene_seeds_min':3,
            'additional_safe_vs_uniform_min':5,'additional_collisions_vs_uniform_max':3},
        'format':FORMAT,'formal_evaluation':False,'automatic_adoption':False,'automatic_extension':False,'plateau_claim':False,
        'cpus':3,'minimum_memory_bytes':4*2**30,'maximum_total_quota_cores':18}
    write(OUT/'protocol.json',protocol)
    print(json.dumps({'prepared':True,'protocol_sha256':sha(OUT/'protocol.json'),'new_World_steps':0,'new_RL_updates':0}))
def verify():
    p=json.loads((OUT/'protocol.json').read_text());assert sha(__file__)==p['harness_sha256']
    assert sha(PARENT)==p['parent_sha256']
    assert all(sha(OUT/'code'/k)==v for k,v in p['source_sha256'].items())
    assert sha(OUT/'initial_own_success.npz')==p['initial_success_sha256']
    assert sha(OUT/'initial_success_provenance.json')==p['initial_success_provenance_sha256']
    for split,h in p['manifest_sha256'].items():assert sha(ROOT/f'data/benchmarks_v12/{split}/manifest.json')==h
    return p
class SuccessBank:
    def __init__(self):
        import numpy as np
        z=np.load(OUT/'initial_own_success.npz',allow_pickle=False)
        first={k:z[k].copy() for k in KEYS}
        assert len(first['state'])==486 and first['state'].shape[1]==67
        assert int(first['terminal'].sum())==3 and np.all(first['action'][:,2]==1)
        self.chunks=[first];self.cache=None;self.real_new_episodes=0
    def add(self,transitions):
        import numpy as np
        chunk={k:np.concatenate([t[k] for t in transitions],axis=0) for k in KEYS}
        self.chunks.append(chunk);self.chunks=self.chunks[-100:];self.cache=None;self.real_new_episodes+=1
    def arrays(self):
        import numpy as np
        if self.cache is None:self.cache={k:np.concatenate([t[k] for t in self.chunks]) for k in KEYS}
        return self.cache
    def sample(self,count,rng,device):
        import torch
        a=self.arrays();ids=rng.integers(0,len(a['state']),size=count)
        return tuple(torch.as_tensor(a[k][ids],device=device) for k in KEYS)
    def info(self):return {'stored_success_chunks':len(self.chunks),'stored_success_rows':sum(len(x['state']) for x in self.chunks),'new_successful_episodes':self.real_new_episodes}
def raw_save(directory,number,transitions):
    import numpy as np
    offsets=np.r_[0,np.cumsum([len(x['state']) for x in transitions])]
    arrays={k:np.concatenate([x[k] for x in transitions]) for k in KEYS}
    arrays.update(vessel_offsets=offsets,worker_index=np.array([x['worker_index'] for x in transitions]),
        absolute_step=np.array([x['absolute_step'] for x in transitions]))
    with (directory/f'raw_{number:03d}.npz').open('xb') as f:np.savez_compressed(f,**arrays)
def run_arm(arm,parent,cpus):
    import numpy as np,torch
    from control.sac import SharedSAC
    from control.train import Replay,validate
    from control.collectors import ProcessCollector
    out=OUT/arm;out.mkdir();(out/'raw').mkdir()
    cfg=copy.deepcopy(parent['config']);cfg.update(workers=2,worlds=2,threads=2,validation_workers=2,
        train_library=str(ROOT/'data/benchmarks_v12/train'),dev_library=str(ROOT/'data/benchmarks_v12/dev'))
    assert cfg['imitation_updates']==cfg['imitation_steps']==0 and cfg['policy_mode']=='sac'
    sac=SharedSAC(cfg);sac.restore(copy.deepcopy(parent['training']))
    assert digest(sac.training_state())==digest(parent['training'])
    replay=Replay(cfg['capacity'],67);replay.restore(parent['replay'])
    scene_rng=np.random.default_rng();scene_rng.bit_generator.state=copy.deepcopy(parent['numpy_rng'])
    replay_rng=np.random.default_rng(197)
    torch.set_rng_state(parent['torch_cpu_rng'].clone())
    bank=SuccessBank();pending={0:[],1:[]};raw=[];chunk=0;local=0;start=time.monotonic();new_updates=0;bank_draws=0
    write(out/'initial_identity.json',{'training_state_sha256':digest(sac.training_state()),'Replay_sha256':digest(replay.state_dict()),
        'scene_rng_sha256':digest(scene_rng.bit_generator.state),'replay_rng_sha256':digest(replay_rng.bit_generator.state),
        'torch_rng_sha256':digest(torch.get_rng_state()),'config':cfg,**bank.info()})
    def validate_at(step):
        measured=validate(sac.actor,cfg,START+step);measured.update(local_step=step,new_RL_updates=new_updates,BC_updates=0,arm=arm)
        with (out/'validation.jsonl').open('a') as f:emit(f,measured)
        payload={'format':FORMAT,'arm':arm,'formal_export_allowed':False,'actor':sac.actor.state_dict(),
            'actor_config':sac.actor.distribution_config(),'absolute_step':START+step,'local_step':step,
            'parent_sha256':PARENT_SHA,'RL_updates':sac.updates,'new_RL_updates':new_updates,'BC_updates':0,
            'protocol_sha256':sha(OUT/'protocol.json')}
        with (out/f'actor_{step:06d}.pt').open('xb') as f:torch.save(payload,f)
        return measured
    with (out/'training.jsonl').open('x',buffering=1) as log:
        guard(log,'initial_validation',cpus)
        initial=validate_at(0);ref=json.loads((OUT/'parent_validation.json').read_text())
        key=lambda x:(x['n_usv'],x['scenario_seed'],x['scenario_sha256'],x['reason'],x['elapsed_s'])
        if sorted(map(key,initial['records']))!=sorted(map(key,ref['records'])):raise ValueError('Parent initial physical outcomes changed')
        emit(log,{'event':'initial_validation','safe':initial['successes'],'collisions':initial['collisions']})
        with ProcessCollector(cfg,scene_rng,sac.actor,parent['episodes_started']) as collector:
            while local<BUDGET:
                if local%1000==0:resource_row=guard(log,f'{arm}:{local}',cpus)
                transitions=collector.batch(START+local,BUDGET-local)
                for worker,row in enumerate(transitions):
                    count=len(row['state']);local+=1
                    if row['terminal'] and row['record']['reason'] not in ('safe_success','timeout','intra_collision','inter_collision','target_collision'):
                        raise ValueError('Nonphysical administrative terminal found')
                    t={'state':row['state'].copy(),'action':row['joint'].copy(),'reward':np.asarray(row['rewards'],dtype=np.float32).reshape(count,1).copy(),
                        'successor':row['successor'].copy(),'terminal':np.full((count,1),float(row['terminal']),np.float32),
                        'worker_index':worker,'absolute_step':START+local}
                    if not all(np.isfinite(t[k]).all() for k in KEYS):raise ValueError('Nonfinite actual transition')
                    pending[worker].append(t);raw.append(t)
                    replay.add(t['state'],t['action'],t['reward'][:,0],t['successor'],row['terminal'])
                    if row['terminal']:
                        if row['record']['reason']=='safe_success':bank.add(pending[worker])
                        pending[worker]=[];emit(log,{**row['record'],'local_step':local,'arm':arm})
                    if local%2==0:
                        fifo_count=256 if arm=='uniform_fifo' else 224
                        batch=replay.sample(fifo_count,replay_rng,sac.device)
                        if arm=='own_success_mixture':
                            extra=bank.sample(32,replay_rng,sac.device);batch=tuple(torch.cat((x,y)) for x,y in zip(batch,extra));bank_draws+=32
                        losses=sac.update(batch);new_updates+=1
                        if not all(np.isfinite(v) for v in losses.values()):raise ValueError('Nonfinite SAC update')
                if local%1000==0:
                    emit(log,{'event':'progress','local_step':local,'absolute_step':START+local,'new_RL_updates':new_updates,
                        'RL_updates':sac.updates,'bank_draws':bank_draws,'wall_seconds':time.monotonic()-start,'resources':resource_row,
                        **bank.info(),**losses})
                if local%2000==0:
                    raw_save(out/'raw',chunk,raw);raw=[];chunk+=1
                if local%20000==0:
                    measured=validate_at(local)
                    emit(log,{'event':'validation','local_step':local,'successes':measured['successes'],
                        'collisions':measured['collisions'],'timeouts':measured['timeouts']})
            for row in collector.unfinished_records(START+local):emit(log,{**row,'local_step':local,'administrative_censor_not_terminal':True})
    if raw:raw_save(out/'raw',chunk,raw)
    assert local==BUDGET and new_updates==40000
    with (out/'final_full.pt').open('xb') as f:
        torch.save({'format':FORMAT,'formal_export_allowed':False,'training':sac.training_state(),'replay':replay.state_dict(),
            'bank':[{k:torch.from_numpy(v) for k,v in c.items()} for c in bank.chunks],
            'scene_rng':scene_rng.bit_generator.state,'replay_rng':replay_rng.bit_generator.state,'torch_rng':torch.get_rng_state(),
            'local_step':local,'parent_sha256':PARENT_SHA,'new_RL_updates':new_updates,'BC_updates':0},f)
    write(out/'summary.json',{'arm':arm,'local_step':local,'new_RL_updates':new_updates,'BC_updates':0,'bank_draws':bank_draws,
        'full_checkpoint_sha256':sha(out/'final_full.pt'),'wall_seconds':time.monotonic()-start,**bank.info()})
def compare():
    p=verify();by={arm:{r['local_step']:r for r in (json.loads(x) for x in (OUT/arm/'validation.jsonl').read_text().splitlines())} for arm in ARMS}
    points=[]
    for step in (20000,40000,60000,80000):
        a,b=(by[arm][step] for arm in ARMS);seeds={r['scenario_seed'] for r in b['records'] if r['reason']=='safe_success'}
        points.append({'local_step':step,'uniform_safe':a['successes'],'uniform_collision':a['collisions'],
            'bank_safe':b['successes'],'bank_collision':b['collisions'],'safe_scene_seeds':len(seeds),
            'screen_passed':b['successes']>=10 and b['collisions']<=20 and len(seeds)>=3 and b['successes']>=a['successes']+5 and b['collisions']<=a['collisions']+3})
    write(OUT/'comparison.json',{'points':points,'diagnostic_screen_met':all(r['screen_passed'] for r in points if r['local_step'] in (60000,80000)),
        'automatic_adoption':False,'convergence_claim':False,'formal_evaluation':False,'protocol_sha256':sha(OUT/'protocol.json')})
    write(OUT/'ARTIFACTS_SHA256.json',{p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file() and '__pycache__' not in p.parts})
def run(cpus):
    p=verify();assert len(cpus)==3 and set(cpus)<=os.sched_getaffinity(0)
    row={**resources(),'used_cores':used_cores(),'cpus':cpus}
    row['admitted']=row['memory_available']>=4*2**30 and row['disk_free']>=2*2**30 and row['used_cores']+3<=18
    write(OUT/'admission.json',row)
    if not row['admitted']:raise RuntimeError('Resource admission failed')
    os.sched_setaffinity(0,set(cpus));os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    sys.path.insert(0,str(OUT/'code'));import torch
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    parent=torch.load(PARENT,map_location='cpu',weights_only=True)
    assert parent['step']==START and parent['training']['updates']==58001 and parent['checkpoint_kind']=='full_training_state'
    assert parent['imitation_updates']==parent['imitation_env_steps']==0
    assert all(p['source_sha256'][k]==v for k,v in parent['config']['training_source_sha256'].items())
    write(OUT/'launch_receipt.json',{'pid':os.getpid(),'cpus':cpus,'at_utc':now(),'protocol_sha256':sha(OUT/'protocol.json')})
    for arm in ARMS:run_arm(arm,parent,cpus)
    compare()
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('prepare','run'));parser.add_argument('--cpus',type=int,nargs=3)
    args=parser.parse_args()
    try:prepare() if args.command=='prepare' else run(args.cpus)
    except BaseException:
        if (OUT/'protocol.json').exists() and not (OUT/'interrupted.json').exists():write(OUT/'interrupted.json',{'at_utc':now(),'error':traceback.format_exc()})
        raise
