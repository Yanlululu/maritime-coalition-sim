"""144 real frozen-train episodes, two exploration laws, no learning."""
from pathlib import Path
from datetime import datetime,timezone
from collections import Counter
import hashlib,json,math,os,sys,time
ROOT=Path('/root/autodl-tmp/usv_foundation_v12')
PILOT=ROOT/'results/v12/dev/scene_sampling_curriculum_pilot001'
OUT=ROOT/'results/v12/dev/sac40k_persistent_exploration_probe001'
CHECKPOINT=PILOT/'retained_full/at_040000_full.pt'
CHECKSUM='0305bc3bc8b883377bddb59fb5a5472abd5b101bf4895f2c7aaa1ef25663bdf4'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def write(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')

def main():
    OUT.mkdir(exist_ok=False)
    pool=json.loads((PILOT/'train_pools.json').read_text())[0]['source_entries']
    if len(pool)!=24 or sha(CHECKPOINT)!=CHECKSUM:raise ValueError('Wrong fixed source set or parent')
    protocol={'schema':'pure-sac-temporal-exploration-mechanism-v1','created_at_utc':datetime.now(timezone.utc).isoformat(),
        'checkpoint_sha256':CHECKSUM,'actual_checkpoint_step':40000,'controller_training_seeds':1,
        'cases':pool,'exploration_seeds':[197,389,587],'arms':{'iid':1,'persistent_4s':20},
        'total_physical_episodes':144,'RL_updates':0,'BC_updates':0,'L_agi':1.0,
        'selection':'all24predeclared stage0frozen-train cases; no outcome filtering',
        'execution':'full pure67MOE/Decision; action=tanh(mean+exp(log_std)*epsilon); epsilon reused per member for20control calls only in persistent arm',
        'screen':{'minimum_additional_safe_episodes':2,'minimum_additional_any_hold_episodes':3,'maximum_additional_collisions':2},
        'natural_deadlines':True,'physical_or_safety_changes':False,'formal_evaluation':False,
        'no_automatic_adoption':True,'harness_sha256':sha(Path(__file__))}
    write(OUT/'protocol.json',protocol)
    import psutil
    cg=Path('/sys/fs/cgroup');usage=lambda:int(dict(x.split() for x in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])
    u,t=usage(),time.monotonic();busy=psutil.cpu_percent(interval=3,percpu=True);used=(usage()-u)/1e6/(time.monotonic()-t)
    cpu=min((i for i in os.sched_getaffinity(0) if i>=192 and i not in (193,195,199,201,202,206)),key=lambda i:busy[i])
    ram=min(psutil.virtual_memory().available,int((cg/'memory.max').read_text())-int((cg/'memory.current').read_text()))
    resource={'used_cores':used,'probe_cores':1,'cpu':cpu,'host_busy_percent':busy[cpu],'RAM_headroom':ram}
    resource['admitted']=used+1<=18 and ram>=4*2**30 and busy[cpu]<=50;write(OUT/'resources.json',resource)
    if not resource['admitted']:raise RuntimeError('Resource admission failed')
    os.sched_setaffinity(0,{cpu})
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
    sys.path.insert(0,str(PILOT/'code'))
    import numpy as np
    import torch
    from torch.nn import functional as F
    from control.sac import load_actor,pack_observation
    from control.features import observe
    from env.world import World
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    actor=load_actor(CHECKPOINT)
    if actor.policy_mode!='sac' or actor.observation_dim!=67:raise ValueError('Require independent pure SAC')
    weights_before={k:hashlib.sha256(v.numpy().tobytes()).hexdigest() for k,v in actor.state_dict().items()}
    source={p.relative_to(PILOT/'code').as_posix():sha(p) for folder in ('env','control') for p in (PILOT/'code'/folder).glob('*.py')}
    write(OUT/'source_sha256.json',source)
    records=[];first_actions={};started=time.monotonic()
    for arm,reuse in protocol['arms'].items():
        for entry in pool:
            source_path=ROOT/'data/benchmarks_v12/train'/entry['path']
            if sha(source_path)!=entry['sha256']:raise ValueError('Frozen train scene changed')
            scene=json.loads(source_path.read_text())
            for noise_seed in protocol['exploration_seeds']:
                world=World(scene)  # source L_agi1 and unmodified natural deadline
                if world.config['L_agi']!=1.0:raise ValueError('Expected original task strength')
                key=(scene['id'],noise_seed)
                prng=np.random.default_rng(np.random.SeedSequence([noise_seed,scene['seed']]))
                epsilon=prng.standard_normal((int(math.ceil(world.horizon/world.dt_control))+2,world.n_usv,2)).astype(np.float32)
                frames=[];actions=[];used_noise=[];returns=0.;k=0;valid_seconds=hold_seconds=0.;max_hold=0.
                def frame():return [world.time,world.state.copy(),world.target_pos.copy(),world.target_vel.copy(),world.hold.copy(),world.valid_counts.copy(),world.gaps.copy()]
                frames.append(frame())
                with torch.inference_mode():
                    while not world.done:
                        packed=torch.as_tensor(pack_observation(observe(world,mode='sac')))
                        hidden=F.leaky_relu(actor.hidden1(actor.observation(packed)));hidden=F.leaky_relu(actor.hidden2(hidden))
                        mean=actor.mean(hidden);std=actor.log_std(hidden).clamp(-20,2).exp()
                        reference,_=actor(packed,deterministic=True,with_logprob=False)
                        if not torch.equal(mean.tanh(),reference[:,:2]):raise ValueError('Decision computation differs from the full pure Actor')
                        index=k-k%reuse;noise=epsilon[index]
                        action=(mean+std*torch.as_tensor(noise)).tanh().cpu().numpy()
                        if k==0:
                            if arm=='iid':first_actions[key]=action.copy()
                            elif not np.array_equal(action,first_actions[key]):raise ValueError('Paired first physical actions differ')
                        before=world.time;reward=world.step(action);elapsed=world.time-before
                        valid_seconds+=elapsed*bool(world.valid_counts[0]>=3);hold_seconds+=elapsed*bool(world.hold[0]>0)
                        max_hold=max(max_hold,float(world.hold[0]));returns+=float(np.mean(reward));k+=1
                        frames.append(frame());actions.append(action.copy());used_noise.append(noise.copy())
                if world.reason=='safe_success' and world.time<=world.T_hold:raise ValueError('Skipped hold duration')
                stem=f"{arm}_{scene['n_usv']}_{scene['seed']}_{noise_seed}"
                with (OUT/(stem+'.npz')).open('xb') as f:
                    np.savez_compressed(f,**{name:np.asarray([r[i] for r in frames]) for i,name in enumerate(('time','hulls','targets','target_vel','hold','valid','gap'))},
                        action=np.asarray(actions),standardized_noise=np.asarray(used_noise),hold_reset_counts=world.hold_resets.copy())
                record={'arm':arm,'noise_seed':noise_seed,'scene_id':scene['id'],'scene_sha256':entry['sha256'],
                    'reason':world.reason,'safe_success':world.reason=='safe_success','elapsed_s':world.time,'World_steps':k,
                    'any_hold':max_hold>0,'max_hold_s':max_hold,'valid3_control_sample_seconds':valid_seconds,
                    'positive_hold_control_sample_seconds':hold_seconds,'return':returns,'hold_resets':world.hold_resets.tolist(),
                    'terminal_collision':world.last_collision,'trajectory':stem+'.npz','checkpoint_sha256':CHECKSUM,
                    'formal_evaluation':False,'controller_training_seed':41,'observation_schema':actor.observation_schema}
                records.append(record);write(OUT/(stem+'.json'),record)
        write(OUT/(arm+'_summary.json'),{'episodes':72,'reasons':dict(Counter(r['reason'] for r in records if r['arm']==arm))})
    aggregate={}
    for arm in protocol['arms']:
        r=[v for v in records if v['arm']==arm]
        aggregate[arm]={'episodes':len(r),'safe_successes':sum(v['safe_success'] for v in r),
            'collisions':sum(v['reason'].endswith('collision') for v in r),'any_hold_episodes':sum(v['any_hold'] for v in r),
            'valid3_control_sample_seconds':sum(v['valid3_control_sample_seconds'] for v in r),
            'positive_hold_control_sample_seconds':sum(v['positive_hold_control_sample_seconds'] for v in r),
            'terminal_counts':dict(Counter(v['reason'] for v in r))}
    a,b=aggregate['iid'],aggregate['persistent_4s']
    checks={'additional_safe':b['safe_successes']>=a['safe_successes']+2,'additional_any_hold':b['any_hold_episodes']>=a['any_hold_episodes']+3,
        'collisions_within_tolerance':b['collisions']<=a['collisions']+2}
    weights_after={k:hashlib.sha256(v.numpy().tobytes()).hexdigest() for k,v in actor.state_dict().items()}
    if weights_before!=weights_after or sha(CHECKPOINT)!=CHECKSUM:raise ValueError('Read-only Actor/checkpoint changed')
    result={'complete':True,'episodes':len(records),'total_World_steps':sum(v['World_steps'] for v in records),
        'optimizer_updates':0,'checkpoint_unchanged':True,'arms':aggregate,'checks':checks,'diagnostic_screen_met':all(checks.values()),
        'wall_seconds':time.monotonic()-started,'formal_evaluation':False,'independent_policy_seeds':1,
        'limitations':['Three exploration seeds are not three independently trained controllers.',
            'Both behaviors use a single40k policy on its24stage0training scenes; this is a mechanism probe, not generalization evidence.',
            'Reusing standardized noise changes temporal dependence, not the stored Actor or deterministic evaluation policy.',
            'Valid/hold durations use control-endpoint sampling; physical confirmation and collision remain integration-level World decisions.']}
    write(OUT/'summary.json',result);(OUT/'analysis.py').write_bytes(Path(__file__).read_bytes())
    write(OUT/'ARTIFACTS_SHA256.json',{p.name:sha(p) for p in sorted(OUT.iterdir()) if p.is_file()})
    print(json.dumps(result,allow_nan=False))

if __name__=='__main__':main()
