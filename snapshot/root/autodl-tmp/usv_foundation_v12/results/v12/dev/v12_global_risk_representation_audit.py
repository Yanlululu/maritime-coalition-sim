"""Current-observation CV cues on the full original single-target Replay; no rollout."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, importlib.util, json, os, sys
ROOT=Path('/root/autodl-tmp/usv_foundation_v12')
OUT=ROOT/'results/v12/dev/global_risk_representation_audit001'
PARENT=ROOT/'results/v12/main_training_attempt002/sac_seed_41/lower.pt'
FIT=ROOT/'results/v12/dev/reuse_terminal_fit_audit001/predictions.npz'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
    with p.open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
OUT.mkdir(exist_ok=False)
os.sched_setaffinity(0,{193})
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
spec=importlib.util.spec_from_file_location('global_risk_support',ROOT/'results/v12/dev/uniform_reuse_pair001/support.py')
support=importlib.util.module_from_spec(spec);spec.loader.exec_module(support);support.OUT=OUT
write(OUT/'protocol.json',dict(at_utc=datetime.now(timezone.utc).isoformat(),harness_sha256=sha(__file__),
    parent_sha256=sha(PARENT),terminal_fit_sha256=sha(FIT),horizon_s=.2,threshold_m=5.5,
    population='Every retained vessel row in the original600k pure-SAC41 Replay; no outcome-dependent sampling.',
    hypothesis='Current coalition geometry may encode shared collision risk more directly than own-nearest context. Existing MOE already receives neighbor positions/velocities; this is a representation/credit hypothesis, not missing physical information proof.',
    methods=['own nearest observed hull/target CV cue','own all-coalition hull/target CV cue','all coalition hull-pair and target-pair CV cue'],
    labels='Recorded terminal=True and reward<-30 is a collision-sized terminal-penalty proxy; no reconstructed episode label.',
    limitations='Correlated training Replay, rare-event prevalence and clipped observations; not held-out risk calibration, causal attribution or a learned-model claim.',World_steps=0,optimizer_updates=0))
with (OUT/'resource_checks.jsonl').open('x') as f:support.guard(f,'before_read_only_replay_geometry',[193])
import numpy as np,torch
torch.set_num_threads(1);torch.set_num_interop_threads(1)
parent=torch.load(PARENT,map_location='cpu',weights_only=True,mmap=True)
assert parent['step']==600000 and parent['config']['policy_mode']=='sac'
replay=parent['replay'];n=replay['size'];state=np.asarray(replay['state'])[:n]
terminal=np.asarray(replay['terminal'])[:n,0].astype(bool)
collision=terminal&(np.asarray(replay['reward'])[:n,0]<-30)
outputs={key:np.empty(n,dtype=float) for key in ('own_nearest_cv','own_all_cv','global_cv')}
clipped=np.any(np.abs(state)>=7.999999,axis=1)
def cv(p,v):
    t=np.clip(-np.sum(p*v,axis=-1)/np.maximum(np.sum(v*v,axis=-1),1e-12),0,.2)
    return np.linalg.norm(p+t[...,None]*v,axis=-1)
for start in range(0,n,4096):
    stop=min(n,start+4096);s=state[start:stop];b=len(s)
    outputs['own_nearest_cv'][start:stop]=np.minimum(cv(16*s[:,19:21],3*s[:,21:23]),cv(16*s[:,23:25],3*s[:,25:27]))
    neighbors=s[:,27:62].reshape(-1,5,7);valid=np.column_stack((np.ones(b,bool),s[:,62:67].astype(bool)))
    pos=np.concatenate((np.zeros((b,1,2)),16*neighbors[:,:,:2]),axis=1)
    vel=np.concatenate((np.zeros((b,1,2)),3*neighbors[:,:,2:4]),axis=1)
    hull=cv(pos[:,:,None]-pos[:,None,:],vel[:,:,None]-vel[:,None,:])
    allowed=valid[:,:,None]&valid[:,None,:]&~np.eye(6,dtype=bool)[None]
    hull=np.where(allowed,hull,np.inf)
    target=cv(16*s[:,None,:2]-pos,3*s[:,None,2:4]-vel)
    target=np.where(valid,target,np.inf)
    outputs['own_all_cv'][start:stop]=np.minimum(hull[:,0,:].min(axis=1),target[:,0])
    outputs['global_cv'][start:stop]=np.minimum(hull.min(axis=(1,2)),target.min(axis=1))
assert all(np.isfinite(v).all() for v in outputs.values())
summary=[]
for selection,mask in (('all',np.ones(n,bool)),('no_observation_clip',~clipped)):
    for name,d in outputs.items():
        flagged=(d<=5.5)&mask;positives=collision&mask;hit=int((flagged&collision).sum())
        summary.append(dict(population=selection,cue=name,vessel_rows=int(mask.sum()),
            collision_penalty_rows=int(positives.sum()),flagged_rows=int(flagged.sum()),collision_penalty_flagged=hit,
            descriptive_recall=hit/int(positives.sum()) if positives.any() else None,
            descriptive_precision=hit/int(flagged.sum()) if flagged.any() else None))
groups=[]
with np.load(FIT,allow_pickle=False) as old:
    ids=old['Replay_index'];reward=old['reward']
    assert np.array_equal(state[ids],old['state'])
    masks={'own_risk_collision':collision[ids]&(outputs['own_nearest_cv'][ids]<=5.5),
        'global_only_risk_collision':collision[ids]&(outputs['own_nearest_cv'][ids]>5.5)&(outputs['global_cv'][ids]<=5.5),
        'no_global_CV_cue_collision':collision[ids]&(outputs['global_cv'][ids]>5.5)}
    for label,mask in masks.items():
        row=dict(stratum=label,vessel_rows=int(mask.sum()),errors={})
        for arm in ('parent','original_half_update','two_updates_per_world'):
            error=old[arm+'_Q'][mask]-reward[mask]
            row['errors'][arm]=dict(mean=float(error.mean()),RMSE=float(np.sqrt(np.mean(error**2)))) if len(error) else None
        groups.append(row)
with (OUT/'derived_cues.npz').open('xb') as f:np.savez_compressed(f,**outputs,terminal=terminal,collision_penalty_proxy=collision,observation_clipped=clipped)
write(OUT/'summary.json',dict(at_utc=datetime.now(timezone.utc).isoformat(),protocol_sha256=sha(OUT/'protocol.json'),
    records=summary,terminal_error_strata=groups,clipped_vessel_rows=int(clipped.sum()),
    derived_sha256=sha(OUT/'derived_cues.npz'),World_steps=0,optimizer_updates=0,formal_evaluation=False,
    interpretation='These cues use current observed position/velocity and only0.2s CV extrapolation. A better descriptive cue does not prove a policy will learn or justify oracle/safety-planning changes. No observation or main-training source was changed.'))
print(json.dumps(dict(records=summary,terminal_error_strata=groups,clipped_vessel_rows=int(clipped.sum()),summary_sha256=sha(OUT/'summary.json'))))
