"""Read-only behavior diagnosis on existing real physical Replay rows."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os,sys
ROOT=Path('/root/autodl-tmp/usv_foundation_v12')
OUT=ROOT/'results/v12/dev/pure_replay_behavior_audit001'
os.sched_setaffinity(0,{193});os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from control.sac import LowerPolicy
torch.set_num_threads(1)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
OUT.mkdir(exist_ok=False)
records=[];files={}
for seed in (41,73,109):
    path=ROOT/f'results/v12/main_training_attempt002/sac_seed_{seed}/lower.pt'
    files[str(path)]=sha(path)
    checkpoint=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    assert checkpoint['step']==600000 and checkpoint['imitation_updates']==0
    replay=checkpoint['replay'];size=replay['size']
    rng=np.random.default_rng(12603)
    ids=rng.choice(size,min(8192,size),replace=False)
    state=np.asarray(replay['state'])[ids].astype(np.float32)
    recorded=np.asarray(replay['action'])[ids]
    successor=np.asarray(replay['successor'])[ids]
    actor=LowerPolicy(**checkpoint['training']['actor_config'])
    actor.load_state_dict(checkpoint['training']['actor']);actor.eval()
    assert actor.policy_mode=='sac' and state.shape[1]==67
    policy=np.concatenate([actor.behavior(state[start:start+256],False) for start in range(0,len(state),256)])
    n=np.rint(6*state[:,16]).astype(int)
    range_m=16*state[:,9]
    valid=(range_m>=13)&(range_m<=19)
    far=(range_m>24)&(16*state[:,14]>8)&(16*state[:,15]>8)
    bearing=np.arctan2(state[:,1],state[:,0])
    force=750*policy[:,:2].sum(1)+500
    moment=1.25*750*(policy[:,0]-policy[:,1])
    def mean(x,mask):return float(np.mean(x[mask])) if np.any(mask) else None
    strata=[]
    for m in (3,4,5,6):
        mask=n==m;left=mask&far&(bearing>.3);right=mask&far&(bearing<-.3)
        strata.append({'size':m,'rows':int(mask.sum()),'far_rows':int((mask&far).sum()),
            'member_in_annulus_fraction':mean(valid,mask),'positive_team_hold_fraction':mean(state[:,12]>0,mask),
            'mean_valid_team_members':mean(6*state[:,11],mask),
            'mean_abs_radial_error_m':mean(np.abs(range_m-16),mask),
            'mean_body_surge_mps':mean(3*state[:,4],mask),'mean_abs_yaw_rate_rad_s':mean(np.abs(state[:,6]),mask),
            'actual_next_radial_error_improvement_m':mean(np.abs(range_m-16)-np.abs(16*successor[:,9]-16),mask),
            'deterministic_far_positive_total_thrust_fraction':mean(force>0,mask&far),
            'deterministic_far_mean_total_thrust_N':mean(force,mask&far),
            'far_left_target_samples':int(left.sum()),'far_right_target_samples':int(right.sum()),
            'positive_yaw_moment_when_far_target_left_fraction':mean(moment>0,left),
            'negative_yaw_moment_when_far_target_right_fraction':mean(moment<0,right)})
    records.append({'seed':seed,'step':checkpoint['step'],'SAC_updates':checkpoint['training']['updates'],
        'sampled_real_vessel_rows':len(ids),'Replay_rows':size,'sample_seed':12603,'strata':strata,
        'deterministic_action_mean':policy[:,:2].mean(0).tolist(),'deterministic_action_std':policy[:,:2].std(0).tolist(),
        'recorded_behavior_action_mean':recorded[:,:2].mean(0).tolist(),
        'deterministic_actuator_saturation_fraction':float(np.mean(np.abs(policy[:,:2])>.95))})
    assert files[str(path)]==sha(path)
    del checkpoint,replay,actor
result={'schema':'usv-pure-replay-behavior-audit-v1','at_utc':datetime.now(timezone.utc).isoformat(),
    'records':records,'source_files':files,'harness_sha256':sha(__file__),'World_steps':0,'optimizer_updates':0,
    'Boids_or_teacher_calls':0,'formal_evaluation':False,
    'limitations':'Cross-sectional actor/Replay diagnosis. Rows reflect each previous stochastic behavior distribution, not independent episodes or the state occupancy of deterministic evaluation. Turning toward a distant current target bearing is a descriptive sign statistic, not an optimal-action oracle or a causal diagnosis.'}
(OUT/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
print(json.dumps({'records':records,'summary_sha256':sha(OUT/'summary.json')}))
