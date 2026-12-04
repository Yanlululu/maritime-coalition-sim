"""Read-only test of a known physical-action equivalence in the fusion critic."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, os, sys
ROOT=Path('/root/autodl-tmp/usv_foundation_v12')
OUT=ROOT/'results/v12/dev/fusion_action_equivalence_audit001'
SOURCE=ROOT/'results/v12/dev/target_near_reward_pair002/parent.pt'
os.sched_setaffinity(0,{192})
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from control.sac import TwinCritic,EGO_DIM,BOIDS_END
torch.set_num_threads(1);torch.set_num_interop_threads(1)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
source_digest=sha(SOURCE)
assert source_digest=='b5c9ccfe1d9c8fc575822def5f270673247e6f62a33528430fc035a91686c88c'
OUT.mkdir(exist_ok=False)
protocol=dict(at_utc=datetime.now(timezone.utc).isoformat(),source=str(SOURCE),source_sha256=source_digest,
    harness_sha256=sha(__file__),sample_seed=126041,sampled_vessel_rows=1024,theta_grid=[.15,.3,.5,.7,.85],
    World_steps=0,optimizer_updates=0,
    invariance='For fixed observed state/Boids action b, equal e=(1-theta)*b+theta*a gives identical first physical commands. The SAC Q excludes the current-action entropy term, so its expected physical continuation value should be invariant to such feasible aliases. This audits learned approximation, not a change to execution or architecture.',
    limitations='Training Replay states and a single frozen400k critic. Counterfactual latent aliases can be off the observed latent-action distribution; a discrepancy alone does not establish actor exploitation or a causal reason for rollout failure.')
with (OUT/'protocol.json').open('x') as f:json.dump(protocol,f,indent=2);f.write('\n')
checkpoint=torch.load(SOURCE,map_location='cpu',weights_only=True,mmap=True)
assert checkpoint['step']==400000 and checkpoint['config']['policy_mode']=='fusion'
replay=checkpoint['replay'];rng=np.random.default_rng(protocol['sample_seed'])
indices=rng.choice(replay['size'],size=1024,replace=False)
states=np.asarray(replay['state'])[indices].copy();joint=np.asarray(replay['action'])[indices].copy()
assert states.shape==(1024,77) and np.all(states[:,14]>.5)
boids=states[:,EGO_DIM:BOIDS_END].astype(np.float64)
effective=(1-joint[:,2:3])*boids+joint[:,2:3]*joint[:,:2]
critic=TwinCritic('fusion',checkpoint['config']['observation_schema'])
critic.load_state_dict(checkpoint['training']['critic']);critic.eval();critic.requires_grad_(False)
state_tensor=torch.as_tensor(states)
q1=np.zeros((6,1024),dtype=np.float32);q2=np.zeros_like(q1);valid=np.zeros_like(q1,dtype=bool)
alias_joints=np.zeros((6,1024,3),dtype=np.float32);errors=[]
alias_joints[0]=joint;valid[0]=True
for k,theta in enumerate(protocol['theta_grid'],1):
    decision=(effective-(1-theta)*boids)/theta
    feasible=np.max(np.abs(decision),axis=1)<=1
    valid[k]=feasible
    alias_joints[k,feasible,:2]=decision[feasible]
    alias_joints[k,feasible,2]=theta
    actual=(1-alias_joints[k,feasible,2:3])*boids[feasible]+alias_joints[k,feasible,2:3]*alias_joints[k,feasible,:2]
    if len(actual):errors.append(float(np.max(np.abs(actual-effective[feasible]))))
for k in range(6):
    ids=np.flatnonzero(valid[k])
    if not len(ids):continue
    with torch.inference_mode():a,b=critic(state_tensor[ids],torch.as_tensor(alias_joints[k,ids]))
    q1[k,ids]=a[:,0].numpy();q2[k,ids]=b[:,0].numpy()
minimum=np.minimum(q1,q2)
eligible=valid.sum(axis=0)>=2
spread=np.where(valid,minimum,-np.inf).max(axis=0)-np.where(valid,minimum,np.inf).min(axis=0)
assert eligible.any() and max(errors)<1e-6 and np.isfinite(spread).all()
j=torch.as_tensor(joint).requires_grad_()
a,b=critic(state_tensor,j)
gradient=torch.autograd.grad(torch.minimum(a,b).sum(),j)[0].detach().numpy()
stable=joint[:,2]>=.1
physical_theta=((joint[:,:2]-boids)/joint[:,2:3]*gradient[:,:2]).sum(axis=1)
null_derivative=gradient[:,2]-physical_theta
def stats(values):
    return dict(mean=float(np.mean(values)),median=float(np.median(values)),p95=float(np.quantile(values,.95)),maximum=float(np.max(values)))
summary=dict(at_utc=datetime.now(timezone.utc).isoformat(),protocol_sha256=sha(OUT/'protocol.json'),
    sampled_vessel_rows=1024,rows_with_multiple_feasible_aliases=int(eligible.sum()),
    feasible_joint_predictions=int(valid.sum()),maximum_physical_action_difference=max(errors),
    min_twin_Q_alias_range=stats(spread[eligible]),
    fraction_alias_range_above={str(threshold):float(np.mean(spread[eligible]>threshold)) for threshold in (.1,1.,5.)},
    absolute_base_min_Q=stats(np.abs(minimum[0])),null_direction_rows=int(stable.sum()),
    absolute_null_direction_derivative=stats(np.abs(null_derivative[stable])),
    absolute_total_theta_derivative=stats(np.abs(gradient[stable,2])),
    World_steps=0,optimizer_updates=0,formal_evaluation=False,causal_claim=False,
    limitations=protocol['limitations'])
assert sha(SOURCE)==source_digest
with (OUT/'values.npz').open('xb') as f:np.savez_compressed(f,Replay_indices=indices,state=states,original_joint=joint,
    effective_action=effective,alias_joints=alias_joints,valid_alias=valid,q1=q1,q2=q2,
    joint_gradient=gradient,null_direction_derivative=null_derivative)
summary['values_sha256']=sha(OUT/'values.npz')
with (OUT/'summary.json').open('x') as f:json.dump(summary,f,indent=2,allow_nan=False);f.write('\n')
print(json.dumps(dict(summary,summary_sha256=sha(OUT/'summary.json'))))
