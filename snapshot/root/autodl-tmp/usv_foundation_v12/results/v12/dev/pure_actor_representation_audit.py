"""Read-only activation/input-sensitivity diagnosis of the retained pure policy."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os,sys
ROOT=Path('/root/autodl-tmp/usv_foundation_v12')
OUT=ROOT/'results/v12/dev/pure_actor_representation_audit001'
os.sched_setaffinity(0,{192});os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
sys.path.insert(0,str(ROOT))
import numpy as np,torch
from control.sac import load_actor
torch.set_num_threads(1)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def write(p,value):
    with Path(p).open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')
protocol=json.loads((ROOT/'results/v12/dev/uniform_reuse_pair001/protocol.json').read_text())
parent=Path(protocol['parent']);assert sha(parent)==protocol['parent_sha256']=='fc2f8e789c1ea34f05ee5b393dbe64ce3349eaa7ad4ae5a1b487de43308e865a'
initial=ROOT/'results/v12/main_training_attempt002/sac_seed_41/initial.pt'
assert initial.is_file()
saved=torch.load(parent,map_location='cpu',weights_only=True,mmap=True)
assert saved['step']==600000 and saved['imitation_updates']==0 and saved['imitation_env_steps']==0
source=torch.load(initial,map_location='cpu',weights_only=True,mmap=True)
assert source['step']==0 and source['imitation_updates']==0
OUT.mkdir(exist_ok=False)
indices=np.random.default_rng(126143).choice(saved['replay']['size'],size=1024,replace=False)
states=saved['replay']['state'][indices].clone();assert states.shape==(1024,67)
write(OUT/'protocol.json',dict(at_utc=datetime.now(timezone.utc).isoformat(),harness_sha256=sha(__file__),
    parent_sha256=sha(parent),initial_sha256=sha(initial),sample_seed=126143,vessel_rows=1024,
    scope='Same1024 real600k FIFO Replay observations for both saved initial and trained pure-SAC41 actors. BC0, no teacher, no observation edit or new rollout.',
    limitations='Input gradients are coordinate-dependent local sensitivity, not causal evidence of a training bottleneck; initial actor evaluated on later Replay states is an out-of-initial-distribution representation probe.',
    World_steps=0,optimizer_updates=0))
records=[]
def stats(x):
    x=np.asarray(x,dtype=np.float64)
    return dict(mean=float(x.mean()),median=float(np.median(x)),p95=float(np.quantile(x,.95)),maximum=float(x.max()))
for label,path in (('initial_0',initial),('trained_600000',parent)):
    actor=load_actor(path,'cpu');actor.requires_grad_(False)
    assert actor.policy_mode=='sac' and actor.observation_dim==67
    activations={}
    def hook(name):
        return lambda module,args,result:activations.__setitem__(name,result.detach().numpy().copy())
    hooks=[getattr(actor,name).register_forward_hook(hook(name)) for name in ('hidden1','hidden2','mean','log_std')]
    x=states.clone().requires_grad_();joint,_,_=actor.sample_components(x,deterministic=True,with_logprob=True)
    gradient=np.stack([torch.autograd.grad(joint[:,k].sum(),x,retain_graph=True)[0].detach().numpy() for k in (0,1)],axis=1)
    for h in hooks:h.remove()
    decision=joint[:,:2].detach().numpy()
    records.append(dict(actor=label,checkpoint_sha256=sha(path),decision_mean=decision.mean(axis=0).tolist(),
        decision_std=decision.std(axis=0).tolist(),action_saturation_fraction=float(np.mean(np.abs(decision)>.98)),
        action_input_Jacobian_Frobenius=stats(np.linalg.norm(gradient[:,:,:62],axis=(1,2))),
        by_input_block={name:stats(np.linalg.norm(gradient[:,:,a:b],axis=(1,2))) for name,a,b in (('ego',0,19),('context',19,27),('neighbors',27,62))},
        feature_between_state_SD={name:stats(value.std(axis=0)) for name,value in activations.items()},
        mean_action_bias=actor.mean.bias.detach().numpy().tolist()))
with (OUT/'selected_inputs.npz').open('xb') as f:np.savez_compressed(f,Replay_indices=indices,state=states.numpy())
summary=dict(records=records,protocol_sha256=sha(OUT/'protocol.json'),inputs_sha256=sha(OUT/'selected_inputs.npz'),
    World_steps=0,optimizer_updates=0,formal_evaluation=False,causal_claim=False)
write(OUT/'summary.json',summary)
print(json.dumps(dict(summary,summary_sha256=sha(OUT/'summary.json'))))
