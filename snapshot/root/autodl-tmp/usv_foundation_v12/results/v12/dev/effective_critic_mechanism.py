"""Post-budget, read-only mechanism comparison on the fixed earlier Replay audit."""
from pathlib import Path
from datetime import datetime, timezone
import argparse,hashlib,json,os,subprocess,sys
ROOT=Path('/root/autodl-tmp/usv_foundation_v12')
PAIR=ROOT/'results/v12/dev/effective_action_critic_pair001'
OUT=PAIR/'mechanism_audit'
VALUES=ROOT/'results/v12/dev/fusion_action_equivalence_audit001/values.npz'
ARMS=('masked_effective_action','observed_effective_action')
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def write(path,obj):
    with Path(path).open('x') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n')
def run_arm(arm):
    os.sched_setaffinity(0,{192});os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    sys.path.insert(0,str(PAIR/arm/'code'))
    import numpy as np,torch
    from control.sac import TwinCritic,EGO_DIM,BOIDS_END
    torch.set_num_threads(1)
    checkpoint=PAIR/arm/'actor_080000.pt'
    model=torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)
    assert model['local_step']==80000 and model['new_RL_updates']==40000
    assert sha(checkpoint)==json.loads((PAIR/arm/'summary.json').read_text())['final_full_sha256']
    critic=TwinCritic('fusion',model['actor_config']['observation_schema'])
    critic.load_state_dict(model['training']['critic']);critic.eval();critic.requires_grad_(False)
    assert critic.q1.joint_action.in_features==critic.q2.joint_action.in_features==5
    values=np.load(VALUES,allow_pickle=False);state=values['state'];original=values['original_joint']
    aliases=values['alias_joints'];valid=values['valid_alias'];eligible=valid.sum(axis=0)>=2
    qs=np.full(valid.shape,np.nan,dtype=np.float64);states=torch.as_tensor(state)
    for k in range(len(aliases)):
        ids=np.flatnonzero(valid[k])
        with torch.inference_mode():a,b=critic(states[ids],torch.as_tensor(aliases[k,ids]))
        qs[k,ids]=torch.minimum(a,b)[:,0].numpy()
    spread=np.nanmax(qs,axis=0)-np.nanmin(qs,axis=0)
    joint=torch.as_tensor(original).requires_grad_();a,b=critic(states,joint)
    gradient=torch.autograd.grad(torch.minimum(a,b).sum(),joint)[0].detach().numpy().astype(np.float64)
    active=eligible&(original[:,2]>=.1)
    boids=state[:,EGO_DIM:BOIDS_END].astype(np.float64)
    null=np.column_stack((-(original[:,:2]-boids)/np.maximum(original[:,2:3],1e-12),np.ones(len(state))))
    null/=np.linalg.norm(null,axis=1,keepdims=True)
    norm=np.linalg.norm(gradient,axis=1);fraction=np.abs((gradient*null).sum(axis=1))/np.maximum(norm,1e-12)
    def stats(x):return dict(mean=float(np.mean(x)),median=float(np.median(x)),p95=float(np.quantile(x,.95)),maximum=float(np.max(x)))
    # All fixed alias predictions must be finite; NaNs elsewhere are intentional padding only.
    assert np.isfinite(qs[valid]).all() and np.isfinite(gradient).all()
    write(OUT/f'{arm}.json',dict(arm=arm,checkpoint_sha256=sha(checkpoint),rows=len(state),multiple_alias_rows=int(eligible.sum()),
        min_Q_alias_range=stats(spread[eligible]),native_null_norm_fraction=stats(fraction[active]),
        native_null_squared_fraction_mean=float(np.mean(fraction[active]**2)),null_rows=int(active.sum()),
        fixed_inputs_sha256=sha(VALUES),private_code_sha256=sha(PAIR/arm/'code/control/sac.py'),World_steps=0,optimizer_updates=0))
def main():
    assert sha(PAIR/'protocol.json')=='97d8dca83f0e43c0bd9188dbb5c6767e274008609b4c343d451d34cc3a5fb26a'
    assert sha(VALUES)=='d2d74c9d7d15b735d6c236b671764ab2bd4f0c493c0de8d48abc162500ab8d34'
    assert (PAIR/'comparison.json').is_file() and not (PAIR/'interrupted.json').exists()
    OUT.mkdir(exist_ok=False)
    write(OUT/'protocol.json',dict(harness_sha256=sha(__file__),fixed_input_sha256=sha(VALUES),
        source='Same1024 fixed parent400k Replay rows/latent aliases from the preceding physical-equivalence audit; not new outcome-selected inputs.',
        World_steps=0,optimizer_updates=0,
        limitations='Descriptive fixed-input approximation diagnostic, not causal proof, true-Q error, new policy performance or release acceptance. Native gradient fraction depends on coordinate scaling and is not an Actor-parameter update fraction. No final policy selection from this readout.'))
    for arm in ARMS:subprocess.run([sys.executable,__file__,'--arm',arm],check=True)
    results={arm:json.loads((OUT/f'{arm}.json').read_text()) for arm in ARMS}
    write(OUT/'summary.json',dict(at_utc=datetime.now(timezone.utc).isoformat(),results=results,
        protocol_sha256=sha(OUT/'protocol.json'),comparison_sha256=sha(PAIR/'comparison.json'),World_steps=0,optimizer_updates=0,
        formal_release_eligible=False,causal_claim=False))
    print(json.dumps(dict(results=results,summary_sha256=sha(OUT/'summary.json'))))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=ARMS);args=parser.parse_args()
    run_arm(args.arm) if args.arm else main()
