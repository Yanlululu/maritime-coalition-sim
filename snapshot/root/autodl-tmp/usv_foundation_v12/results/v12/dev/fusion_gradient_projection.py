"""Analyze saved Q gradients only; no models, optimizers or physics are run."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os
os.sched_setaffinity(0,{197});os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
ROOT=Path('/root/autodl-tmp/usv_foundation_v12/results/v12/dev')
SOURCE=ROOT/'fusion_action_equivalence_audit001'
OUT=ROOT/'fusion_gradient_projection001'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
report=json.loads((SOURCE/'summary.json').read_text())
assert sha(SOURCE/'values.npz')==report['values_sha256']
assert not OUT.exists()
with np.load(SOURCE/'values.npz',allow_pickle=False) as z:
    joint=z['original_joint'].astype(float);base=z['state'][:,27:29].astype(float)
    gradient=z['joint_gradient'].astype(float)
    eligible=(joint[:,2]>=.1)&(z['valid_alias'].sum(axis=0)>=2)
    joint,base,gradient=joint[eligible],base[eligible],gradient[eligible]
    summaries={}
    for name,theta_derivative in (('native_joint_coordinates',1.),('range_standardized_coordinates',.5)):
        # Standardized third coordinate is2*theta-1, matching Decision bounds.
        g=gradient.copy();g[:,2]*=theta_derivative
        null=np.column_stack((-theta_derivative*(joint[:,:2]-base)/joint[:,2:3],np.ones(len(joint))))
        unit=null/np.linalg.norm(null,axis=1,keepdims=True)
        physical_change=joint[:,2:3]*unit[:,:2]+theta_derivative*(joint[:,:2]-base)*unit[:,2:3]
        assert np.max(np.abs(physical_change))<1.e-12
        component=np.einsum('ij,ij->i',g,unit)
        magnitude=np.linalg.norm(g,axis=1)
        ratio=np.abs(component)/np.maximum(magnitude,1.e-15)
        assert (ratio<=1.+1.e-12).all()
        summaries[name]=dict(rows=len(joint),mean_absolute_gradient=float(magnitude.mean()),
            mean_absolute_null_component=float(np.abs(component).mean()),
            mean_null_norm_fraction=float(ratio.mean()),median_null_norm_fraction=float(np.median(ratio)),
            p95_null_norm_fraction=float(np.percentile(ratio,95)),fraction_null_norm_above_half=float((ratio>.5).mean()),
            mean_null_squared_norm_fraction=float((ratio**2).mean()),
            maximum_physical_Jacobian_times_unit_null=float(np.max(np.abs(physical_change))))
result=dict(schema='usv-saved-critic-gradient-projection-v1',at_utc=datetime.now(timezone.utc).isoformat(),
    source_summary_sha256=sha(SOURCE/'summary.json'),source_values_sha256=sha(SOURCE/'values.npz'),
    harness_sha256=sha(__file__),summaries=summaries,World_steps=0,optimizer_updates=0,
    interpretation='The exact affine executed-action map has a1D local null direction. An exact action-value function of that physical Markov action should be constant along it when the state is fixed. These are saved approximate Critic gradients at recorded Replay joints.',
    limitations='Raw-input gradient projections depend on coordinate scaling and are not the fraction of the Actor parameter update. Shared-policy nonstationarity, distribution shift and partial observations remain. One400k seed and correlated Replay states; no causal explanation or controller improvement is established. No source, learner or reward was changed.')
OUT.mkdir()
with (OUT/'summary.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
print(json.dumps(dict(summary_sha256=sha(OUT/'summary.json'),summaries=summaries)))
