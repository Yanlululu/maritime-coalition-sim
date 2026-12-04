"""Prospective read-only comparison on identical original terminal Replay rows."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, importlib.util, json, os, sys
ROOT = Path('/root/autodl-tmp/usv_foundation_v12')
PAIR = ROOT/'results/v12/dev/uniform_reuse_pair001'
OUT = ROOT/'results/v12/dev/reuse_terminal_fit_audit001'
PARENT = ROOT/'results/v12/main_training_attempt002/sac_seed_41/lower.pt'
ARMS = ('original_half_update', 'two_updates_per_world')
sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
def prepare():
    assert {p.name for p in OUT.iterdir()} == {'harness.py'}
    assert not (PAIR/'comparison.json').exists()
    write(OUT/'protocol.json', dict(created_at_utc=datetime.now(timezone.utc).isoformat(),
        harness_sha256=sha(__file__), paired_protocol_sha256=sha(PAIR/'protocol.json'),
        parent_sha256=sha(PARENT),
        population='All actual terminal vessel rows in the original600k Replay, identical for parent and both final arms; no outcome-dependent sampling.',
        metrics=['terminal Q minus actual reward: mean and RMSE', 'twin critic absolute disagreement'],
        strata=['collision reward','collision with own CV risk','collision without own CV risk','other terminal reward'],
        own_risk='Nearest observed hull/target CV clearance over0.2s <=5.5m; diagnostic proxy only.',
        limitations='Training-Replay fit, not held-out calibration, independent episode risk or proof of causality. Shared event penalties and partial observability remain. No selection gate is changed.',
        World_steps=0, optimizer_updates=0, inference_CPU_cores=1))
    print(json.dumps({'prepared':True, 'protocol_sha256':sha(OUT/'protocol.json')}))
def run():
    protocol=json.loads((OUT/'protocol.json').read_text())
    assert sha(__file__)==protocol['harness_sha256'] and sha(PARENT)==protocol['parent_sha256']
    assert sha(PAIR/'protocol.json')==protocol['paired_protocol_sha256']
    assert (PAIR/'comparison.json').exists() and not (PAIR/'interrupted.json').exists()
    assert all(json.loads((PAIR/arm/'summary.json').read_text())['World_steps']==30000 for arm in ARMS)
    os.sched_setaffinity(0,{193})
    os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    spec=importlib.util.spec_from_file_location('fit_support',PAIR/'support.py')
    support=importlib.util.module_from_spec(spec);spec.loader.exec_module(support);support.OUT=OUT
    with (OUT/'resource_checks.jsonl').open('x') as log:
        admission=support.guard(log,'read_only_terminal_fit',[193])
    sys.path.insert(0,str(PAIR/'code'))
    import numpy as np, torch
    from control.sac import SharedSAC
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    parent=torch.load(PARENT,map_location='cpu',weights_only=True,mmap=True)
    for relative,digest in parent['config']['training_source_sha256'].items():
        assert sha(PAIR/'code'/relative)==digest
    replay=parent['replay'];size=replay['size']
    ids=np.flatnonzero(np.asarray(replay['terminal'])[:size].reshape(-1).astype(bool))
    states=np.asarray(replay['state'])[ids].copy();actions=np.asarray(replay['action'])[ids].copy()
    rewards=np.asarray(replay['reward'])[ids].reshape(-1).copy()
    clearances=[]
    for k in (19,23):
        p,v=16*states[:,k:k+2],3*states[:,k+2:k+4]
        t=np.clip(-np.sum(p*v,axis=1)/np.maximum(np.sum(v*v,axis=1),1e-12),0,.2)
        clearances.append(np.linalg.norm(p+t[:,None]*v,axis=1))
    risk=np.minimum(*clearances)<=5.5;collision=rewards < -30
    masks={'collision_reward':collision,'collision_own_CV_risk':collision&risk,
           'collision_without_own_CV_risk':collision&~risk,'other_terminal_reward':~collision}
    outputs={'Replay_index':ids,'state':states,'action':actions,'reward':rewards,'own_CV_risk':risk}
    records=[]
    for name,path in [('parent',PARENT)]+[(arm,PAIR/arm/'final_full.pt') for arm in ARMS]:
        digest=sha(path)
        checkpoint=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        learner=SharedSAC(parent['config']);learner.restore(checkpoint['training'])
        values,disagreements=[],[]
        with torch.inference_mode():
            for first in range(0,len(ids),256):
                q1,q2=learner.critic(torch.as_tensor(states[first:first+256]),torch.as_tensor(actions[first:first+256]))
                values.append(torch.minimum(q1,q2).numpy().reshape(-1))
                disagreements.append((q1-q2).abs().numpy().reshape(-1))
        value=np.concatenate(values);disagreement=np.concatenate(disagreements)
        assert np.isfinite(value).all() and digest==sha(path)
        rows=[]
        for label,mask in masks.items():
            error=value[mask]-rewards[mask]
            row={'stratum':label,'vessel_rows':int(mask.sum())}
            if len(error):row.update(signed_error_mean=float(error.mean()),RMSE=float(np.sqrt(np.mean(error**2))),
                twin_disagreement_mean=float(disagreement[mask].mean()))
            rows.append(row)
        outputs[name+'_Q']=value;outputs[name+'_disagreement']=disagreement
        records.append({'arm':name,'checkpoint_sha256':digest,'total_SAC_updates':learner.updates,'strata':rows})
        del checkpoint,learner
    with (OUT/'predictions.npz').open('xb') as stream:np.savez_compressed(stream,**outputs)
    write(OUT/'summary.json',{'at_utc':datetime.now(timezone.utc).isoformat(),'protocol_sha256':sha(OUT/'protocol.json'),
        'paired_comparison_sha256':sha(PAIR/'comparison.json'),'admission':admission,'records':records,
        'predictions_sha256':sha(OUT/'predictions.npz'),'World_steps':0,'optimizer_updates':0,
        'formal_performance_claim':False,'interpretation_limit':protocol['limitations']})
    print(json.dumps({'records':records,'summary_sha256':sha(OUT/'summary.json')}))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','run'])
    {'prepare':prepare,'run':run}[parser.parse_args().command]()
