"""Read-only coalition-size/context exposure in live atomic Replay checkpoints."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,importlib.util,json,os,sys
ROOT=Path('/root/autodl-tmp/usv_foundation_v12/results/v12')
OUT=ROOT/'dev/mixed_replay_exposure001'
OUT.mkdir(exist_ok=False)
os.sched_setaffinity(0,{203})
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
support_path=ROOT/'dev/uniform_reuse_pair001/support.py'
spec=importlib.util.spec_from_file_location('exposure_support',support_path)
h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h);h.OUT=OUT
with (OUT/'resources.jsonl').open('x') as f:admission=h.guard(f,'read_only',[203])
import numpy as np,torch
torch.set_num_threads(1)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
records=[]
for seed in (41,73,109):
    source=ROOT/f'main_training_attempt003/fusion_seed_{seed}/lower.pt'
    before=sha(source)
    ckpt=torch.load(source,weights_only=True,map_location='cpu',mmap=True)
    assert ckpt['observation_contract']['schema']=='marine-fusion-external-context-v5'
    replay=ckpt['replay'];size=replay['size']
    ids=np.random.default_rng(12605).choice(size,min(size,16384),replace=False)
    s=np.asarray(replay['state'])[ids].copy()
    reward=np.asarray(replay['reward'])[ids].reshape(-1).copy()
    terminal=np.asarray(replay['terminal'])[ids].reshape(-1).astype(bool)
    assert s.shape[1]==77 and before==sha(source),'Atomic checkpoint changed during audit; do not attribute mismatched data'
    m=np.rint(6*s[:,17]).astype(int);assert np.isin(m,[3,4,5,6]).all()
    external=np.any(s[:,29:37]!=0,axis=1)
    rows=[]
    for context in (False,True):
        for members in (3,4,5,6):
            selected=(m==members)&(external==context)
            count=int(selected.sum())
            rows.append({'encoded_external_object':context,'coalition_size':members,'rows':count,
                'fraction_of_sample':float(selected.mean()),
                'positive_hold_rows':int(np.sum(selected&(s[:,13]>0))),
                'terminal_positive_reward_rows':int(np.sum(selected&terminal&(reward>8))),
                'terminal_collision_reward_rows':int(np.sum(selected&terminal&(reward < -30)))})
    with (OUT/f'rows_seed_{seed}.npz').open('xb') as f:
        np.savez_compressed(f,state=s,reward=reward,terminal=terminal,replay_index=ids)
    records.append({'seed':seed,'step':ckpt['step'],'SAC_updates':ckpt['training']['updates'],
        'checkpoint_sha256_at_read':before,'sample_sha256':sha(OUT/f'rows_seed_{seed}.npz'),
        'sampled_vessel_rows':len(ids),'Replay_rows':size,'strata':rows})
    del ckpt,replay,s
result={'schema':'usv-mixed-Replay-exposure-v1','at_utc':datetime.now(timezone.utc).isoformat(),
    'records':records,'admission':admission,'harness_sha256':sha(__file__),
    'World_steps':0,'optimizer_updates':0,
    'definitions':'Crew size is physical ego feature17*6. External context is any nonzero value in declared v5 physical-context columns29..36. This detects encoded external hull/target presence, not necessarily active external coalitions or a complete multi-mission label.',
    'limitations':'Correlated recent Replay vessel rows, asynchronous checkpoint steps, changing behavior policies. Terminal reward thresholds describe Replay strata, not new independent mission labels or causal performance effects. Sampled real rows are retained because rolling full checkpoints can later be overwritten.'}
(OUT/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
print(json.dumps({'records':records,'summary_sha256':sha(OUT/'summary.json')}))
