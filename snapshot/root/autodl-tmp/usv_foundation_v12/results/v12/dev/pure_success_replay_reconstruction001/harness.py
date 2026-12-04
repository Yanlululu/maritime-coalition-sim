"""Recover only byte-linked, actually recorded pure-policy transitions.

No World or learner is constructed. This is not a training run or a dataset label
generator. Ambiguous or missing history is reported instead of reconstructed.
"""
from pathlib import Path
from datetime import datetime,timezone
from collections import defaultdict
import os,json,hashlib
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
ROOT=Path('/root/autodl-tmp/usv_foundation_v12/results/v12/dev')
OUT=ROOT/'pure_success_replay_reconstruction001'
PILOT=ROOT/'scene_sampling_curriculum_pilot001'
PARENTS=[(40000,'0305bc3bc8b883377bddb59fb5a5472abd5b101bf4895f2c7aaa1ef25663bdf4'),
         (120000,'725001f97832634edf3c1da503d2fb447a790707c1eefa1e2e3fdbf196fe165f')]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
if {p.name for p in OUT.iterdir()}!={'harness.py'}:raise FileExistsError('Fresh diagnostic directory required')
protocol={'schema':'usv-own-success-replay-history-readonly-v1','at_utc':datetime.now(timezone.utc).isoformat(),
    'harness_sha256':sha(__file__),'parents':[{'actual_step':s,'sha256':h} for s,h in PARENTS],
    'selection':'actual terminal rows with action-time active member and released successor; never infer from a high reward alone',
    'linking':'exact observation bytes: previous recorded successor equals next recorded state, preceding FIFO order only; stop on any ambiguity',
    'World_steps':0,'optimizer_updates':0,'teacher_data':False,'reward_relabeling':False,
    'purpose':'measure support for possible preservation of the policy own sparse successful experience; no learning-method adoption',
    'limitations':['Observation equality is not complete hidden-World equality; chains are recorded per-vessel observation transitions.',
        'A missing predecessor can be a natural reset or history eviction; compare lengths with independently logged physical terminal episodes.',
        'Different checkpoint buffers and curriculum stages are not an experimental causal contrast.']}
write(OUT/'protocol.json',protocol)
import numpy as np
import torch
torch.set_num_threads(1);torch.set_num_interop_threads(1)
outputs=[]
for step,expected in PARENTS:
    parent=PILOT/f'retained_full/at_{step:06d}_full.pt'
    if sha(parent)!=expected:raise ValueError('Parent changed')
    s=torch.load(parent,map_location='cpu',weights_only=True)
    if s['step']!=step or s['config']['policy_mode']!='sac' or s['imitation_updates'] or s['imitation_env_steps']:
        raise ValueError('Not an actual pure-SAC parent')
    if s['observation_contract']['packed_dim']!=67:raise ValueError('Unexpected schema')
    replay=s['replay'];size=int(replay['size']);capacity=int(replay['capacity']);cursor=int(replay['cursor'])
    order=(np.arange(size)+cursor)%capacity if size==capacity else np.arange(size)
    arrays={k:replay[k].cpu().numpy()[order] for k in ('state','action','reward','successor','terminal')}
    success=np.flatnonzero((arrays['terminal'][:,0]==1)&(arrays['state'][:,13]>.5)&(arrays['successor'][:,13]<.5))
    if len(success) and not np.all(arrays['reward'][success,0]>0):raise ValueError('Released terminal reward inconsistent')
    index=defaultdict(list)
    for i,row in enumerate(arrays['successor']):index[hashlib.sha256(row.tobytes()).digest()].append(i)
    chains=[];selected=set()
    for last in success:
        indices=[int(last)];cursor_row=int(last);end=''
        while True:
            key=hashlib.sha256(arrays['state'][cursor_row].tobytes()).digest()
            candidates=[i for i in index.get(key,[]) if i<cursor_row and arrays['terminal'][i,0]==0
                and np.array_equal(arrays['successor'][i],arrays['state'][cursor_row])]
            if not candidates:end='no_recorded_predecessor';break
            if len(candidates)!=1:end='ambiguous_recorded_predecessors';break
            cursor_row=candidates[0];indices.append(cursor_row)
        indices.reverse();selected.update(indices)
        crew=int(round(float(arrays['state'][last,16])*6))
        chains.append({'last_fifo_row':int(last),'crew_size':crew,'transitions':len(indices),'stop_reason':end,
            'first_fifo_row':indices[0],'indices':indices,'final_reward':float(arrays['reward'][last,0]),
            'first_range_R':float(arrays['state'][indices[0],9]),'max_hold_fraction':float(arrays['state'][indices,12].max())})
    raw=(PILOT/'run/train.jsonl').read_bytes();lines=raw.splitlines() if raw.endswith(b'\n') else raw.splitlines()[:-1]
    rows=[json.loads(x) for x in lines if x]
    logged=[{k:r.get(k) for k in ('step','scenario_id','n_usv','L_agi','elapsed_s','steps','control_steps','reason')}
        for r in rows if r.get('event')=='episode' and r.get('step',step+1)<=step and r.get('reason')=='safe_success']
    ids=np.array(sorted(selected),dtype=np.int64)
    payload={k:v[ids] for k,v in arrays.items()};payload['fifo_indices']=ids
    with (OUT/f'actual_transitions_{step:06d}.npz').open('xb') as f:np.savez_compressed(f,**payload)
    result={'checkpoint_step':step,'checkpoint_sha256':expected,'Replay_rows':size,'success_terminal_rows':len(success),
        'unique_recovered_transitions':len(ids),'chains':chains,'logged_safe_episodes_up_to_checkpoint':logged,
        'actual_transition_file':f'actual_transitions_{step:06d}.npz','parent_unchanged':sha(parent)==expected}
    write(OUT/f'detail_{step:06d}.json',result)
    outputs.append({k:v for k,v in result.items() if k!='chains'})
    outputs[-1]['chain_summary']=[{k:v for k,v in row.items() if k!='indices'} for row in chains]
write(OUT/'summary.json',{'protocol_sha256':sha(OUT/'protocol.json'),'checkpoints':outputs,'World_steps':0,'optimizer_updates':0})
write(OUT/'ARTIFACTS_SHA256.json',{p.name:sha(p) for p in OUT.iterdir() if p.is_file()})
print(json.dumps({'summary_sha256':sha(OUT/'summary.json'),'checkpoints':outputs}))
