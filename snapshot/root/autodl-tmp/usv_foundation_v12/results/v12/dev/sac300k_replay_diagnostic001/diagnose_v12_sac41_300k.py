"""One read-only diagnostic after the 300k dev point; never runs simulation."""
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter, defaultdict
import hashlib
import io
import json
import os
import torch

torch.set_num_threads(1)
root=Path('/root/autodl-tmp/usv_foundation_v12/results/v12/main_training_attempt002/sac_seed_41')
path=root/'lower.pt'
def identity(stat):
    return [stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns]
with path.open('rb') as stream:
    before=identity(os.fstat(stream.fileno()))
    payload=stream.read()
    after=identity(os.fstat(stream.fileno()))
if before!=after or len(payload)!=before[2]:
    raise RuntimeError('Full checkpoint changed in-place during the single pinned-descriptor read; no diagnosis emitted')
digest=hashlib.sha256(payload).hexdigest()
checkpoint=torch.load(io.BytesIO(payload),map_location='cpu',weights_only=True)
del payload
step=int(checkpoint['step'])
if 'replay' not in checkpoint: raise RuntimeError('Expected full replay checkpoint')
replay=checkpoint['replay']
n=int(replay['size']);capacity=int(replay['capacity']);cursor=int(replay['cursor'])
if n<10000 or replay['state'].shape[1]!=67: raise RuntimeError('Unexpected replay size/schema for physical-only SAC')
indices=(torch.arange(n-10000,n)+cursor)%n if n==capacity else torch.arange(n-10000,n)
x=replay['state'][indices]
actions=replay['action'][indices,:2]

def all_member_geometry(state):
    own=-state[:,:2]
    neighbor=state[:,27:62].reshape(-1,5,7)
    neighbor_valid=state[:,62:67].bool()
    relative=torch.cat((own[:,None,:],neighbor[:,:,:2]+own[:,None,:]),dim=1)
    valid=torch.cat((torch.ones((len(state),1),dtype=torch.bool),neighbor_valid),dim=1)
    unclipped=(state[:,:2].abs()<8).all(1)&((neighbor[:,:,:2].abs()<8).all(2)|~neighbor_valid).all(1)
    usable=unclipped&(valid.sum(1)>=3)&(state[:,13]>.5)
    angles=torch.atan2(relative[:,:,1],relative[:,:,0]).masked_fill(~valid,float('inf')).sort(1).values
    counts=valid.sum(1)
    gaps=angles[:,1:]-angles[:,:-1]
    gaps=gaps.masked_fill(torch.arange(5)[None,:]>=counts[:,None]-1,-float('inf'))
    wrap=angles[:,0]+2*torch.pi-angles.gather(1,(counts-1)[:,None]).squeeze(1)
    maximum=torch.maximum(gaps.max(1).values,wrap)[usable]
    return {'source':'body-frame pure replay coordinates; clipped coordinate rows excluded',
        'usable_rows':int(usable.sum()),'usable_fraction':float(usable.float().mean()),
        'max_gap_degrees_mean':float(maximum.mean()*180/torch.pi) if len(maximum) else None,
        'all_members_gap_le160_fraction':float((maximum<=160*torch.pi/180).float().mean()) if len(maximum) else None,
        'all_members_gap_gt180_fraction':float((maximum>torch.pi).float().mean()) if len(maximum) else None}

def coverage(state):
    distance=state[:,9]
    return {'n':len(state),'target_distance_over_radius_mean':float(distance.mean()),
        'target_distance_over_radius_min':float(distance.min()),'target_distance_over_radius_max':float(distance.max()),
        'target_distance_over_radius_p10_p50_p90':torch.quantile(distance,torch.tensor([.1,.5,.9])).tolist(),
        'effective_members_mean':float(state[:,11].mean()*6),
        'three_effective_fraction':float((state[:,11]>=.5).float().mean()),
        'two_effective_fraction':float((state[:,11]>=1/3-1e-6).float().mean()),
        'hold_positive_fraction':float((state[:,12]>0).float().mean()),
        'max_hold_fraction':float(state[:,12].max()),
        'body_surge_mean_mps':float(state[:,4].mean()*3),
        'body_surge_abs_mean_mps':float(state[:,4].abs().mean()*3),
        'yaw_rate_abs_mean_radps':float(state[:,6].abs().mean()),
        'gap_fraction_mean':float(state[:,10].mean()),'all_member_geometry':all_member_geometry(state)}

episodes=[];events=Counter();seen_progress=[];validation=[]
with (root/'train.jsonl').open() as stream:
    for line in stream:
        try: row=json.loads(line)
        except json.JSONDecodeError: continue
        if row.get('step',0)>step: continue
        events[row.get('event','unknown')]+=1
        if row.get('event')=='episode': episodes.append(row)
        if row.get('event')=='progress': seen_progress.append(row)
        if row.get('event')=='validation': validation.append(row)
terminal=[row for row in episodes if row.get('terminal') is True]
def episode_counts(records):
    count=Counter(row.get('reason','missing') for row in records)
    return {'terminal_episodes':len(records),'terminal_counts':dict(count),
            'safe_success_count':count.get('safe_success',0),
            'safe_success_rate':count.get('safe_success',0)/len(records) if records else None,
            'hold_resets_sum':sum(sum(row.get('hold_resets',[])) for row in records)}
by_agility=defaultdict(list)
for row in terminal: by_agility[str(row.get('L_agi'))].append(row)
dev300=[]
with (root/'validation.jsonl').open() as stream:
    for line in stream:
        try: row=json.loads(line)
        except json.JSONDecodeError: continue
        if row.get('step')==300000: dev300=row.get('records',[])
crew=(x[:,62:67].bool().sum(1)+1)
result={'schema':'readonly-replay-diagnostic-v1','observed_at_utc':datetime.now(timezone.utc).isoformat(),
    'requested_dev_milestone':300000,'actual_full_checkpoint_step':step,
    'checkpoint_path':str(path),'checkpoint_sha256':digest,'pinned_file_identity_before':before,
    'pinned_file_identity_after':after,'same_open_descriptor_unchanged':before==after,
    'digest_scope':'SHA-256 of exactly the pinned-descriptor bytes parsed by torch.load; no path reread',
    'path_identity_after_read':identity(path.stat()),
    'actual_updates':checkpoint['training']['updates'],
    'observation_contract':checkpoint.get('observation_contract'),
    'imitation_updates':checkpoint.get('imitation_updates'),'imitation_env_steps':checkpoint.get('imitation_env_steps'),
    'replay_capacity':capacity,'replay_size':n,'replay_cursor':cursor,
    'sample_scope':'latest 10000 vessel transitions in chronological ring-buffer order, not independent episodes',
    'coverage_last10000':coverage(x),
    'by_coalition_size':{str(m):coverage(x[crew==m]) for m in (3,4,5,6) if bool((crew==m).any())},
    'last_action_mean':actions.mean(0).tolist(),'last_action_std':actions.std(0,unbiased=False).tolist(),
    'last_action_saturated_fraction':float((actions.abs()>.95).float().mean()),
    'action_scope':'recorded normalized policy actions before safety filtering; not post-filter thrust',
    'training_terminal_counts_through_checkpoint':episode_counts(terminal),
    'training_by_curriculum_agility':{key:episode_counts(rows) for key,rows in sorted(by_agility.items())},
    'nonterminal_episode_records':len(episodes)-len(terminal),'training_log_event_counts':dict(events),
    'existing_dev300_records':{'validation_step':300000,'n':len(dev300),
        'terminal_counts':dict(Counter(row['reason'] for row in dev300)),
        'hold_resets_sum':sum(sum(row.get('hold_resets',[])) for row in dev300),
        'episodes_with_hold_resets':sum(any(row.get('hold_resets',[])) for row in dev300),
        'by_size':{str(m):dict(Counter(row['reason'] for row in dev300 if row['n_usv']==m)) for m in (3,4,5,6)}},
    'last_logged_progress_step_at_or_before_checkpoint':seen_progress[-1]['step'] if seen_progress else None,
    'latest_dev_at_or_before_checkpoint':{key:validation[-1].get(key) for key in ('step','episodes','safe_completion_rate','collisions','timeouts','mean_return','empirical_plateau')} if validation else None,
    'simulation_ran':False,'optimizer_ran':False}
print(json.dumps(result,allow_nan=False))
