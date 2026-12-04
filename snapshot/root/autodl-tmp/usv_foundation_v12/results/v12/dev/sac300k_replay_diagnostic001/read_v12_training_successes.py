from pathlib import Path
from datetime import datetime, timezone
import json

root=Path('/root/autodl-tmp/usv_foundation_v12/results/v12/main_training_attempt002/sac_seed_41')
step=300000
records=[]
with (root/'train.jsonl').open() as stream:
    for line in stream:
        try: row=json.loads(line)
        except json.JSONDecodeError: continue
        if row.get('step',0)<=step: records.append(row)
progress=[row for row in records if row.get('event')=='progress']
at300=[row for row in progress if row['step']==step][-1]
total=at300['vessel_transitions'];capacity=200000;cutoff=total-capacity
successes=[]
for row in records:
    if row.get('event')!='episode' or row.get('terminal') is not True or row.get('reason')!='safe_success': continue
    lower=[p for p in progress if p['step']<=row['step']]
    upper=[p for p in progress if p['step']>=row['step']]
    before=lower[-1] if lower else None
    after=upper[0] if upper else None
    success={key:row.get(key) for key in ('step','episode_id','n_usv','n_targets','difficulty','mode','L_agi','scenario_seed','scenario_id','policy_steps','elapsed_s','reason','terminal','return')}
    success['transition_count_bracket']={'before_step':before['step'] if before else None,
        'before_count':before['vessel_transitions'] if before else None,
        'after_step':after['step'] if after else None,
        'after_count':after['vessel_transitions'] if after else None}
    success['entire_success_episode_precedes_retained_window']=bool(after and after['vessel_transitions']<=cutoff)
    successes.append(success)
print(json.dumps({'schema':'readonly-training-success-lineage-v1','observed_at_utc':datetime.now(timezone.utc).isoformat(),
    'checkpoint_step_reference':step,'replay_capacity_reference':capacity,
    'vessel_transition_count_at_300k':total,'retained_transition_zero_based_range':[cutoff,total-1],
    'cursor_from_progress_count':total%capacity,'successful_training_episodes':successes,
    'all_success_episodes_expired_by_progress_upper_bounds':all(s['entire_success_episode_precedes_retained_window'] for s in successes) if successes else None,
    'source':'existing train.jsonl only; no checkpoint access or simulation'},allow_nan=False))
