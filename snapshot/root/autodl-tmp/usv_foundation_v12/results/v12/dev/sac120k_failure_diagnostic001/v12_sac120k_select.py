from pathlib import Path
import json
p=Path('/root/autodl-tmp/usv_foundation_v12')
t=p/'results/v12/main_training_attempt002/sac_seed_41'
if not t.is_dir():raise RuntimeError('Expected training directory not found')
rows=[json.loads(s) for s in (t/'validation.jsonl').read_text().splitlines() if s.strip()]
near=[r for r in rows if 119900<=r.get('step',-1)<=120100]
print('POINTS',[(r.get('step'),len(r.get('records',[]))) for r in near])
assert len(near)==1
point=near[0];records=point['records'];assert len(records)==100
print('VALIDATION_KEYS',list(point))
print('RECORD_KEYS',list(records[0]))
for tier in ('low','medium'):
    primary=[(i,r) for i,r in enumerate(records) if r.get('n_usv')==4 and r.get('difficulty')==tier and r.get('reason')=='target_collision']
    if primary:index,record=primary[0];rule='first m=4 record in original validation order'
    else:
        fallback=[(i,r) for i,r in enumerate(records) if r.get('difficulty')==tier and r.get('reason')=='target_collision']
        if not fallback:raise RuntimeError('No target_collision for '+tier)
        index,record=min(fallback,key=lambda x:(x[1].get('scenario_seed',x[1].get('scene_seed')),x[0]))
        rule='m=4 absent: smallest scene seed among other sizes in the same tier'
    print('SELECTED',json.dumps({'tier':tier,'index':index,'rule':rule,'record':record}))
checkpoint=t/'checkpoints'/f"validation_{point['step']:09d}.pt"
print('CHECKPOINT',str(checkpoint),checkpoint.is_file(),checkpoint.stat().st_size if checkpoint.is_file() else None)
cfg=json.loads((t/'config.json').read_text())
print('CONFIG',json.dumps({k:cfg.get(k) for k in ('baseline','policy_mode','seed','scene_library','scene_dataset','train_dataset','dev_dataset','validation_episodes','validation_workers','device','validation_horizon','world_config')}))
