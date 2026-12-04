"""Read-only foreground monitor; no task scheduling or scientific mutations."""
from pathlib import Path
from datetime import datetime, timezone
import json, time
ROOT = Path('/root/autodl-tmp/usv_foundation_v12/results/v12')
PAIR = ROOT/'dev/target_near_reward_pair002'
PURE = ROOT/'dev/pure_angular_geometry_pair001'
paths = {f'fusion_{s}':(ROOT/f'main_training_attempt003/fusion_seed_{s}', 'train.jsonl', 'step') for s in (41,73,109)}
paths.update({arm:(PAIR/arm, 'training.jsonl', 'local_step') for arm in ('original_reward','target_near_cost')})
paths.update({f'pure_{arm}':(PURE/arm/'run','train.jsonl','step') for arm in ('masked_geometry','observed_geometry')})
seen = {}
keys = ('step','local_step','SAC_updates','new_RL_updates','successes','collisions','timeouts','episodes','safe_successes','confirmed_targets','reinforcements','constraint_violations','single','multi')
def last(path, event=None):
    if not path.is_file(): return None
    data = path.read_bytes()
    rows = data.splitlines()
    if not data.endswith(b'\n'): rows = rows[:-1]
    for line in reversed(rows):
        row = json.loads(line)
        if event is None or row.get('event') == event: return row
    return None
started = time.monotonic()
while time.monotonic() - started < 3600:
    changes = []
    for label, (path, logfile, stepkey) in paths.items():
        p = last(path/logfile, 'progress')
        spacing = 10000 if label.startswith(('fusion','pure_')) else 5000
        if p and p[stepkey]//spacing != seen.get((label, 'progress')):
            seen[label,'progress'] = p[stepkey]//spacing
            changes.append({'run':label, 'kind':'progress', **{k:p[k] for k in keys if k in p}})
        for kind in ('validation','averaged_validation','multi_validation'):
            row = last(path/f'{kind}.jsonl')
            if row and row[stepkey] != seen.get((label,kind)):
                seen[label,kind] = row[stepkey]
                changes.append({'run':label,'kind':kind,**{k:row[k] for k in keys if k in row}})
    for label,directory in (('target_near_pair',PAIR),('pure_angular_pair',PURE)):
        for name in ('launch_receipt.json','interrupted.json','comparison.json','not_run.json'):
            path = directory/name
            if path.is_file() and not seen.get((label,name)):
                seen[label,name] = True
                record=json.loads(path.read_text())
                record.pop('effective_config',None)
                changes.append({'run':label,'kind':name,'content':record})
    if changes:
        print(json.dumps({'at_utc':datetime.now(timezone.utc).isoformat(), 'changes':changes}), flush=True)
    time.sleep(15)
print(json.dumps({'watch_finished':True,'elapsed_wall_s':time.monotonic()-started}), flush=True)
