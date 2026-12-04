"""Read-only foreground watch; emits only new measured milestones."""
from pathlib import Path
from datetime import datetime, timezone
import json, time
ROOT=Path('/root/autodl-tmp/usv_foundation_v12/results/v12')
paths={f'fusion_{s}':ROOT/f'main_training_attempt003/fusion_seed_{s}' for s in (41,73,109)}
paths['pure_prior']=ROOT/'dev/positive_thrust_prior_pilot001/run'
seen={}
keys=('step','SAC_updates','successes','collisions','timeouts','episodes','safe_successes','confirmed_targets','reinforcements','constraint_violations')
def last(path,event=None):
    if not path.exists():return None
    data=path.read_bytes();lines=data.splitlines()
    if not data.endswith(b'\n'):lines=lines[:-1]
    for line in reversed(lines):
        row=json.loads(line)
        if event is None or row.get('event')==event:return row
    return None
started=time.monotonic()
while time.monotonic()-started<3600:
    changes=[]
    for label,path in paths.items():
        p=last(path/'train.jsonl','progress')
        if p and p['step']//10000!=seen.get((label,'progress')):
            seen[label,'progress']=p['step']//10000
            changes.append({'run':label,'kind':'progress',**{k:p[k] for k in keys if k in p}})
        for kind in ('validation','averaged_validation','multi_validation'):
            r=last(path/f'{kind}.jsonl')
            if r and r['step']!=seen.get((label,kind)):
                seen[label,kind]=r['step']
                changes.append({'run':label,'kind':kind,**{k:r[k] for k in keys if k in r}})
        for kind in ('interrupted.json','summary.json'):
            if (path/kind).exists() and not seen.get((label,kind)):
                seen[label,kind]=True
                changes.append({'run':label,'kind':kind})
    if changes:print(json.dumps({'at_utc':datetime.now(timezone.utc).isoformat(),'changes':changes}),flush=True)
    completion=ROOT/'dev/positive_thrust_prior_pilot001/comparison.json'
    if completion.exists():
        print(json.dumps({'dependency_completed':True,'comparison':json.loads(completion.read_text())}),flush=True)
        break
    time.sleep(10)
print(json.dumps({'watch_finished':True,'elapsed_wall_s':time.monotonic()-started}),flush=True)
