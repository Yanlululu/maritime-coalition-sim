"""Bounded read-only foreground monitor of the still-running scientific jobs."""
from pathlib import Path
from datetime import datetime,timezone
import json,time
ROOT=Path('/root/autodl-tmp/usv_foundation_v12/results/v12')
PURE=ROOT/'dev/pure_angular_geometry_pair001'
paths={f'fusion_{s}':ROOT/f'main_training_attempt003/fusion_seed_{s}' for s in (41,73,109)}
paths['pure_observed_geometry']=PURE/'observed_geometry/run'
keys=('step','SAC_updates','successes','collisions','timeouts','episodes','safe_successes','confirmed_targets','reinforcements','constraint_violations')
seen={}
def last(path,event=None):
    if not path.is_file():return None
    raw=path.read_bytes();lines=raw.splitlines()
    if not raw.endswith(b'\n'):lines=lines[:-1]
    for line in reversed(lines):
        row=json.loads(line)
        if event is None or row.get('event')==event:return row
started=time.monotonic()
while time.monotonic()-started<3600:
    changes=[]
    for label,path in paths.items():
        for kind in ('progress','validation','averaged_validation','multi_validation'):
            row=last(path/('train.jsonl' if kind=='progress' else f'{kind}.jsonl'),'progress' if kind=='progress' else None)
            step=None if row is None else row['step']//10000 if kind=='progress' else row['step']
            if row is not None and step!=seen.get((label,kind)):
                seen[label,kind]=step
                changes.append(dict(run=label,kind=kind,**{k:row[k] for k in keys if k in row}))
    for name in ('interrupted.json','comparison.json'):
        path=PURE/name
        if path.exists() and not seen.get(name):
            seen[name]=True;row=json.loads(path.read_text())
            changes.append(dict(run='pure_angular_pair',kind=name,content=row))
    if changes:print(json.dumps(dict(at_utc=datetime.now(timezone.utc).isoformat(),changes=changes)),flush=True)
    time.sleep(15)
print(json.dumps(dict(watch_finished=True,elapsed_wall_s=time.monotonic()-started)),flush=True)
