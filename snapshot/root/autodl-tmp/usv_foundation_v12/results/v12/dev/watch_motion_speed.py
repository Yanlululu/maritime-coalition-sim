"""Bounded, read-only foreground observer for the current own experiments."""
from pathlib import Path
from datetime import datetime,timezone
import json,time
ROOT=Path('/root/autodl-tmp/usv_foundation_v12/results/v12')
MOTION=ROOT/'dev/pure_observed_acceleration001';SPEED=ROOT/'dev/control_speed_replication001'
seen={};start=time.monotonic()
def last(p):
    if not p.exists():return None
    raw=p.read_bytes();lines=raw.splitlines()
    if not raw.endswith(b'\n'):lines=lines[:-1]
    return json.loads(lines[-1]) if lines else None
while time.monotonic()-start<3600:
    changes=[]
    for name,p in [('motion',MOTION/'observed_motion/run/validation.jsonl')]+[(str(seed),ROOT/f'main_training_attempt003/fusion_seed_{seed}/averaged_validation.jsonl') for seed in (41,73,109)]:
        row=last(p)
        if row and row['step']!=seen.get(name):
            seen[name]=row['step'];changes.append(dict(run=name,**{k:row[k] for k in ('step','episodes','successes','collisions','timeouts') if k in row}))
    for d in (MOTION,SPEED):
        for f in ('comparison.json','summary.json','interrupted.json'):
            p=d/f;key=(d.name,f)
            if p.exists() and key not in seen:seen[key]=True;changes.append(dict(run=d.name,file=f,value=json.loads(p.read_text())))
    if changes:print(json.dumps(dict(at_utc=datetime.now(timezone.utc).isoformat(),changes=changes)),flush=True)
    time.sleep(20)
print(json.dumps(dict(observer_finished=True,elapsed_s=time.monotonic()-start)),flush=True)
