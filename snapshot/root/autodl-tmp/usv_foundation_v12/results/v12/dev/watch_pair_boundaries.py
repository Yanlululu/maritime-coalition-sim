"""Read-only foreground observer, bounded to one hour and reporting changes."""
from pathlib import Path
from datetime import datetime,timezone
import json,time
ROOT=Path('/root/autodl-tmp/usv_foundation_v12/results/v12/dev')
CRITIC=ROOT/'effective_action_critic_pair001'
PURE=ROOT/'pure_angular_geometry_pair001'
seen={}
def last(path):
    if not path.exists():return None
    raw=path.read_bytes();lines=raw.splitlines()
    if not raw.endswith(b'\n'):lines=lines[:-1]
    return json.loads(lines[-1]) if lines else None
started=time.monotonic()
while time.monotonic()-started<3600:
    changed=[]
    for arm in ('masked_effective_action','observed_effective_action'):
        row=last(CRITIC/arm/'validation.jsonl')
        if row and row['local_step']!=seen.get(arm):
            seen[arm]=row['local_step'];changed.append(dict(run=arm,validation=row))
        error=CRITIC/arm/'stderr.log'
        if error.exists() and error.stat().st_size and not seen.get((arm,'error')):
            seen[arm,'error']=True;changed.append(dict(run=arm,stderr=error.read_text()[-1800:]))
    for directory in (CRITIC,PURE):
        for filename in ('comparison.json','interrupted.json'):
            path=directory/filename;key=(directory.name,filename)
            if path.exists() and key not in seen:
                seen[key]=True;changed.append(dict(run=directory.name,kind=filename,content=json.loads(path.read_text())))
    if changed:print(json.dumps(dict(at_utc=datetime.now(timezone.utc).isoformat(),changes=changed)),flush=True)
    if all((d/'comparison.json').exists() or (d/'interrupted.json').exists() for d in (CRITIC,PURE)):break
    time.sleep(15)
print(json.dumps(dict(observer_finished=True,elapsed_wall_s=time.monotonic()-started)),flush=True)
