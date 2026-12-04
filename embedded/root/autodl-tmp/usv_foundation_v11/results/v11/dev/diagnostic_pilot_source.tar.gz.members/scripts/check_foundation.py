"""Run requested full pytest and functional smoke, preserving actual evidence."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'results/foundation/checks')
    p.add_argument('--checkpoint',type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    smoke=[sys.executable,'-X','utf8','scripts/smoke_foundation.py','--out',str(a.out/'smoke')]
    if a.checkpoint: smoke+=['--checkpoint',str(a.checkpoint)]
    commands=[('pytest',[sys.executable,'-X','utf8','-m','pytest','-q']),('smoke',smoke)]
    records=[]
    for name,command in commands:
        path=a.out/(name+'.log')
        with path.open('w',encoding='utf8') as stream:
            result=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        row=dict(name=name,command=subprocess.list2cmdline(command),exit_code=result.returncode,
                 executed=True,log=path.name,log_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                 finished_at_utc=datetime.now(timezone.utc).isoformat())
        records.append(row);print(json.dumps(row),flush=True)
    (a.out/'actual_checks.json').write_text(json.dumps({'schema':'usv-foundation-checks-v1','checks':records},indent=2)+'\n',encoding='utf8')
    return int(any(row['exit_code'] for row in records))


if __name__=='__main__': raise SystemExit(main())
