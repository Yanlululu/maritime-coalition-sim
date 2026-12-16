"""Run requested full pytest and functional smoke, preserving actual evidence."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET
ROOT = Path(__file__).resolve().parents[1]


def tested_source_hashes():
    result = {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for folder in ('env','control','scheduling','data','tests','scripts')
            for path in sorted((ROOT/folder).rglob('*.py'))}
    for path in sorted(ROOT.glob('*.py')):
        result[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    upstream=ROOT/'baselines/attention_upstream'
    for path in sorted(upstream.rglob('*')):
        if path.is_file() and (path.suffix=='.py' or path.name=='provenance.json'):
            result[path.relative_to(ROOT).as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def junit_counts(path):
    cases = list(ET.parse(path).getroot().iter('testcase'))
    counts = dict(collected=len(cases), failed=sum(case.find('failure') is not None for case in cases),
                  errors=sum(case.find('error') is not None for case in cases), skipped=sum(case.find('skipped') is not None for case in cases))
    counts['passed'] = counts['collected'] - counts['failed'] - counts['errors'] - counts['skipped']
    counts['lean_gate_passed'] = 40 <= counts['collected'] <= 60 and counts['passed'] == counts['collected']
    return counts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'results/foundation/checks')
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--sadcher-source-root',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    child_env = os.environ.copy()
    child_env['SADCHER_SOURCE_ROOT'] = str(a.sadcher_source_root.resolve())
    source_before = tested_source_hashes()
    smoke=[sys.executable,'-X','utf8','scripts/smoke_foundation.py','--out',str(a.out/'smoke'),'--sadcher-source-root',str(a.sadcher_source_root)]
    if a.checkpoint: smoke+=['--checkpoint',str(a.checkpoint)]
    junit=a.out/'pytest-junit.xml'
    commands=[('pytest',[sys.executable,'-X','utf8','-m','pytest','-q','--junitxml',str(junit.resolve())]),('smoke',smoke)]
    records=[]
    for name,command in commands:
        path=a.out/(name+'.log')
        with path.open('w',encoding='utf8') as stream:
            result=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,env=child_env)
        row=dict(name=name,command=subprocess.list2cmdline(command),exit_code=result.returncode,
                 executed=True,log=path.name,log_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                 finished_at_utc=datetime.now(timezone.utc).isoformat())
        if name == 'pytest':
            row.update(junit=junit.name, junit_sha256=hashlib.sha256(junit.read_bytes()).hexdigest() if junit.exists() else None,
                       test_counts=junit_counts(junit) if junit.exists() else {},
                       scope='v1.2 lean core only; archived suites are not collected')
        if name == 'smoke':
            smoke_json = a.out/'smoke/smoke.json'
            row.update(smoke_json='smoke/smoke.json', smoke_sha256=hashlib.sha256(smoke_json.read_bytes()).hexdigest() if smoke_json.is_file() else None)
        records.append(row);print(json.dumps(row),flush=True)
    unchanged = source_before == tested_source_hashes()
    (a.out/'actual_checks.json').write_text(json.dumps({'schema':'usv-foundation-checks-v1','checks':records,
        'tested_source_sha256':source_before,'source_unchanged_during_checks':unchanged},indent=2)+'\n',encoding='utf8')
    return int(not unchanged or any(row['exit_code'] or (row['name']=='pytest' and not row.get('test_counts',{}).get('lean_gate_passed')) for row in records))


if __name__=='__main__': raise SystemExit(main())
