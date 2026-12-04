"""Credential scan that reports locations only, never matched secret text."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess

RULES = {
    'github_classic': re.compile(r'gh[pousr]_[A-Za-z0-9]{30,}'),
    'github_fine_grained': re.compile(r'github_pat_[A-Za-z0-9_]{30,}'),
    'api_secret': re.compile(r'\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{24,}'),
    'private_key': re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
    'credential_in_url': re.compile(r'https?://[^/\s:@]+:[^/@\s]+@'),
    'literal_password': re.compile(r'(?i)(?:password|passwd)\s*[:=]\s*[\x22\x27][A-Za-z0-9!@#$%^&*_-]{8,}[\x22\x27]'),
}
SUFFIXES = {'.py','.json','.jsonl','.log','.md','.txt','.toml','.yaml','.yml','.ini','.cfg','.sh','.ps1','.csv'}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--git',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();root=a.root.resolve()
    if a.git:
        names=subprocess.check_output(['git','-C',str(root),'ls-files','-z','--cached','--others','--exclude-standard'])
        files=sorted({root/x.decode('utf8') for x in names.split(b'\0') if x})
    else:
        files=sorted(p for p in root.rglob('*') if p.is_file() and not any(x in ('.git','.venv','__pycache__','.pytest_cache') for x in p.parts))
    findings=[];checked=0
    for path in files:
        if not path.is_file() or path.suffix.lower() not in SUFFIXES:
            continue
        text=path.read_text(encoding='utf-8-sig',errors='replace');checked+=1
        for name,pattern in RULES.items():
            if pattern.search(text): findings.append({'file':str(path.relative_to(root)),'rule':name})
    if a.git:
        diff=subprocess.check_output(['git','-C',str(root),'diff','--no-ext-diff','HEAD'],text=True,encoding='utf8')
        for name,pattern in RULES.items():
            if pattern.search(diff):findings.append({'file':'git diff HEAD','rule':name})
    result={'executed_at_utc':datetime.now(timezone.utc).isoformat(),'files_checked':checked,
            'git_diff_checked':a.git,'findings':findings,'status':'PASS' if not findings else 'FAIL',
            'scope':'Known credential formats and quoted literal passwords; matched values are never output'}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result))
    return bool(findings)


if __name__=='__main__':raise SystemExit(main())
