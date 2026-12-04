from pathlib import Path
from datetime import datetime,timezone
import base64,hashlib,json,os,subprocess,sys,time,xml.etree.ElementTree as ET

ROOT=Path('/root/autodl-tmp/usv_foundation_v12')
OUT=ROOT/'results/v12/checks/direct_physical_evidence001'
FILES=('evaluate_foundation.py','scripts/audit_release_evidence.py','data/evaluation.schema.json',
       'data/README.md','tests/test_v12_data_gates.py','RESEARCH_PLAN.md')
if 'PAYLOAD' not in globals():
    PAYLOAD=json.loads(Path(__file__).with_name('deployment_payload.json').read_text())
    PROGRAM_SOURCE=Path(__file__).read_text()
def now():return datetime.now(timezone.utc).isoformat()
def digest(raw):return hashlib.sha256(raw).hexdigest()
def write_json(path,data):
    with path.open('x',encoding='utf8') as stream:json.dump(data,stream,indent=2,allow_nan=False)
def core_snapshot():
    result={}
    for folder in ('env','control'):
        for path in sorted((ROOT/folder).rglob('*')):
            if path.is_symlink():raise ValueError('Unexpected linked core path: '+str(path))
            if path.is_file():result[path.relative_to(ROOT).as_posix()]=digest(path.read_bytes())
    return result
def mapping_digest(mapping):return digest(json.dumps(mapping,sort_keys=True,separators=(',',':')).encode())

assert set(PAYLOAD['files'])==set(FILES), 'Deployment allowlist changed'
assert not OUT.exists(), 'Never overwrite a previous deployment receipt'
old={};new={}
for name in FILES:
    path=ROOT/name
    assert path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(ROOT),name
    raw=path.read_bytes();expected=PAYLOAD['files'][name]['expected_deployed_sha256']
    assert expected is None or digest(raw)==expected,'Remote preimage changed: '+name
    incoming=base64.b64decode(PAYLOAD['files'][name]['source_base64'])
    assert digest(incoming)==PAYLOAD['files'][name]['sha256'] and len(incoming)==PAYLOAD['files'][name]['bytes']
    old[name]=raw;new[name]=incoming
core_before=core_snapshot()
OUT.mkdir(parents=True)
write_json(OUT/'deployment_payload.json',PAYLOAD)
(OUT/'deployment_program.py').write_text(PROGRAM_SOURCE,encoding='utf8')
for name,raw in old.items():
    path=OUT/'old'/name;path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as stream:stream.write(raw)
intent={'schema':PAYLOAD['schema'],'started_at_utc':now(),'selected_files':list(FILES),
    'five_reviewed_preimages_match':True,'source_capture_at_utc':PAYLOAD['captured_at_utc'],
    'old_sha256':{name:digest(raw) for name,raw in old.items()},
    'new_sha256':{name:digest(raw) for name,raw in new.items()},
    'core_before_sha256':core_before,'core_snapshot_scope':'Every regular file recursively under env/ and control/, including existing bytecode caches; no exclusions',
    'historical_episode_files_touched':False,'training_processes_changed':False}
write_json(OUT/'deployment_intent.json',intent)
staged={};replaced=[]
try:
    for name,raw in new.items():
        original=ROOT/name;temporary=original.with_name(original.name+'.direct-evidence-'+str(os.getpid())+'.tmp')
        with temporary.open('xb') as stream:stream.write(raw)
        os.chmod(temporary,original.stat().st_mode & 0o777)
        staged[name]=temporary
    with (OUT/'deployment_operations.jsonl').open('x',encoding='utf8') as operations:
        for name in FILES:
            assert digest((ROOT/name).read_bytes())==intent['old_sha256'][name],'Source changed during deployment: '+name
            os.replace(staged[name],ROOT/name);replaced.append(name)
            assert digest((ROOT/name).read_bytes())==intent['new_sha256'][name]
            operations.write(json.dumps({'file':name,'new_sha256':intent['new_sha256'][name],'at_utc':now()})+'\n');operations.flush()
    core_after_deploy=core_snapshot()
    assert core_before==core_after_deploy,'env/control changed during deployment'
    write_json(OUT/'deployment_receipt.json',{**intent,'completed_at_utc':now(),'status':'DEPLOYED',
        'core_after_deploy_sha256':core_after_deploy,'core_unchanged_during_deployment':True})
    command=[sys.executable,'-X','utf8','-m','pytest',
        'tests/test_v12_data_gates.py::test_missing_interfaces_and_evidence_fail_closed','-q',
        '--junitxml',str(OUT/'pytest-junit.xml')]
    child_env=os.environ.copy()
    child_env.update(PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    start=now();clock=time.monotonic()
    completed=subprocess.run(command,cwd=ROOT,env=child_env,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    elapsed=time.monotonic()-clock
    (OUT/'pytest.stdout.log').write_bytes(completed.stdout);(OUT/'pytest.stderr.log').write_bytes(completed.stderr)
    core_after_test=core_snapshot()
    suites=[]
    if (OUT/'pytest-junit.xml').exists():
        tree=ET.parse(OUT/'pytest-junit.xml').getroot()
        suites=[tree] if tree.tag=='testsuite' else list(tree.iter('testsuite'))
    counts={name:sum(int(s.get(name,'0')) for s in suites) for name in ('tests','failures','errors','skipped')}
    counts['passed']=counts['tests']-counts['failures']-counts['errors']-counts['skipped']
    all_core_equal=core_before==core_after_deploy==core_after_test
    source_after={name:digest((ROOT/name).read_bytes()) for name in FILES}
    passed=completed.returncode==0 and counts=={'tests':1,'failures':0,'errors':0,'skipped':0,'passed':1} and all_core_equal and source_after==intent['new_sha256']
    receipt={'schema':'usv-direct-physical-evidence-remote-check-v1','started_at_utc':start,'completed_at_utc':now(),
        'command':command,'exit_code':completed.returncode,'wall_seconds':elapsed,'junit_counts':counts,
        'passed':passed,'selected_source_sha256':source_after,
        'stdout_sha256':digest(completed.stdout),'stderr_sha256':digest(completed.stderr),
        'junit_sha256':digest((OUT/'pytest-junit.xml').read_bytes()) if suites else None,
        'core_before_sha256':core_before,'core_after_deploy_sha256':core_after_deploy,'core_after_test_sha256':core_after_test,
        'all_env_control_files_unchanged':all_core_equal,'core_file_count':len(core_before),
        'core_manifest_sha256':mapping_digest(core_before),'core_snapshot_scope':intent['core_snapshot_scope'],
        'scope':'One existing synthetic serialization/audit contract test; no World step, evaluation, model training, or historical episode rewrite',
        'historical_episode_files_touched':False,'training_processes_changed':False,'bytecode_writes_disabled_for_test':True}
    write_json(OUT/'remote_test_receipt.json',receipt)
    inventory={p.relative_to(OUT).as_posix():{'bytes':p.stat().st_size,'sha256':digest(p.read_bytes())}
        for p in sorted(OUT.rglob('*')) if p.is_file()}
    write_json(OUT/'ARTIFACTS.json',{'files':inventory,'passed':passed,'source_and_core_receipts':'remote_test_receipt.json'})
    print(json.dumps({'archive':str(OUT),'passed':passed,'exit_code':completed.returncode,'junit_counts':counts,
        'core_files':len(core_before),'all_env_control_files_unchanged':all_core_equal,'core_manifest_sha256':mapping_digest(core_before),
        'deployment_receipt_sha256':digest((OUT/'deployment_receipt.json').read_bytes()),
        'remote_test_receipt_sha256':digest((OUT/'remote_test_receipt.json').read_bytes()),
        'artifact_manifest_sha256':digest((OUT/'ARTIFACTS.json').read_bytes()),'new_sha256':source_after,
        'stdout':completed.stdout.decode('utf8',errors='replace'),'stderr':completed.stderr.decode('utf8',errors='replace')}))
    raise SystemExit(0 if passed else 2)
except BaseException as exc:
    if not isinstance(exc,SystemExit) or exc.code not in (0,2):
        write_json(OUT/'deployment_failure.json',{'at_utc':now(),'error':type(exc).__name__+': '+str(exc),'replaced_files':replaced,
            'core_after_failure_sha256':core_snapshot(),'historical_episode_files_touched':False})
    raise
