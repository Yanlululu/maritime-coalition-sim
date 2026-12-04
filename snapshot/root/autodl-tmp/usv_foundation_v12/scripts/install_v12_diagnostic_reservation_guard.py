"""Replace only the verified task CPU guard; preserve its source and checks."""
from pathlib import Path
import hashlib, json, os, signal, subprocess, sys, time

project=Path('/root/autodl-tmp/usv_foundation_v12')
root=project/'results/v12/main_training_attempt002'
script=project/'scripts/training_affinity_guard.py'
pending=project/'scripts/training_affinity_guard.pending_reservation.py'
checks_path=project/'scripts/training_affinity_guard.reservation_checks.json'
archive=root/'resource_guard_reservation001'
old_sha='a9fd3c80fd58f1788f499121cc152de7b0854c1510ad57483157c9f3a1d20c47'
new_sha='0a163cb766f980a82fce32e182b1af44a03d5319055967b3824a57f068cd1b93'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):
    with path.open('x') as stream:
        json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
def core():
    return {p.relative_to(project).as_posix():sha(p) for folder in ('env','control')
            for p in sorted((project/folder).glob('*.py'))}

protocol=json.loads((root/'resource_protocol.json').read_text())
assert protocol['target_cores']==17 and protocol['cpu_quota_cores']==20 and protocol['concurrency_limit']==4
before=core()
assert before==protocol['source_sha256']
assert sha(script)==old_sha and sha(pending)==new_sha
checks=json.loads(checks_path.read_text())
assert checks['passed'] is True and checks['prepared_sha256']==new_sha and checks['preimage_sha256']==old_sha
assert checks['simulation_steps']==0 and checks['affinity_calls']==0
assert all(row['passed'] is True for row in checks['pure_function_and_mocked_reader_cases'])
guards=[]
for entry in Path('/proc').iterdir():
    if not entry.name.isdigit():continue
    try:argv=(entry/'cmdline').read_bytes().split(b'\0')
    except (FileNotFoundError,ProcessLookupError):continue
    if str(script).encode() in argv and str(root).encode() in argv:
        guards.append(int(entry.name))
assert guards==[818075],guards
assert not (root/'diagnostic_cpu_reservation.json').exists()
archive.mkdir(exist_ok=False)
(archive/'previous_guard.py').write_bytes(script.read_bytes())
(archive/'new_guard.py').write_bytes(pending.read_bytes())
(archive/'function_checks.json').write_bytes(checks_path.read_bytes())
(archive/'install_helper.py').write_bytes(Path(__file__).read_bytes())
os.replace(pending,script)
os.kill(guards[0],signal.SIGTERM)  # Verified supervisor PID only; no learner or other group.
time.sleep(.5)
with (archive/'console.log').open('x') as console:
    child=subprocess.Popen([sys.executable,'-u',str(script),'--training-root',str(root),'--target-cores','18'],
                           cwd=project,stdout=console,stderr=subprocess.STDOUT,start_new_session=True)
time.sleep(1.)
assert child.poll() is None and core()==before and sha(script)==new_sha
receipt=dict(event='diagnostic_cpu_reservation_guard_installed',unix_time=time.time(),
             previous_pid=guards[0],new_pid=child.pid,previous_guard_sha256=old_sha,new_guard_sha256=new_sha,
             target_cores=18,maximum_own_pool=8,unchanged_manager_target_cores=17,
             initial_protocol_sha256=sha(root/'resource_protocol.json'),
             checks_sha256=sha(archive/'function_checks.json'),install_helper_sha256=sha(Path(__file__)),
             reason='Reserve inside the unchanged total CPU budget before admitting an additional task-owned diagnostic.',
             training_core_unchanged=True,learner_processes_interrupted=False,other_research_processes_changed=False)
write(archive/'replacement_receipt.json',receipt)
with (root/'resource_adjustments.jsonl').open('a') as stream:stream.write(json.dumps(receipt)+'\n')
print(json.dumps(receipt))
