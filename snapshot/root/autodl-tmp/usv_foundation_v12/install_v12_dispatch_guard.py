"""Replace only the owned CPU guard after preserving its exact source/evidence."""
from pathlib import Path
import hashlib
import json
import os
import signal
import subprocess
import sys
import time

project=Path('/root/autodl-tmp/usv_foundation_v12')
root=project/'results/v12/main_training_attempt002'
script=project/'scripts/training_affinity_guard.py'
pending=project/'scripts/training_affinity_guard.pending_queue.py'
archive=root/'resource_guard_dispatch001'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):
    with path.open('x',encoding='utf-8') as stream:
        json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
def core():
    return {p.relative_to(project).as_posix():sha(p) for folder in ('env','control')
            for p in sorted((project/folder).glob('*.py'))}
protocol=json.loads((root/'resource_protocol.json').read_text())
assert protocol['target_cores']==17 and protocol['cpu_quota_cores']==20
assert protocol['concurrency_limit']==4
before=core();assert before==protocol['source_sha256']
events=[json.loads(line) for line in (root/'resource_journal.jsonl').read_text().splitlines()]
exit_time=next(row['unix_time'] for row in reversed(events)
               if row.get('event')=='job_exit' and row.get('mode')=='fusion' and row.get('seed')==73 and row['returncode']==0)
stalled=[row for row in events if row.get('event')=='resource' and row['unix_time']>=exit_time
         and len(row['active_jobs'])<4 and row['used_cores']+2>17]
assert len(stalled)>=3
old_guard=[]
for entry in Path('/proc').iterdir():
    if not entry.name.isdigit():continue
    try:argv=(entry/'cmdline').read_bytes().split(b'\0')
    except (FileNotFoundError,ProcessLookupError):continue
    owned=(str(script).encode() in argv or
           (b'scripts/training_affinity_guard.py' in argv and (entry/'cwd').resolve()==project))
    if owned and str(root).encode() in argv:old_guard.append(int(entry.name))
assert old_guard==[679329],old_guard
archive.mkdir(exist_ok=False)
(archive/'previous_guard.py').write_bytes(script.read_bytes())
(archive/'new_guard.py').write_bytes(pending.read_bytes())
(archive/'install_helper.py').write_bytes(Path(__file__).read_bytes())
write(archive/'stalled_dispatch_evidence.json',{'resources':stalled,'original_protocol':protocol,
      'guard_pid':old_guard[0],'selected_guard_only':True,'training_core_sha256':before})
write(archive/'local_function_checks.json',{'cases_passed':7,'scope':'pure dispatch_target branches',
      'cases':['full slots','pending and free slot','insufficient memory','memory stop','failed job','no active group','no pending job'],
      'new_guard_sha256':sha(pending),'world_steps':0,'optimizer_updates':0})
new_source=sha(pending)
os.replace(pending,script)
assert sha(script)==new_source
os.kill(old_guard[0],signal.SIGTERM)  # only this supervisor PID, never a learner group
time.sleep(.5)
with (archive/'console.log').open('x') as console:
    child=subprocess.Popen([sys.executable,'-u',str(script),'--training-root',str(root),'--target-cores','18'],
                           cwd=project,stdout=console,stderr=subprocess.STDOUT,start_new_session=True)
time.sleep(1)
assert child.poll() is None
assert core()==before
receipt={'event':'resource_guard_dispatch_reservation','unix_time':time.time(),
    'previous_guard_pid':old_guard[0],'guard_pid':child.pid,'quota_cores':20,'steady_target_cores':18,
    'manager_target_cores':17,'pending_slot_target_cores':14.75,'maximum_main_pool_cores':8,
    'reason':'Three or more measured empty-slot checks were blocked by usage+2>17 while the steady guard targets18; reserve startup margin only while an eligible authorized job is pending.',
    'previous_source_sha256':sha(archive/'previous_guard.py'),'new_source_sha256':new_source,
    'install_helper_sha256':sha(Path(__file__)),'training_core_unchanged':True,
    'learner_processes_interrupted':False,'other_research_processes_changed':False,
    'original_protocol_sha256':sha(root/'resource_protocol.json')}
write(archive/'replacement_receipt.json',receipt)
with (root/'resource_adjustments.jsonl').open('a') as stream:
    stream.write(json.dumps(receipt)+'\n')
print(json.dumps(receipt))
