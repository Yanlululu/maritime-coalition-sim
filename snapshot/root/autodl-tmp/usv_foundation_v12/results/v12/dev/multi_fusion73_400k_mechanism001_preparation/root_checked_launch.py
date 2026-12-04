"""Start the fixed 32-case dev diagnostic only after the LR experiment exits."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, os, shutil, subprocess, sys, time
import psutil

root = Path('/root/autodl-tmp/usv_foundation_v12')
prior = root/'results/v12/dev/fusion_actor_lr_stability_diagnostic001'
training = root/'results/v12/main_training_attempt002'
prep = root/'results/v12/dev/multi_fusion73_400k_mechanism001_preparation'
out = root/'results/v12/dev/multi_fusion73_400k_mechanism001'
launcher = prep/'v12_multi400_mechanism_launch.py'
expected_launcher = '7984cbc51bb3373c8671f9ea00f9de50464723c5a7f853018c14917fa5ac906a'
def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4*1024*1024), b''): digest.update(chunk)
    return digest.hexdigest()
def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
def cpu_usage():
    return int(dict(line.split() for line in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())['usage_usec'])
def group_members(group):
    result = []
    for pid in psutil.pids():
        try:
            if os.getpgid(pid) == group: result.append(pid)
        except (ProcessLookupError, PermissionError): pass
    return result
def journal(value):
    with (prep/'resource_handoff_journal.jsonl').open('a') as stream:
        stream.write(json.dumps({'observed_at_utc':datetime.now(timezone.utc).isoformat(), **value})+'\n')
def guard_rows():
    path = training/'affinity_journal.jsonl'
    with path.open('rb') as stream:
        size = stream.seek(0,2)
        stream.seek(max(0,size-65536))
        lines = stream.read().splitlines()
    result = []
    for line in lines:
        try: result.append(json.loads(line))
        except json.JSONDecodeError: pass
    return result

receipt_path = prep/'root_launch_receipt.json'
if receipt_path.exists():
    print(json.dumps({'status':'ALREADY_LAUNCHED','receipt':str(receipt_path)}))
    raise SystemExit(0)
comparison_path = prior/'comparison.json'
if not comparison_path.is_file() or not json.loads(comparison_path.read_text()).get('complete'):
    print(json.dumps({'status':'WAITING_FOR_FIXED_LR_COMPARISON','new_world_steps':0}))
    raise SystemExit(0)
prior_group = int(json.loads((prior/'process_launch.json').read_text())['process_group'])
members = group_members(prior_group)
if members:
    print(json.dumps({'status':'WAITING_FOR_PRIOR_PROCESS_GROUP_EXIT','members':members,'new_world_steps':0}))
    raise SystemExit(0)
assert not out.exists(), 'Do not silently rerun an existing physical diagnostic'
assert sha(launcher) == expected_launcher
staged = json.loads((prep/'staging_receipt.json').read_text())
current_core = {str(p.relative_to(root)): sha(p)
                for folder in ('env','control') for p in sorted((root/folder).glob('*.py'))}
assert current_core == staged['unchanged_training_core']

# An active four-learner pool already aims at the same total CPU target.
# Reserve startup capacity inside that unchanged budget, rather than admit
# an extra worker above it or wait for an accidental sampling trough.
guard_receipt = json.loads((training/'resource_guard_reservation001/replacement_receipt.json').read_text())
assert sha(root/'scripts/training_affinity_guard.py') == guard_receipt['new_guard_sha256']
guard_pid = int(guard_receipt['new_pid'])
guard_args = Path(f'/proc/{guard_pid}/cmdline').read_bytes().split(b'\0')
assert str(training).encode() in guard_args and any(part.endswith(b'training_affinity_guard.py') for part in guard_args)
request_path = training/'diagnostic_cpu_reservation.json'
request_id = 'multi-fusion73-400k-mechanism001'
now = time.time()
request = json.loads(request_path.read_text()) if request_path.exists() else None
if request and request.get('expires_unix',0)>now and request.get('request_id')!=request_id:
    journal({'status':'OTHER_OWN_RESERVATION_PENDING','request_id':request.get('request_id')})
    print(json.dumps({'status':'WAITING_FOR_OTHER_OWN_RESERVATION','new_world_steps':0}))
    raise SystemExit(0)
if not request or request.get('request_id')!=request_id or request.get('expires_unix',0)<now+30:
    request = dict(schema='usv-training-cpu-reservation-v1',request_id=request_id,
                   reserved_cores=1.,created_unix=now,expires_unix=now+120.,consumer_out=str(out))
    temporary = request_path.with_name('diagnostic_cpu_reservation.multi400.tmp')
    with temporary.open('w') as stream: json.dump(request,stream,allow_nan=False)
    os.replace(temporary,request_path)
    journal({'status':'RESERVATION_REQUESTED','request':request})
reservation_observed = None
for _ in range(15):
    candidates = [row for row in guard_rows() if row.get('event')=='diagnostic_reservation_sample'
                  and row.get('request_id')==request_id and row.get('active') is True
                  and row.get('unix_time',0)>=request['created_unix']]
    if candidates:
        reservation_observed = candidates[-1]
        break
    time.sleep(1.)
if reservation_observed is None:
    journal({'status':'WAITING_FOR_GUARD_RESERVATION','request_id':request_id})
    print(json.dumps({'status':'WAITING_FOR_GUARD_RESERVATION','new_world_steps':0}))
    raise SystemExit(0)

before, began = cpu_usage(), time.monotonic()
per_cpu = psutil.cpu_percent(interval=2.0, percpu=True)
used_cores = (cpu_usage()-before)/1.e6/(time.monotonic()-began)
quota, period = Path('/sys/fs/cgroup/cpu.max').read_text().split()
quota_cores = int(quota)/int(period)
memory_current = int(Path('/sys/fs/cgroup/memory.current').read_text())
memory_limit = int(Path('/sys/fs/cgroup/memory.max').read_text())
headroom = min(memory_limit-memory_current, psutil.virtual_memory().available)/2**30
available = [cpu for cpu in (197,199) if cpu in os.sched_getaffinity(0) and cpu < len(per_cpu)]
assert available
cpu = min(available, key=lambda i: per_cpu[i])
resources = dict(used_cores=used_cores, quota_cores=quota_cores,
                 headroom_GiB=headroom, free_disk_GiB=shutil.disk_usage(root).free/2**30,
                 selected_cpu=cpu, selected_host_cpu_busy_percent=per_cpu[cpu])
if used_cores+1 > min(18., quota_cores-2.) or headroom < 4. or resources['free_disk_GiB'] < .25 or per_cpu[cpu] > 50.:
    journal({'status':'RESOURCE_WAIT','resources':resources,'request_id':request_id})
    print(json.dumps({'status':'RESOURCE_WAIT','resources':resources,'new_world_steps':0}))
    raise SystemExit(0)

intent = dict(status='START_REQUESTED', requested_at_utc=datetime.now(timezone.utc).isoformat(),
              planned_episodes=32, split='dev', workers=1, threads=1, device='cpu',
              launcher_sha256=expected_launcher, launch_helper_sha256=sha(Path(__file__)),
              prior_comparison_sha256=sha(comparison_path), prior_process_group_empty=True,
              cpu_reservation=request, observed_guard_reservation=reservation_observed,
              resource_observation=resources, training_core_unchanged=current_core,
              main_training_or_frozen_scene_changes=False, formal_acceptance_eligible=False)
write(prep/'root_launch_intent.json', intent)
env = {**os.environ, 'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
       'OPENBLAS_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1','PYTHONPATH':str(root)}
with (prep/'console.log').open('x') as console:
    process = subprocess.Popen([sys.executable,'-u',str(launcher),'--execute'], cwd=root,
                               env=env, stdout=console, stderr=subprocess.STDOUT,
                               start_new_session=True)
os.sched_setaffinity(process.pid, {cpu})
receipt = {**intent,'pid':process.pid,'process_group':process.pid}
write(receipt_path, receipt)
launched = time.time()
handoff = None
for _ in range(18):
    candidates = [row for row in guard_rows() if row.get('event')=='diagnostic_reservation_sample'
                  and row.get('request_id')==request_id and row.get('active') is True
                  and row.get('unix_time',0)-row.get('sample_interval_s',0)>=launched]
    if candidates:
        handoff = candidates[-1]
        break
    time.sleep(1.)
release_status = 'RESERVATION_EXPIRES_AUTOMATICALLY'
if handoff is not None and request_path.exists():
    current = json.loads(request_path.read_text())
    if current.get('request_id')==request_id:
        request_path.unlink()
        release_status = 'RESERVATION_RELEASED_AFTER_GUARD_SAMPLE'
journal({'status':release_status,'request_id':request_id,'guard_sample':handoff,
         'pid':process.pid,'process_group':process.pid})
print(json.dumps({'status':'STARTED','pid':process.pid,'process_group':process.pid,
                  'resources':resources,'reservation_status':release_status,'out':str(out)}))
