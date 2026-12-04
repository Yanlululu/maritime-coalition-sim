"""Start the fixed 32-case dev diagnostic only after the LR experiment exits."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, os, shutil, subprocess, sys, time
import psutil

root = Path('/root/autodl-tmp/usv_foundation_v12')
prior = root/'results/v12/dev/fusion_actor_lr_stability_diagnostic001'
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
    print(json.dumps({'status':'RESOURCE_WAIT','resources':resources,'new_world_steps':0}))
    raise SystemExit(0)

intent = dict(status='START_REQUESTED', requested_at_utc=datetime.now(timezone.utc).isoformat(),
              planned_episodes=32, split='dev', workers=1, threads=1, device='cpu',
              launcher_sha256=expected_launcher, launch_helper_sha256=sha(Path(__file__)),
              prior_comparison_sha256=sha(comparison_path), prior_process_group_empty=True,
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
print(json.dumps({'status':'STARTED','pid':process.pid,'process_group':process.pid,
                  'resources':resources,'out':str(out)}))
