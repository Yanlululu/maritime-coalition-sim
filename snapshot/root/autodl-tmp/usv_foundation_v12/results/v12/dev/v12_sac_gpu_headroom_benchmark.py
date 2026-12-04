"""Bounded backend benchmark on private copies, never a policy experiment."""
from pathlib import Path
from datetime import datetime, timezone
import copy
import gc
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time

ROOT = Path('/root/autodl-tmp/usv_foundation_v12')
OUT = ROOT / 'results/v12/dev/sac_gpu_headroom_benchmark001'
SOURCE = ROOT / 'results/v12/main_training_attempt002/sac_seed_41/lower.pt'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
now = lambda: datetime.now(timezone.utc).isoformat()
GIB = 2**30
OUT.mkdir(exist_ok=False)
os.sched_setaffinity(0, {192, 193})
os.environ.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1',
                  CUBLAS_WORKSPACE_CONFIG=':4096:8', CUDA_VISIBLE_DEVICES='0')


def write(name, value):
    with (OUT / name).open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def gpu():
    output = subprocess.check_output(['nvidia-smi',
        '--query-gpu=utilization.gpu,memory.used,memory.total',
        '--format=csv,noheader,nounits'], text=True).strip().splitlines()
    util, used, total = map(int, output[0].split(','))
    return dict(utilization_percent=util, used_MiB=used, total_MiB=total)


def memory():
    return int(Path('/sys/fs/cgroup/memory.max').read_text()) - int(Path('/sys/fs/cgroup/memory.current').read_text())


def cpu_usage():
    return int(dict(line.split() for line in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())['usage_usec']) / 1e6


protocol = dict(at_utc=now(), harness_sha256=sha(__file__), cpus=[192, 193],
    devices=['cpu', 'cuda:0'], private_optimizer_updates_per_device=110,
    warmup_updates_per_device=10, measured_updates_per_device=100,
    inference_calls_per_device=200, inference_vessels=9, batch_size=256,
    World_steps=0, main_optimizer_updates=0, BC_updates=0,
    scientific_training=False, checkpoint_saved=False, source=str(SOURCE),
    source_sha256=sha(SOURCE), resource_limits=dict(min_available_RAM_GiB=4,
        min_GPU_free_MiB=6144, max_preexisting_GPU_utilization_percent=20,
        max_total_CPU_cores=18, min_remaining_GPU_free_MiB=4096),
    source_files={name: sha(ROOT / name) for name in ('control/sac.py', 'control/observations.py')},
    interpretation='Timing only; different backend RNG draws and updated private weights are not a controlled efficacy comparison. No physical experiment or production checkpoint is modified.')
assert protocol['source_sha256'] == 'fc2f8e789c1ea34f05ee5b393dbe64ce3349eaa7ad4ae5a1b487de43308e865a'
write('protocol.json', protocol)
a, t = cpu_usage(), time.monotonic()
time.sleep(2)
admission = dict(at_utc=now(), used_CPU_cores=(cpu_usage()-a)/(time.monotonic()-t),
    available_RAM_bytes=memory(), GPU=gpu())
write('admission.json', admission)
g = admission['GPU']
if not (admission['available_RAM_bytes'] >= 4*GIB and admission['used_CPU_cores']+2 <= 18
        and g['total_MiB']-g['used_MiB'] >= 6144 and g['utilization_percent'] <= 20):
    write('not_run.json', dict(reason='Shared resource admission failed', at_utc=now()))
    print(json.dumps(dict(not_run=True, admission=admission)))
    sys.exit(0)

sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from control.sac import SharedSAC
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
if not torch.cuda.is_available():
    write('not_run.json', dict(reason='CUDA unavailable in the project runtime', torch_version=torch.__version__))
    print(json.dumps(dict(not_run=True, CUDA_available=False)))
    sys.exit(0)

checkpoint = torch.load(SOURCE, map_location='cpu', weights_only=True, mmap=True)
assert checkpoint['step'] == 600000 and checkpoint['imitation_updates'] == 0
replay = checkpoint['replay']
arrays = [np.asarray(replay[key]) for key in ('state', 'action', 'reward', 'successor', 'terminal')]
records = []
for device in protocol['devices']:
    if device.startswith('cuda'):
        before = gpu()
        if before['total_MiB']-before['used_MiB'] < 6144 or before['utilization_percent'] > 20:
            write('interrupted.json', dict(reason='GPU resources changed before allocation', GPU=before))
            sys.exit(0)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.manual_seed_all(12604)
    config = copy.deepcopy(checkpoint['config'])
    config['device'] = device
    torch.manual_seed(12604)
    sac = SharedSAC(config)
    sac.restore(copy.deepcopy(checkpoint['training']))
    initial_updates = sac.updates
    rng = np.random.default_rng(12604)
    timings = []
    for i in range(110):
        start = time.perf_counter()
        indices = rng.integers(0, replay['size'], size=256)
        batch = tuple(torch.as_tensor(array[indices], device=device) for array in arrays)
        result = sac.update(batch)
        if device.startswith('cuda'):
            torch.cuda.synchronize()
        if i >= 10:
            timings.append(time.perf_counter()-start)
        assert all(math.isfinite(v) for v in result.values())
    assert sac.updates-initial_updates == 110
    inference = []
    for _ in range(200):
        start = time.perf_counter()
        sac.actor.behavior(arrays[0][:9], explore=False)
        inference.append(time.perf_counter()-start)
    record = dict(device=device, measured_updates=100, private_optimizer_updates=110,
        mean_update_seconds=statistics.mean(timings), median_update_seconds=statistics.median(timings),
        update_seconds=timings, mean_inference_seconds=statistics.mean(inference),
        inference_calls=200, available_RAM_bytes=memory())
    if device.startswith('cuda'):
        record.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(), GPU_after=gpu())
        assert record['GPU_after']['total_MiB']-record['GPU_after']['used_MiB'] >= 4096
    records.append(record)
    del sac, batch, result
    gc.collect()
    if device.startswith('cuda'):
        torch.cuda.empty_cache()
assert sha(SOURCE) == protocol['source_sha256']
write('summary.json', dict(at_utc=now(), protocol_sha256=sha(OUT/'protocol.json'), records=records,
    torch_version=torch.__version__, cuda_version=torch.version.cuda, World_steps=0,
    main_optimizer_updates=0, total_private_benchmark_updates=220, checkpoint_saved=False,
    formal_evaluation=False, efficacy_claim=False))
print(json.dumps(dict(records=[{k: v for k, v in r.items() if k != 'update_seconds'} for r in records],
    summary_sha256=sha(OUT/'summary.json'))))
