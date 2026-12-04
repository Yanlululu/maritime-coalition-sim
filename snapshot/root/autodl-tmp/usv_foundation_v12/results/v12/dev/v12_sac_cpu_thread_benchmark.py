#!/usr/bin/env python3
"""Bounded CPU kernel benchmark; no world steps and no updated model is saved."""
from pathlib import Path
from datetime import datetime,timezone
import copy,gc,hashlib,io,json,os,random,resource,statistics,sys,time

PROJECT=Path('/root/autodl-tmp/usv_foundation_v12')
OUT=PROJECT/'results/v12/dev/sac_cpu_thread_benchmark001'
SOURCE=PROJECT/'results/v12/main_training_attempt002/sac_seed_41/lower.pt'
if OUT.exists():raise RuntimeError(f'Refusing to overwrite benchmark evidence: {OUT}')
OUT.mkdir()
GIB=1024**3

def memory():
    rows={line.split(':')[0]:int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if ':' in line}
    result=dict(host_available_bytes=rows['MemAvailable'],host_total_bytes=rows['MemTotal'])
    cg=Path('/sys/fs/cgroup')
    if (cg/'memory.max').exists() and (cg/'memory.current').exists():
        value=(cg/'memory.max').read_text().strip()
        result['cgroup_current_bytes']=int((cg/'memory.current').read_text())
        result['cgroup_limit_bytes']=int(value) if value!='max' else None
    margin=result['host_available_bytes']
    if result.get('cgroup_limit_bytes') is not None:
        margin=min(margin,result['cgroup_limit_bytes']-result['cgroup_current_bytes'])
    result['effective_available_bytes']=margin
    result['process_max_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    return result

def cpu_ticks():
    result={}
    for line in Path('/proc/stat').read_text().splitlines():
        fields=line.split()
        if fields and fields[0].startswith('cpu') and fields[0][3:].isdigit():
            values=[int(x) for x in fields[1:9]]
            result[int(fields[0][3:])]=(sum(values),values[3]+values[4])
    return result

def cpu_usage(first,last):
    return {cpu:100*(1-(last[cpu][1]-first[cpu][1])/max(last[cpu][0]-first[cpu][0],1)) for cpu in first if cpu in last}

def topology(cpu):
    path=Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
    return (int((path/'physical_package_id').read_text()),int((path/'core_id').read_text()))

initial_memory=memory()
assert initial_memory['effective_available_bytes']>=4*GIB,'Insufficient preflight RAM margin'
allowed=sorted(os.sched_getaffinity(0))
excluded={197,199,*range(200,208)}
excluded_physical={topology(c) for c in excluded if Path(f'/sys/devices/system/cpu/cpu{c}').exists()}
first=cpu_ticks();time.sleep(1.0);last=cpu_ticks();busy=cpu_usage(first,last)
candidates=[c for c in allowed if c not in excluded and topology(c) not in excluded_physical]
selected=[]
for cpu in sorted(candidates,key=lambda c:(busy[c],c)):
    if not selected or topology(cpu)!=topology(selected[0]):selected.append(cpu)
    if len(selected)==2:break
assert len(selected)==2
os.sched_setaffinity(0,set(selected))
os.environ['CUDA_VISIBLE_DEVICES']=''
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='2'
preflight=dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),memory=initial_memory,
    host_loadavg=list(os.getloadavg()),allowed_cpu_ids=allowed,explicit_excluded_ids=sorted(excluded),
    also_exclude_smt_siblings=True,selected_cpu_ids=selected,
    selected_cpu_topology=[topology(c) for c in selected],sample_duration_s=1.0,
    cpu_busy_percent={str(k):v for k,v in busy.items()},
    cpu_quota=(Path('/sys/fs/cgroup/cpu.max').read_text().strip() if Path('/sys/fs/cgroup/cpu.max').exists() else None))
(OUT/'resources_before.json').write_text(json.dumps(preflight,indent=2))
print('PREFLIGHT',json.dumps(dict(cpus=selected,busy_percent=[busy[c] for c in selected],
    available_GiB=initial_memory['effective_available_bytes']/GIB,loadavg=preflight['host_loadavg'])),flush=True)

def stat_record(value):
    return {key:int(getattr(value,key)) for key in ('st_dev','st_ino','st_size','st_mtime_ns','st_ctime_ns')}

# One file read captures one immutable version. The hash and torch loader use
# these same bytes; no second source checkpoint load occurs.
before=stat_record(SOURCE.stat())
assert memory()['effective_available_bytes']>=4*GIB+3*before['st_size'],'Insufficient RAM for a safe in-memory checkpoint load'
with SOURCE.open('rb') as f:
    opened_before=stat_record(os.fstat(f.fileno()))
    checkpoint_bytes=f.read()
    opened_after=stat_record(os.fstat(f.fileno()))
after=stat_record(SOURCE.stat())
assert before==opened_before==opened_after==after,'Checkpoint changed during the one permitted source read'
checkpoint_sha=hashlib.sha256(checkpoint_bytes).hexdigest()
import numpy as np
import torch
torch.set_num_interop_threads(1)
torch.set_num_threads(1)
sys.path.insert(0,str(PROJECT))
from control.sac import SharedSAC,CHECKPOINT_FORMAT
checkpoint=torch.load(io.BytesIO(checkpoint_bytes),map_location='cpu',weights_only=True)
assert checkpoint['format']==CHECKPOINT_FORMAT and checkpoint['checkpoint_kind']=='full_training_state'
assert checkpoint['config']['baseline']=='SAC' and checkpoint['config']['policy_mode']=='sac' and checkpoint['config']['seed']==41
replay=checkpoint['replay'];assert replay is not None and int(replay['size'])>=256
rng=np.random.default_rng();rng.bit_generator.state=copy.deepcopy(checkpoint['numpy_rng'])
indices=rng.integers(0,int(replay['size']),size=256)
batch=tuple(replay[key][indices].detach().clone().contiguous() for key in ('state','action','reward','successor','terminal'))
assert all(x.device.type=='cpu' for x in batch)
initial_state=copy.deepcopy(checkpoint['training'])
settings=copy.deepcopy(checkpoint['config']);settings['device']='cpu'
fixed_torch_rng=checkpoint['torch_cpu_rng'].clone()
checkpoint_meta=dict(path=str(SOURCE),sha256=checkpoint_sha,stat_before=before,stat_after=after,
    stable_during_read=True,source_reads=1,source_step=int(checkpoint['step']),source_SAC_updates=int(initial_state['updates']),
    policy_mode='sac',training_seed=41,replay_size=int(replay['size']),replay_capacity=int(replay['capacity']),
    observation_dim=int(replay['observation_dim']),checkpoint_kind=checkpoint['checkpoint_kind'])
del replay,checkpoint,checkpoint_bytes;gc.collect()

def state_digest(value):
    h=hashlib.sha256()
    def visit(item):
        if torch.is_tensor(item):
            tensor=item.detach().cpu().contiguous()
            h.update(str(tensor.dtype).encode());h.update(str(tuple(tensor.shape)).encode());h.update(tensor.numpy().tobytes())
        elif isinstance(item,dict):
            for key in sorted(item,key=repr):h.update(repr(key).encode());visit(item[key])
        elif isinstance(item,(list,tuple)):
            h.update(str(type(item)).encode())
            for part in item:visit(part)
        else:h.update(repr(item).encode())
    visit(value)
    return h.hexdigest()

initial_digest=state_digest(initial_state)
batch_digest=state_digest(batch)
protocol=dict(schema='v12-sac-cpu-thread-kernel-benchmark-v1',purpose='computational kernel timing only',
    research_training=False,world_steps=0,updated_model_saved=False,gpu_used=False,
    checkpoint=checkpoint_meta,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    learner_source_sha256=hashlib.sha256((PROJECT/'control/sac.py').read_bytes()).hexdigest(),
    thread_order=[1,2,2,1],interop_threads=1,cpu_affinity=selected,requested_warmup_updates=5,requested_timed_updates=30,
    compute_budget_s=55.0,batch_size=256,fixed_replay_indices=indices.tolist(),batch_sha256=batch_digest,
    initial_training_state_sha256=initial_digest,torch_rng_sha256=state_digest(fixed_torch_rng),
    batch_selection='One real replay sample, same NumPy integers-with-replacement procedure as Replay.sample, initialized from the saved NumPy RNG state.',
    reset='Fresh SharedSAC then restore a deep copy of identical full actor/critic/target/Adam/temperature state before each trial; reset torch RNG after restore.',
    packages=dict(python=sys.version,torch=torch.__version__,numpy=np.__version__),
    math=dict(dtype='float32',device='cpu',gamma=settings['gamma'],tau=settings['tau'],
        learning_rate=settings['learning_rate'],actor_learning_rate=settings.get('actor_learning_rate',settings['learning_rate']),
        grad_clip=settings['grad_clip'],decision_target_entropy=settings.get('decision_target_entropy',-2.),
        adapter_target_entropy=settings.get('adapter_target_entropy',-.5),
        mkldnn_enabled=torch.backends.mkldnn.enabled,float32_matmul_precision=torch.get_float32_matmul_precision()),
    limitations=['Does not include physics, rollout workers, communications, replay sampling or checkpoint I/O.',
                 'Cannot directly imply an end-to-end main-training speedup.',
                 'Two trials per thread count on a shared host are a small local measurement, not a stable hardware guarantee.'])
(OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
assert memory()['effective_available_bytes']>=4*GIB
trials=[];compute_used=0.;timed_count=30
raw=(OUT/'timings.jsonl').open('w',buffering=1)
for trial_index,threads in enumerate((1,2,2,1),start=1):
    assert memory()['effective_available_bytes']>=4*GIB
    torch.set_num_threads(threads)
    restore_start=time.perf_counter()
    sac=SharedSAC(settings)
    sac.restore(copy.deepcopy(initial_state))
    assert state_digest(sac.training_state())==initial_digest
    torch.set_rng_state(fixed_torch_rng.clone());random.seed(41)
    preparation_s=time.perf_counter()-restore_start
    assert torch.get_num_interop_threads()==1 and torch.get_num_threads()==threads
    assert all(p.device.type=='cpu' for p in sac.actor.parameters())
    warmup_times=[];measured=[]
    cpu_start=time.process_time();wall_start=time.perf_counter();before_memory=memory()
    for phase,count in (('warmup',5),('timed',timed_count)):
        for number in range(count):
            if compute_used>50. and compute_used+2*max(warmup_times+measured,default=.1)>55.:
                break
            started=time.perf_counter_ns()
            metrics=sac.update(batch)
            elapsed=(time.perf_counter_ns()-started)/1e9
            compute_used+=elapsed
            (warmup_times if phase=='warmup' else measured).append(elapsed)
            raw.write(json.dumps(dict(trial=trial_index,threads=threads,phase=phase,index=number,elapsed_s=elapsed))+'\n')
        if trial_index==1 and phase=='warmup':
            estimate=max(statistics.median(warmup_times[-3:])*1.5,.001)
            timed_count=max(1,min(30,int(((50.-compute_used)/estimate-15)/4)))
            # The inner iterable was formed before this estimate; first timed
            # count remains 30 unless budget guards reduce it, recorded below.
    wall_elapsed=time.perf_counter()-wall_start;cpu_elapsed=time.process_time()-cpu_start
    assert sac.updates-initial_state['updates']==len(warmup_times)+len(measured)
    assert state_digest(initial_state)==initial_digest and state_digest(batch)==batch_digest
    trial=dict(trial=trial_index,threads=threads,warmup_count=len(warmup_times),timed_count=len(measured),
        restore_and_initial_identity_check_s=preparation_s,warmup_seconds=warmup_times,timed_seconds=measured,
        warmup_total_s=sum(warmup_times),timed_total_s=sum(measured),mean_update_s=statistics.mean(measured) if measured else None,
        median_update_s=statistics.median(measured) if measured else None,
        timed_updates_per_s=len(measured)/sum(measured) if measured else None,
        trial_wall_s=wall_elapsed,trial_process_cpu_s=cpu_elapsed,updates_executed=len(warmup_times)+len(measured),
        fixed_initial_state_sha256=initial_digest,memory_before=before_memory,memory_after=memory(),
        finite_returned_metrics=all(np.isfinite(x) for x in metrics.values()))
    trials.append(trial)
    print('TRIAL',json.dumps({k:trial[k] for k in ('trial','threads','warmup_count','timed_count','warmup_total_s','timed_total_s','mean_update_s','trial_wall_s')}),flush=True)
    del sac;gc.collect()
raw.close()
summary=[]
for threads in (1,2):
    values=[value for trial in trials if trial['threads']==threads for value in trial['timed_seconds']]
    summary.append(dict(threads=threads,trials=sum(t['threads']==threads for t in trials),timed_updates=len(values),
        mean_update_s=statistics.mean(values),median_update_s=statistics.median(values),
        mean_updates_per_s=len(values)/sum(values),total_timed_s=sum(values)))
receipt=dict(protocol=protocol,trials=trials,summary=summary,compute_update_seconds=compute_used,
    thread2_kernel_speed_ratio=summary[0]['mean_update_s']/summary[1]['mean_update_s'],
    all_requested_updates_completed=all(t['warmup_count']==5 and t['timed_count']==30 for t in trials),
    resources_after=dict(memory=memory(),host_loadavg=list(os.getloadavg()),cpu_affinity=sorted(os.sched_getaffinity(0))),
    no_saved_updated_weights=True,no_world_steps=True,source_checkpoint_loaded_once=True)
(OUT/'benchmark.json').write_text(json.dumps(receipt,indent=2))
print('SUMMARY',json.dumps(dict(summary=summary,compute_seconds=compute_used,ratio=receipt['thread2_kernel_speed_ratio'],
    complete=receipt['all_requested_updates_completed'],output=str(OUT))),flush=True)
