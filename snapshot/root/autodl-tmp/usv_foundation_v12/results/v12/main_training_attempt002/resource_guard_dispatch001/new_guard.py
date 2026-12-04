"""Cap only this run's own process groups to measured available CPU capacity."""
from pathlib import Path
import argparse,json,os,time


def process_group(pid):
    try:
        tail=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return int(tail[2]),tail[0]
    except (FileNotFoundError,ProcessLookupError,ValueError):return None,None


def dispatch_target(protocol,events,live_groups,steady_target,memory_headroom):
    """Reserve the manager's measured startup allowance while an authorized slot is empty."""
    planned={tuple(job) for job in protocol['main_jobs']}
    started={(row['mode'],row['seed']) for row in events if row.get('event')=='job_start'}
    pending=planned-started
    cancelled=any(row.get('event')=='memory_pressure_stop' or
                  (row.get('event')=='job_exit' and row.get('returncode')!=0) for row in events)
    slots=int(protocol['concurrency_limit'])
    ready=bool(pending and 0<live_groups<slots and not cancelled and memory_headroom>10*2**30)
    allowance=max(int(protocol['learner_threads']),int(protocol['physics_workers_per_learner']))
    # The original manager admits a job only if used CPU + allowance <= its
    # immutable target. A higher steady guard target must not consume that
    # admission margin forever. Release the reservation as soon as it starts.
    admission_target=float(protocol['target_cores'])-allowance-.25
    return (min(steady_target,admission_target) if ready else steady_target),ready,sorted(pending)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-root',type=Path,required=True)
    parser.add_argument('--target-cores',type=float,help='Explicit resource-only override; initial run protocol stays immutable')
    a=parser.parse_args();root=a.training_root.resolve()
    protocol=json.loads((root/'resource_protocol.json').read_text())
    slots=int(protocol['concurrency_limit']);per_slot=max(int(protocol['learner_threads']),int(protocol['physics_workers_per_learner']))
    allowed=sorted(os.sched_getaffinity(0)); capacity=min(len(allowed),slots*per_slot)
    target=float(protocol['target_cores'] if a.target_cores is None else a.target_cores)
    if not 0 < target < float(protocol['cpu_quota_cores']):
        raise ValueError('CPU target must be positive and leave quota headroom')
    other=float(protocol['baseline_cores'])
    count=max(1,min(capacity,int(target-other)));busy={}
    previous_usage=None;previous_own={};previous_time=None;previous_reservation=None
    ticks=os.sysconf('SC_CLK_TCK')
    with (root/'affinity_journal.jsonl').open('a') as log:
        log.write(json.dumps({'event':'budget','policy':'shared_own_cpu_pool','cpu_ids':allowed[-count:],'own_max_logical_cores':count,
                              'cpu_quota_cores':protocol['cpu_quota_cores'],'target_cores':target,
                              'initial_protocol_target_cores':protocol['target_cores'],'unix_time':time.time()})+'\n');log.flush()
        while not (root/'training_driver_complete.json').exists():
            events=[json.loads(x) for x in (root/'resource_journal.jsonl').read_text().splitlines()]
            groups=[]
            for event in events:
                if event.get('event')!='job_start':continue
                pid=event['pid'];pg,state=process_group(pid)
                if pg!=pid or state=='Z':continue
                try:
                    args=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
                    if b'scripts/train_foundation.py' not in args or str(root).encode() not in args:continue
                except FileNotFoundError:continue
                groups.append(pid)
            for pid in list(busy):
                if pid not in groups:del busy[pid]
            for pid in groups:
                if pid not in busy:
                    slot=next(i for i in range(slots) if i not in busy.values());busy[pid]=slot
            processes=[];own={}
            for entry in Path('/proc').iterdir():
                if not entry.name.isdigit():continue
                pid=int(entry.name);group,state=process_group(pid)
                if group not in busy or state=='Z':continue
                try:
                    stat=(entry/'stat').read_text().rsplit(')',1)[1].split()
                    own[(pid,stat[19])]=(int(stat[11])+int(stat[12]))/ticks
                    processes.append((pid,group))
                except (ProcessLookupError,FileNotFoundError):pass
            usage=int(dict(x.split() for x in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())['usage_usec'])/1e6
            now=time.monotonic()
            if previous_usage is not None:
                dt=now-previous_time
                own_rate=sum(max(0.,value-previous_own.get(key,value)) for key,value in own.items())/dt
                total_rate=(usage-previous_usage)/dt
                # New/unobserved or exited own processes are conservatively
                # counted as outside load. Shrink quickly, grow cautiously.
                measured_other=max(0.,total_rate-own_rate)
                other=max(measured_other,.8*other+.2*measured_other)
                maximum=Path('/sys/fs/cgroup/memory.max').read_text().strip()
                current=int(Path('/sys/fs/cgroup/memory.current').read_text())
                headroom=int(maximum)-current if maximum!='max' else float('inf')
                effective,reserving,pending=dispatch_target(protocol,events,len(groups),target,headroom)
                reservation=(reserving,tuple(map(tuple,pending)))
                if reservation!=previous_reservation:
                    log.write(json.dumps({'event':'dispatch_reservation','active':reserving,'pending_jobs':pending,
                        'live_groups':len(groups),'effective_target_cores':effective,'steady_target_cores':target,
                        'manager_target_cores':protocol['target_cores'],'memory_headroom_bytes':headroom if maximum!='max' else None,
                        'unix_time':time.time()})+'\n');log.flush()
                    previous_reservation=reservation
                desired=max(1,min(capacity,int(effective-other)))
                updated=min(desired,count+1)
                if updated!=count:
                    count=updated
                    log.write(json.dumps({'event':'adaptive_budget','own_max_logical_cores':count,
                        'total_cores':total_rate,'estimated_other_cores':other,'target_cores':target,
                        'effective_target_cores':effective,'reserving_for_dispatch':reserving,
                        'unix_time':time.time()})+'\n');log.flush()
            previous_usage,previous_own,previous_time=usage,own,now
            selected=allowed[-count:]
            for pid,group in processes:
                # Share the bounded pool fairly among our jobs. Dedicating
                # fixed pairs would make two jobs share one pair whenever the
                # external load reduces the budget below eight cores.
                cpus=set(selected)
                try:
                    changed=0
                    # Existing BLAS/torch threads must also obey the cap;
                    # changing only a process leader does not bind its threads.
                    for task in Path(f'/proc/{pid}/task').iterdir():
                        tid=int(task.name)
                        try:
                            if os.sched_getaffinity(tid)!=cpus:
                                os.sched_setaffinity(tid,cpus);changed+=1
                        except (ProcessLookupError,FileNotFoundError):pass
                    if changed:
                        log.write(json.dumps({'event':'own_affinity','pid':pid,'own_group':group,
                            'threads_changed':changed,'cpu_ids':sorted(cpus),'unix_time':time.time()})+'\n');log.flush()
                except (ProcessLookupError,FileNotFoundError):pass
            time.sleep(5.)


if __name__=='__main__':main()
