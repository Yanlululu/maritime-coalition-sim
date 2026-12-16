"""Independent CPU learners sharing measured remaining cgroup resources.

No model is selected by evaluation. All job outcomes and initial resource
measurements are logged; completing this driver is not an acceptance PASS.
"""
from pathlib import Path
import argparse,hashlib,json,math,os,signal,subprocess,sys,time

ROOT=Path(__file__).resolve().parents[1]


def memory():
    current=int(Path('/sys/fs/cgroup/memory.current').read_text())
    limit=Path('/sys/fs/cgroup/memory.max').read_text().strip()
    return current, int(limit) if limit!='max' else current+16*2**30


def cpu_measure(seconds=2.):
    path=Path('/sys/fs/cgroup/cpu.stat')
    def read():return int(dict(x.split() for x in path.read_text().splitlines())['usage_usec'])
    a=read();start=time.monotonic();time.sleep(seconds)
    return (read()-a)/(time.monotonic()-start)/1e6


def core_hashes():
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ('env','control') for p in sorted((ROOT/folder).glob('*.py'))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--cpu-fraction',type=float,default=.85)
    a=parser.parse_args(); a.out.mkdir(parents=True,exist_ok=False)
    quota,period=Path('/sys/fs/cgroup/cpu.max').read_text().split()
    cores=float(quota)/float(period) if quota!='max' else float(len(os.sched_getaffinity(0)))
    baseline=cpu_measure();target=a.cpu_fraction*cores
    limit=max(1,min(6,int(max(1,target-baseline)//max(a.threads,a.workers))))
    expected=core_hashes()
    pending=[(mode,seed) for seed in (41,73,109) for mode in ('fusion','sac')]
    active={};finished=[];last_launch=0.;last_resource=0.
    protocol=dict(cpu_quota_cores=cores,baseline_cores=baseline,target_cores=target,
                  concurrency_limit=limit,physics_workers_per_learner=a.workers,
                  learner_threads=a.threads,source_sha256=expected,
                  main_jobs=pending,eval_used_for_selection=False)
    (a.out/'resource_protocol.json').write_text(json.dumps(protocol,indent=2))
    with (a.out/'resource_journal.jsonl').open('w') as journal:
        def emit(row):
            row['unix_time']=time.time();journal.write(json.dumps(row)+'\n');journal.flush()
            print(json.dumps(row),flush=True)
        while pending or active:
            for key,(process,stream) in list(active.items()):
                code=process.poll()
                if code is not None:
                    stream.close();del active[key]
                    record=dict(event='job_exit',mode=key[0],seed=key[1],returncode=code)
                    emit(record);finished.append(record)
                    if code:
                        pending.clear()
            used,maximum=memory()
            if maximum-used<4*2**30:
                emit(dict(event='memory_pressure_stop',used_bytes=used,max_bytes=maximum))
                pending.clear()
                for process,_ in active.values():os.killpg(process.pid,signal.SIGINT)
            now=time.monotonic()
            if now-last_resource>=30.:
                usage=cpu_measure();last_resource=now
                emit(dict(event='resource',used_cores=usage,memory_gib=used/2**30,active_jobs=list(active)))
                if (pending and len(active)<limit and maximum-used>10*2**30 and
                        (not active or usage+max(a.threads,a.workers)<=target) and now-last_launch>=25.):
                    if core_hashes()!=expected:
                        raise RuntimeError('Frozen training core changed; refusing another run')
                    mode,seed=pending.pop(0)
                    command=[sys.executable,'-u','scripts/train_foundation.py','--out',str(a.out),
                             '--train-library',str(ROOT/'data/benchmarks_v12/train'),
                             '--dev-library',str(ROOT/'data/benchmarks_v12/dev'),
                             '--modes',mode,'--seeds',str(seed),'--device','cpu',
                             '--threads',str(a.threads),'--workers',str(a.workers),'--validation-workers','2']
                    stream=(a.out/f'driver_{mode}_{seed}.log').open('w')
                    process=subprocess.Popen(command,cwd=ROOT,
                        env={**os.environ,'OMP_NUM_THREADS':str(a.threads),'MKL_NUM_THREADS':str(a.threads),
                             'OPENBLAS_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1'},
                        stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                    active[(mode,seed)]=(process,stream);last_launch=now
                    emit(dict(event='job_start',mode=mode,seed=seed,pid=process.pid))
            time.sleep(5.)
    result=dict(status='FINISHED' if len(finished)==6 and all(r['returncode']==0 for r in finished) else 'FAILED',
                scope='execution only; scientific acceptance remains separate',jobs=finished)
    (a.out/'training_driver_complete.json').write_text(json.dumps(result,indent=2))
    return int(result['status']=='FAILED')


if __name__=='__main__':raise SystemExit(main())
