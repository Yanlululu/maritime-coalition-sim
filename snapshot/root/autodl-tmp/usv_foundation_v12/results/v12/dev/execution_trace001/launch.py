"""One explicit evaluator-CLI development diagnostic, no main-registry claim."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os,subprocess,sys,time
project=Path('/root/autodl-tmp/usv_foundation_v12')
runtime='/root/autodl-tmp/usv_marine_monitoring/usv_marine_monitoring_base/.venv/bin/python'
out=project/'results/v12/dev/execution_trace001'
if out.exists():raise RuntimeError(f'Refusing to overwrite existing diagnostic directory: {out}')
out.mkdir()
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
if hasattr(os,'sched_getaffinity'):os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
checkpoint=project/'results/v12/main_training_attempt001/fusion_seed_41/lower.pt'
command=[runtime,'-u',str(project/'evaluate_foundation.py'),'multi',
         '--dataset',str(project/'data/benchmarks_v12/dev'),'--out',str(out),
         '--checkpoint',f'ARBoids:41={checkpoint}','--trained-seeds','41',
         '--scene-seeds','29150000','--groups','9_4','--methods','GenericALNS',
         '--controller-baseline','ARBoids','--workers','1','--device','cpu',
         '--alns-iterations','16','--allow-partial']
protocol=dict(schema='v12-execution-trace-diagnostic-v1',split='dev',partial=True,
              main_acceptance_eligible=False,training_registry_claim=False,
              checkpoint_origin='aborted attempt001, early fusion41@30000 RL world steps / 13001 SAC updates',
              expected_checkpoint_sha256='cc52005844c7aa0d5c22d092940d461da9fa9730cac68098cb608d6acfd94d12',
              efficacy_calibration=None,comparison='fixed third arm of idle_standby_three_arm_v1',
              command=command,cwd=str(project),started_utc=datetime.now(timezone.utc).isoformat(),
              cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
              source_sha256={p:hashlib.sha256((project/p).read_bytes()).hexdigest() for p in
                ('evaluate_foundation.py','scheduling/execution.py','scheduling/engine.py','scripts/audit_release_evidence.py','data/records.py')})
(out/'diagnostic_protocol.json').write_text(json.dumps(protocol,indent=2))
print('START',json.dumps({'out':str(out),'command':command,'cpu_affinity':protocol['cpu_affinity']}),flush=True)
started=time.monotonic()
with (out/'evaluate_cli.log').open('w') as log:
    result=subprocess.run(command,cwd=project,stdout=log,stderr=subprocess.STDOUT,check=False)
receipt=dict(returncode=result.returncode,wall_seconds=time.monotonic()-started,ended_utc=datetime.now(timezone.utc).isoformat())
(out/'cli_exit.json').write_text(json.dumps(receipt,indent=2))
print('EXIT',json.dumps(receipt),flush=True)
if result.returncode:
    print((out/'evaluate_cli.log').read_text()[-4000:])
    raise SystemExit(result.returncode)
