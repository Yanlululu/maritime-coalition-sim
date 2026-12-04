"""Fixed standard ArrivalCost+Fusion companion to four existing ARBoids runs."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os,subprocess,time

project=Path('/root/autodl-tmp/usv_foundation_v12')
reference=project/'results/v12/dev/fusion130k_four_size_diagnostic001'
out=project/'results/v12/dev/fusion130k_arrival_pair001'
if out.exists():raise RuntimeError(f'Refusing to overwrite {out}')
out.mkdir()
base=json.loads((reference/'diagnostic_protocol.json').read_text())
checkpoint=project/'results/v12/main_training_attempt002/fusion_seed_73/checkpoints/validation_000130000.pt'
assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==base['checkpoint_sha256']
runtime='/root/autodl-tmp/usv_marine_monitoring/usv_marine_monitoring_base/.venv/bin/python'
observer=project/'results/v12/dev/v12_arrival130k_observed_cli.py'
arguments=['single','--dataset',str(project/'data/benchmarks_v12/dev'),'--out',str(out),
           '--checkpoint',f'ArrivalCost+Fusion:73={checkpoint}','--trained-seeds','73',
           '--scene-seeds','29100002','--groups','3_1','4_1','5_1','6_1',
           '--methods','ArrivalCost+Fusion','--workers','1','--device','cpu','--allow-partial']
command=[runtime,'-u',str(observer),*arguments]
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
paired=[]
for m in (3,4,5,6):
    path=reference/'episodes'/f'{m}_1'/'ARBoids'/'seed-73'/f'dev-{m}_1-29100002.json'
    row=json.loads(path.read_text())
    paired.append(dict(m=m,record=row,record_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                       npz_sha256=hashlib.sha256((reference/row['trajectory']).read_bytes()).hexdigest()))
protocol=dict(schema='v12-arrival130k-fixed-pair-v1',split='dev',partial=True,formal_evaluation=False,
    overall_performance_claim=False,checkpoint_sha256=base['checkpoint_sha256'],selected_seed=29100002,
    choice='Same previously fixed high/sine seed and sizes as the ARBoids diagnostic; all four cases retained regardless of outcome.',
    standard_method='Original ArrivalCost+Fusion matching, hysteresis, period and controller; no overrides.',
    observer='Read-only Python function call/return observer; does not replace or mutate core functions.',
    observer_sha256=hashlib.sha256(observer.read_bytes()).hexdigest(),reference_directory=str(reference),paired_ARBoids=paired,
    command=command,original_cli_arguments=arguments,cpu_affinity=sorted(os.sched_getaffinity(0)),
    started_utc=datetime.now(timezone.utc).isoformat(),
    comparison='Natural terminal outcomes, physical hold, sampled count/gap coverage, actual configuration writes versus pi changes and actor-visible role identity.',
    source_sha256={p:hashlib.sha256((project/p).read_bytes()).hexdigest() for p in base['source_sha256']})
(out/'diagnostic_protocol.json').write_text(json.dumps(protocol,indent=2))
print('PROTOCOL',json.dumps(dict(checkpoint_sha256=base['checkpoint_sha256'],seed=29100002,methods=['ArrivalCost+Fusion'],sizes=[3,4,5,6])),flush=True)
started=time.monotonic()
with (out/'evaluate_cli.log').open('w') as log:
    result=subprocess.run(command,cwd=project,stdout=log,stderr=subprocess.STDOUT,check=False)
receipt=dict(returncode=result.returncode,wall_seconds=time.monotonic()-started,
             ended_utc=datetime.now(timezone.utc).isoformat())
(out/'cli_exit.json').write_text(json.dumps(receipt,indent=2))
print('EXIT',json.dumps(receipt),flush=True)
if result.returncode:
    print((out/'evaluate_cli.log').read_text()[-6000:])
    raise SystemExit(result.returncode)
