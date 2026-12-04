"""Two preselected development failures through the unchanged evaluator CLI."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os,subprocess,time
project=Path('/root/autodl-tmp/usv_foundation_v12')
training=project/'results/v12/main_training_attempt002/sac_seed_41'
out=project/'results/v12/dev/sac120k_failure_diagnostic001'
if out.exists():raise RuntimeError(f'Refusing to overwrite existing evidence: {out}')
out.mkdir()
source_lines=(training/'validation.jsonl').read_bytes().splitlines(keepends=True)
matched=[(line,json.loads(line)) for line in source_lines if json.loads(line).get('step')==120000]
assert len(matched)==1
line,point=matched[0];assert len(point['records'])==100
selected=[]
for tier in ('low','medium'):
    options=[(i,r) for i,r in enumerate(point['records']) if r['n_usv']==4 and r['difficulty']==tier and r['reason']=='target_collision']
    if options:index,record=options[0];rule='first m=4 match in the original validation record order'
    else:
        options=[(i,r) for i,r in enumerate(point['records']) if r['difficulty']==tier and r['reason']=='target_collision']
        if not options:raise RuntimeError('No failure available in declared difficulty '+tier)
        index,record=min(options,key=lambda row:(row[1]['scenario_seed'],row[0]))
        rule='no m=4 match: smallest scenario_seed in the same difficulty among other sizes'
    selected.append(dict(difficulty=tier,original_index=index,selection_rule=rule,record=record))
checkpoint=training/'checkpoints/validation_000120000.pt';checkpoint_sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
runtime='/root/autodl-tmp/usv_marine_monitoring/usv_marine_monitoring_base/.venv/bin/python'
command=[runtime,'-u',str(project/'evaluate_foundation.py'),'single',
         '--dataset',str(project/'data/benchmarks_v12/dev'),'--out',str(out),
         '--checkpoint',f'SAC:41={checkpoint}','--trained-seeds','41','--scene-seeds',
         *[str(s['record']['scenario_seed']) for s in selected],'--groups',
         *sorted({f"{s['record']['n_usv']}_1" for s in selected}),
         '--methods','SAC','--workers','1','--device','cpu','--allow-partial']
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
if hasattr(os,'sched_getaffinity'):os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
protocol=dict(schema='v12-sac120k-two-failure-diagnostic-v1',split='dev',partial=True,
              formal_evaluation=False,main_acceptance_eligible=False,overall_failure_rate_claim=False,
              checkpoint_origin='attempt002 SAC seed41 exact 120000-step validation inference checkpoint; not a selected release policy',
              checkpoint_sha256=checkpoint_sha,validation_step=120000,validation_records=100,
              validation_source=str(training/'validation.jsonl'),validation_line_sha256=hashlib.sha256(line).hexdigest(),
              validation_SAC_updates=point.get('SAC_updates'),selected=selected,command=command,cwd=str(project),
              cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
              started_utc=datetime.now(timezone.utc).isoformat(),
              fixed_analysis_window_s=10.,
              analysis='Recorded physical distances, measured radial velocities, u/v/r, geometric heading errors, raw/applied thrust. No new reward, entropy, dynamics or controller modification.',
              source_sha256={p:hashlib.sha256((project/p).read_bytes()).hexdigest() for p in
                  ('evaluate_foundation.py','env/world.py','env/dynamics.py','env/safety.py','control/controller.py','control/sac.py','scheduling/execution.py')})
(out/'validation_120000.source.json').write_bytes(line)
(out/'diagnostic_protocol.json').write_text(json.dumps(protocol,indent=2))
print('SELECTED',json.dumps({'checkpoint_sha256':checkpoint_sha,'cases':[(s['difficulty'],s['record']['scenario_id'],s['record']['elapsed_s']) for s in selected]}),flush=True)
started=time.monotonic()
with (out/'evaluate_cli.log').open('w') as log:
    result=subprocess.run(command,cwd=project,stdout=log,stderr=subprocess.STDOUT,check=False)
receipt=dict(returncode=result.returncode,wall_seconds=time.monotonic()-started,ended_utc=datetime.now(timezone.utc).isoformat())
(out/'cli_exit.json').write_text(json.dumps(receipt,indent=2))
print('EXIT',json.dumps(receipt),flush=True)
if result.returncode:
    print((out/'evaluate_cli.log').read_text()[-5000:])
    raise SystemExit(result.returncode)
