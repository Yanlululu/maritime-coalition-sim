import json,pathlib,subprocess,time,os
root=pathlib.Path('/root/autodl-tmp/usv_foundation_v1')
d=root/'results/foundation/training_sac/sac_seed_109'
while not (d/'summary.json').exists(): time.sleep(10)
s=json.loads((d/'summary.json').read_text())
if not s['empirical_plateau']['met']: raise SystemExit('SAC109 plateau not met; no formal evaluation launched')
cmd=['/root/autodl-tmp/usv_marine_monitoring/usv_marine_monitoring_base/.venv/bin/python','-u','evaluate_foundation.py','single','--methods','SAC','--allow-partial','--out','results/foundation/single_sac_seed109','--workers','16','--checkpoint','SAC:109='+str(d/s['selected_checkpoint'])]
print(json.dumps({'event':'evaluation_start','selected_step':s['stable_selection']['validation']['step']}),flush=True)
p=subprocess.run(cmd,cwd=root,env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
print(json.dumps({'event':'evaluation_exit','exit_code':p.returncode}),flush=True)
raise SystemExit(p.returncode)
