from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os,sys
root=Path('/root/autodl-tmp/usv_foundation_v12')
out=root/'results/v12/dev/derived_policy_integrity001';out.mkdir(exist_ok=False)
os.sched_setaffinity(0,{193});os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
sys.path.insert(0,str(root))
import torch
torch.set_num_threads(1)
from scripts.averaged_policy_evidence import verify_parameter_mean,verify_final_average,_same,sha
parent=root/'results/v12/main_training_attempt003';records=[]
for seed in (41,73,109):
    run=parent/f'fusion_seed_{seed}';path=run/'averaged_validation.jsonl'
    if not path.exists():records.append({'seed':seed,'status':'NO_COMPLETED_AVERAGE_MEASUREMENT'});continue
    data=path.read_bytes();lines=data.splitlines()
    if not data.endswith(b'\n'):lines=lines[:-1]
    row=json.loads(lines[-1]);step=row['step']
    averaged_path=run/f'averaged_checkpoints/average_{step:09d}.pt'
    raw_path=run/f'checkpoints/validation_{step:09d}.pt'
    averaged=torch.load(averaged_path,map_location='cpu',weights_only=True)
    raw=torch.load(raw_path,map_location='cpu',weights_only=True)
    processing=averaged['policy_postprocessing'];assert processing==row['policy_postprocessing']
    assert sha(averaged_path)==row['checkpoint_sha256'] and sha(raw_path)==processing['raw_checkpoint_sha256']
    assert [p['step'] for p in processing['window']]==list(range(step-40000,step+1,10000))
    actors=[];sources={str(averaged_path):sha(averaged_path),str(raw_path):sha(raw_path)}
    for point in processing['window']:
        p=run/f"monitor_actor_snapshots/actor_{point['step']:09d}.pt"
        assert sha(p)==point['sha256'];saved=torch.load(p,map_location='cpu',weights_only=True)
        actors.append(saved['actor']);sources[str(p)]=sha(p)
    verify_parameter_mean(actors,averaged['training']['actor'])
    assert _same(actors[-1],raw['training']['actor'])
    assert _same({k:v for k,v in averaged.items() if k not in ('training','policy_postprocessing')},{k:v for k,v in raw.items() if k!='training'})
    assert _same({k:v for k,v in averaged['training'].items() if k!='actor'},{k:v for k,v in raw['training'].items() if k!='actor'})
    try:verify_final_average(run)
    except FileNotFoundError as error:
        assert Path(error.filename)==run/'summary.json'
        rejection='actual main run has not finished; no completed raw summary exists'
    else:raise AssertionError('An unfinished intermediate mean was incorrectly accepted for release')
    records.append({'seed':seed,'step':step,'status':'EXACT_TENSOR_AND_METADATA_MATCH','source_files':sources,
        'final_selection_rejected':True,'rejection_reason':rejection,'parameter_tensors':len(actors[0]),
        'parameters':sum(t.numel() for t in actors[0].values())})
result={'schema':'usv-actual-derived-policy-integrity-dev-v1','at_utc':datetime.now(timezone.utc).isoformat(),
    'World_steps':0,'optimizer_updates':0,'sources_unchanged':True,'harness_sha256':sha(__file__),
    'verifier_sha256':sha(root/'scripts/averaged_policy_evidence.py'),'records':records,'release_allowed':False}
(out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'summary_sha256':sha(out/'summary.json'),'records':[{k:v for k,v in r.items() if k!='source_files'} for r in records],'release_allowed':False}))
