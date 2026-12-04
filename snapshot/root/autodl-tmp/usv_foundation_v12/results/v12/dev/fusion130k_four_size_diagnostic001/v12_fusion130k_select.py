from pathlib import Path
import json

project=Path('/root/autodl-tmp/usv_foundation_v12')
training=project/'results/v12/main_training_attempt002/fusion_seed_73'
rows=[json.loads(s) for s in (training/'validation.jsonl').read_text().splitlines() if s.strip()]
points=[r for r in rows if r.get('step')==130000]
assert len(points)==1
point=points[0]
matches=[(i,r) for i,r in enumerate(point['records']) if r['n_usv']==3 and r['difficulty']=='high' and r['reason']=='timeout']
index,record=matches[0]
seed=record['scenario_seed']
print('SELECTED',json.dumps({'index':index,'record':record,'validation_records':len(point['records'])}))
for m in (3,4,5,6):
    originals=[(i,r) for i,r in enumerate(point['records']) if r['n_usv']==m and r['scenario_seed']==seed]
    print('ORIGINAL',json.dumps({'m':m,'records':originals}))
    manifest_path=project/'data/benchmarks_v12/dev'/f'{m}_1'/'manifest.json'
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text())
        print('GROUP_MANIFEST_KEYS',m,list(manifest))
checkpoint=training/'checkpoints/validation_000130000.pt'
print('CHECKPOINT',str(checkpoint),checkpoint.is_file(),checkpoint.stat().st_size if checkpoint.is_file() else None)
print('DEV_MANIFEST_KEYS',list(json.loads((project/'data/benchmarks_v12/dev/manifest.json').read_text())))
