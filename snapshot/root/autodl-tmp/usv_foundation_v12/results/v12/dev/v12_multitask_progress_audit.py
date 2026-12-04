"""Decompose recorded development mission failures without replaying physics."""
from pathlib import Path
from datetime import datetime,timezone
from collections import Counter,defaultdict
import hashlib,json,os
os.sched_setaffinity(0,{193});os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
ROOT=Path('/root/autodl-tmp/usv_foundation_v12')
OUT=ROOT/'results/v12/dev/multi_progress_audit001';OUT.mkdir(exist_ok=False)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
task_rows=[];sources={};summaries=[]
for step in (100000,200000):
    root=ROOT/f'results/v12/main_training_attempt003/fusion_seed_41/multi_dev_{step:09d}'
    manifest=root/'evaluation_manifest.json';sources[str(manifest)]=sha(manifest)
    aggregate=defaultdict(Counter);starts=defaultdict(list)
    for job in json.loads(manifest.read_text())['jobs']:
        record_path=root/job['record_path'];r=json.loads(record_path.read_text())
        event_path=root/r['events'];trajectory=root/r['trajectory']
        for p in (record_path,event_path,trajectory):sources[str(p)]=sha(p)
        events=[json.loads(x) for x in event_path.read_text().splitlines()]
        began={int(e['target_id']):float(e['time']) for e in events if e['kind']=='task_started'}
        cfg=r['effective_world_config']
        with np.load(trajectory,allow_pickle=False) as z:
            for j,spec in enumerate(job['scene']['targets']):
                complete=bool(z['confirmed'][-1,j]);valid=z['valid_counts'][:,j];hold=z['hold'][:,j];gaps=z['gaps'][:,j]
                if complete:stage='confirmed'
                elif j not in began:stage='not_dispatched'
                elif max(valid)<3:stage='never_three_effective_members'
                elif max(hold)>0:stage='hold_started_but_not_confirmed'
                elif not np.any((valid>=3)&(gaps<=cfg['phi_gap_max'])):stage='three_members_but_no_angular_coverage'
                else:stage='instantaneous_geometry_without_retained_hold'
                row={'checkpoint_step':step,'scene_id':r['scene_id'],'scene_sha256':r['scene_sha256'],
                    'method':r['method'],'mission_terminal':r['reason'],'target_id':j,'difficulty':spec['difficulty'],
                    'stage_at_mission_end':stage,'dispatched_at':began.get(j),'global_terminal_at':r['elapsed_s'],
                    'target_deadline':spec['deadline'],'is_limiting_deadline':not complete and abs(spec['deadline']-r['elapsed_s'])<1e-8,
                    'max_effective_count':int(max(valid)),'max_recorded_hold_s':float(max(hold)),
                    'hold_resets':r['hold_reset_counts'][j],
                    'observed_active_duration_s':None if j not in began else r['elapsed_s']-began[j]}
                task_rows.append(row)
                aggregate[(r['method'],r['reason'])][stage]+=1
                if j in began:starts[r['method']].append(began[j])
    for (method,terminal),counts in sorted(aggregate.items()):
        summaries.append({'step':step,'method':method,'mission_terminal':terminal,'task_stage_counts':dict(counts)})
result={'schema':'usv-observed-mission-progress-audit-v1','at_utc':datetime.now(timezone.utc).isoformat(),
    'summaries':summaries,'task_records':task_rows,'source_files':sources,'harness_sha256':sha(__file__),
    'World_steps':0,'optimizer_updates':0,'formal_evaluation':False,
    'limitations':'Observed target stages at a global mission terminal, not new terminal labels. Other targets may be cut off by an earlier collision or another task deadline. Eight development scenes are shared across four schedulers; counts are dependent. The planning estimator is the declared uncalibrated placeholder in these training-monitor runs. No physical failure is replaced by an estimated duration.'}
(OUT/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
print(json.dumps({'summary_sha256':sha(OUT/'summary.json'),'summaries':summaries}))
