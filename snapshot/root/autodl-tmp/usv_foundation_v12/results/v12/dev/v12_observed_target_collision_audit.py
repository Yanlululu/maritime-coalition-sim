"""Read actual recorded states only; no World, target model, policy or rollout."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
ROOT=Path('/root/autodl-tmp/usv_foundation_v12')
SOURCE=ROOT/'results/v12/main_training_attempt003/fusion_seed_41/multi_dev_000100000'
OUT=ROOT/'results/v12/dev/observed_target_collision_audit001'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
OUT.mkdir(exist_ok=False)
manifest=json.loads((SOURCE/'evaluation_manifest.json').read_text())
jobs={j['record_path']:j for j in manifest['jobs']};rows=[];files={str(SOURCE/'evaluation_manifest.json'):sha(SOURCE/'evaluation_manifest.json')}
for relative,job in jobs.items():
    path=SOURCE/relative;record=json.loads(path.read_text())
    if not record['reason'].endswith('collision'):continue
    trajectory=SOURCE/record['trajectory'];files[str(path)]=sha(path);files[str(trajectory)]=sha(trajectory)
    with np.load(trajectory,allow_pickle=False) as z:
        time=z['time'];collision=record['terminal_collision'];i,j=collision['first'],collision['second']
        before=-2;assignment=int(z['assignments'][before,i]);status=str(z['status'][before,i])
        row={'scene_id':record['scene_id'],'method':record['method'],'reason':record['reason'],'time':record['elapsed_s'],
             'boat':i,'colliding_object':j,'assigned_target':assignment,'member_status':status,'idle_override':bool(z['idle_override'][before,i])}
        if record['reason']=='target_collision':
            row['target_relationship']='assigned' if j==assignment else 'external'
            # The last control boundary precedes the swept continuous collision.
            indices=np.flatnonzero((time>=time[-1]-5.) & (np.arange(len(time))<len(time)-1))
            p=z['state'][indices,i,:2];yaw=z['state'][indices,i,2];u=z['state'][indices,i,3];v=z['state'][indices,i,4]
            velocity=np.stack((u*np.cos(yaw)-v*np.sin(yaw),u*np.sin(yaw)+v*np.cos(yaw)),axis=1)+np.asarray(job['scene']['current'])
            delta=z['target_pos'][indices,j]-p;distance=np.linalg.norm(delta,axis=1)
            relative_velocity=z['target_vel'][indices,j]-velocity
            closing=-np.einsum('ij,ij->i',delta,relative_velocity)/np.maximum(distance,1e-12)
            observed=[]
            for k in indices:
                own=int(z['assignments'][k,i]);others=np.flatnonzero(~z['confirmed'][k]);others=others[others!=own]
                nearest=int(others[np.argmin(np.linalg.norm(z['target_pos'][k,others]-z['state'][k,i,:2],axis=1))]) if len(others) else -1
                observed.append(nearest==j)
            raw=z['raw_action'][indices,i];total_raw_thrust=np.sum(750*raw+250,axis=1)
            last=distance<=2*float(z['r_safe']);near_indices=indices[last]
            row.update(observed_window_s=float(time[indices[-1]]-time[indices[0]]),
                nearest_external_context_fraction=float(np.mean(observed)) if j!=assignment else None,
                assigned_target_already_in_ego=(j==assignment),
                minimum_recorded_range_m=float(distance.min()),first_recorded_range_m=float(distance[0]),
                median_observed_closing_speed_mps=float(np.median(closing)),
                median_body_surge_mps=float(np.median(u)),
                near_10m_control_samples=int(last.sum()),
                nonpositive_raw_total_thrust_fraction_near=float(np.mean(total_raw_thrust[last]<=0)) if last.any() else None,
                first_10m_boundary_to_terminal_s=float(time[-1]-time[near_indices[0]]) if len(near_indices) else None,
                target_confirmed_before_collision=bool(z['confirmed'][before,j]))
        rows.append(row)
targets=[r for r in rows if r['reason']=='target_collision'];external=[r for r in targets if r['target_relationship']=='external']
result={'schema':'usv-observed-target-collision-audit-v1','at_utc':datetime.now(timezone.utc).isoformat(),
    'input_episodes':len(jobs),'collision_episodes':len(rows),'target_collision_episodes':len(targets),
    'assigned_target_collisions':len(targets)-len(external),'external_target_collisions':len(external),
    'idle_colliding_boats':sum(r['member_status']=='IDLE' for r in rows),
    'already_confirmed_collision_targets':sum(r['target_confirmed_before_collision'] for r in targets),
    'external_threat_nearest_context_fractions':[r['nearest_external_context_fraction'] for r in external],
    'World_steps':0,'optimizer_updates':0,'target_internal_model_calls':0,'records':rows,'source_files':files,
    'harness_sha256':sha(__file__),'formal_evaluation':False,
    'limitations':'Descriptive sample from one early controller and8dev scenarios under4 schedulers; methods share cases. Recorded endpoints characterize observability, not a continuous-time safety proof or causal attribution. Raw-thrust sign is not a braking-distance estimate.'}
(OUT/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ('records','source_files','limitations')}))
print(json.dumps({'summary_sha256':sha(OUT/'summary.json'),'records':rows}))
