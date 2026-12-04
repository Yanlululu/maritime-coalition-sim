"""Read stored target-collision frames and actual training metadata; no simulation."""
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone
import hashlib,json,os,sys
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[name]='1'
import numpy as np
PROJECT=Path('/root/autodl-tmp/usv_foundation_v12');sys.path.insert(0,str(PROJECT))
from scripts.audit_release_evidence import EvidenceReader
from env.dynamics import earth_velocity
ROOT=PROJECT/'results/v12/dev/multi_fusion73_400k_mechanism001'
ANALYSIS=ROOT/'mechanism_analysis001'
MAIN=PROJECT/'results/v12/main_training_attempt002/fusion_seed_73'
DEV=PROJECT/'data/benchmarks_v12/dev'
reader=EvidenceReader()
episodes=reader.json(ANALYSIS,'episodes_400k.json','analysis')
config=reader.json(MAIN,'config.json','main')
trainlog=reader.jsonl(MAIN,'train.jsonl','main')
training=[r for r in trainlog if r.get('event') in ('episode','budget_boundary')]
groups=Counter(f"{r['n_usv']}_{r['n_targets']}" for r in training)
library=reader.json(DEV,'manifest.json','dev')
lookup={s['id']:s for g in library['groups'] if g['group'] in ('6_3','9_4') for s in g['scenes'][:4]}
rows=[]
for ep in episodes:
    if ep['reason']!='target_collision': continue
    witness=ep['collision']['matching_endpoint_candidates']
    if len(witness)!=1:
        rows.append(dict(scene_id=ep['scene_id'],method=ep['method'],unresolved_candidates=witness));continue
    pair=witness[0]; i,j=pair['first'],pair['second']
    record=reader.json(ROOT,ep['source_record'],'400k')
    z=reader.npz(ROOT,record['trajectory'],'400k')
    scene=reader.json(DEV,lookup[record['scene_id']]['path'],'dev')
    t=z['time']; assignments=z['assignments']; own=int(assignments[-1,i])
    members=np.flatnonzero(assignments[-1]==j).astype(int).tolist()
    kind='own_assigned_target' if own==j else ('other_active_target' if members else 'pending_target')
    relative_position=z['target_pos'][:,j]-z['state'][:,i,:2]
    distance=np.linalg.norm(relative_position,axis=1)
    boat_velocity=earth_velocity(z['state'][:,i],np.asarray(scene['current']))
    target_velocity=z['target_vel'][:,j]
    direction=relative_position/np.maximum(distance[:,None],1e-30)
    boat_toward=np.einsum('ij,ij->i',direction,boat_velocity)
    target_toward=-np.einsum('ij,ij->i',direction,target_velocity)
    entered=np.flatnonzero((distance[1:]<8)&(distance[:-1]>=8))+1
    last_entry=int(entered[-1]) if len(entered) else (0 if distance[0]<8 else None)
    def snapshot(k):
        return dict(time_s=float(t[k]),distance_m=float(distance[k]),
            own_assignment=int(assignments[k,i]),status=str(z['status'][k,i]),
            boat_ground_velocity_mps=boat_velocity[k].tolist(),target_ground_velocity_mps=target_velocity[k].tolist(),
            relative_velocity_mps=(target_velocity[k]-boat_velocity[k]).tolist(),
            radial_closing_mps=float(boat_toward[k]+target_toward[k]),
            boat_motion_toward_target_mps=float(boat_toward[k]),target_motion_toward_boat_mps=float(target_toward[k]))
    in_own_ring=(assignments[:,i]==j)&(distance>=float(z['r_min']))&(distance<=float(z['r_max']))
    prior_ring=np.flatnonzero(in_own_ring)
    mask=t[1:]>=float(t[-1])-10
    own_filter_changes=np.any(np.abs(z['applied_action'][1:,i]-z['raw_action'][1:,i])>1e-10,axis=1)
    row=dict(scene_id=record['scene_id'],group=record['group'],method=record['method'],vessel=i,collided_target=j,
        collision_time_s=float(t[-1]),ego_assignment=own,ego_status=str(z['status'][-1,i]),
        target_category=kind,target_active_members_at_collision=members,target_confirmed=bool(z['confirmed'][-1,j]),
        identity_resolution=ep['collision']['identity_resolution'],
        last_recorded_entry_below_8m=snapshot(last_entry) if last_entry is not None else None,
        recorded_8m_entry_to_collision_s=float(t[-1]-t[last_entry]) if last_entry is not None else None,
        collision_snapshot=snapshot(-1),
        prior_assigned_ring_frames=int(in_own_ring.sum()),
        last_recorded_time_in_assigned_ring_s=float(t[prior_ring[-1]]) if len(prior_ring) else None,
        max_recorded_target_hold_s=float(z['hold'][:,j].max()),
        ego_safety_action_changes_last_10s=int(own_filter_changes[mask].sum()),
        control_actions_last_10s=int(mask.sum()),
        last_10s_distance_min_m=float(distance[t>=float(t[-1])-10].min()),
        measured_last_interval_relative_velocity_mps=pair['recorded_interval_relative_velocity_mps'])
    rows.append(row)
result=dict(schema='v12-target-collision-observability-followup-v1',created_at_utc=datetime.now(timezone.utc).isoformat(),
    rows=rows,categories=dict(Counter(r.get('target_category','unresolved') for r in rows)),
    ego_statuses=dict(Counter(r.get('ego_status','unresolved') for r in rows)),
    actual_training=dict(config_policy_mode=config['policy_mode'],config_seed=config['seed'],
        library_evidence=config.get('library_evidence'),observed_episode_rows=len(training),
        observed_group_counts=dict(groups),all_recorded_training_n_targets_one=all(r['n_targets']==1 for r in training),
        source_loader_groups=['3_1','4_1','5_1','6_1'],
        statement='Frozen loader restricts training to four single-target groups, corroborated by actual training episode rows; multi-target evaluation is a distribution shift.'),
    limitations=['Unique stored terminal endpoint candidates are not the missing physics-substep last_collision witness.',
        '8m crossing time is sampled at control cadence, not an interpolated exact threshold crossing.',
        'Own-target prior ring entry is descriptive; collision causation cannot be isolated from these mixed-policy-seed historical comparisons.',
        'The minimum-distance observation and 8m Boids threshold are source facts, not a proven sole cause of these failures.'])
out=ANALYSIS/'target_collision_followup001'
if out.exists(): raise FileExistsError(out)
out.mkdir()
(out/'analysis.py').write_text(globals()['ANALYSIS_SOURCE'],encoding='utf-8')
(out/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
manifest=dict(inputs=list(reader.files.values()),outputs=[dict(path=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size)
    for p in sorted(out.iterdir()) if p.is_file()],no_new_simulation=True,no_eval_access=True)
(out/'sha256_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(dict(out=str(out),result=result,manifest_sha256=hashlib.sha256((out/'sha256_manifest.json').read_bytes()).hexdigest()),allow_nan=False))
