"""Post hoc analysis of 32 fixed dev outcomes and their 30k history; no simulation."""
from pathlib import Path
from collections import Counter,defaultdict
from datetime import datetime,timezone
import csv,hashlib,json,math,os,sys

for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[name]='1'
import numpy as np
PROJECT=Path('/root/autodl-tmp/usv_foundation_v12')
sys.path.insert(0,str(PROJECT))
from scripts.audit_release_evidence import EvidenceReader
from env.dynamics import earth_velocity

NEW=PROJECT/'results/v12/dev/multi_fusion73_400k_mechanism001'
OLD=PROJECT/'results/v12/dev/multi_interface_attempt002'
DEV=PROJECT/'data/benchmarks_v12/dev'
OUT=NEW/'mechanism_analysis001'
SHA='c27da63f61fbbd7687f684acba42e52d0a1a5265ed79290e341f890580828d90'
REASONS=('safe_success','intra_collision','inter_collision','target_collision','timeout')
reader=EvidenceReader()
exit_info=reader.json(NEW,'cli_exit.json','400k')
audit=reader.json(NEW,'execution_chain_audit.json','400k')
assert exit_info['returncode']==0 and audit['checks_passed'] and audit['episodes']==32
protocol=reader.json(NEW,'diagnostic_protocol.json','400k')
new_manifest=reader.json(NEW,'evaluation_manifest.json','400k')
old_manifest=reader.json(OLD,'evaluation_manifest.json','30k')
library=reader.json(DEV,'manifest.json','dev')
assert library['split']=='dev' and new_manifest['definition']['partial']
assert not new_manifest['definition']['efficacy_calibrations']
lookup={s['id']:s for g in library['groups'] if g['group'] in ('6_3','9_4') for s in g['scenes'][:4]}

def status(value):
    return value.decode() if isinstance(value,bytes) else str(value)

def chord_min(a,b):
    change=b-a
    fraction=float(np.clip(-np.dot(a,change)/max(np.dot(change,change),1e-30),0,1))
    return float(np.linalg.norm(a+fraction*change))

def collision_details(record,z,scene):
    if not record['reason'].endswith('collision'): return None
    boats=z['state'][-1]; positions=boats[:,:2]; targets=z['target_pos'][-1]
    velocities=earth_velocity(boats,np.asarray(scene['current']))
    target_velocities=z['target_vel'][-1]
    dt=float(z['time'][-1]-z['time'][-2])
    observed_boat_velocity=(positions-z['state'][-2,:,:2])/dt
    observed_target_velocity=(targets-z['target_pos'][-2])/dt
    assignments=z['assignments'][-1]; safe=float(z['r_safe'])
    candidates=[]
    def pair(kind,i,j,p1,p2,v1,v2,old1,old2,obs1,obs2):
        relative_position=p2-p1; relative_velocity=v2-v1
        distance=float(np.linalg.norm(relative_position))
        chord=chord_min(old2-old1,relative_position)
        if distance>=safe and chord>=safe: return
        candidates.append(dict(kind=kind,first=i,second=j,
            terminal_endpoint_distance_m=distance,last_control_interval_chord_min_m=chord,
            endpoint_violates=distance<safe,
            assignments=[int(assignments[i]),int(assignments[j])] if kind!='target_collision' else [int(assignments[i]),'target'],
            statuses=[status(z['status'][-1,i]),status(z['status'][-1,j])] if kind!='target_collision' else [status(z['status'][-1,i]),'target'],
            first_ground_velocity_mps=v1.tolist(),second_ground_velocity_mps=v2.tolist(),
            instantaneous_relative_velocity_mps=relative_velocity.tolist(),
            instantaneous_relative_speed_mps=float(np.linalg.norm(relative_velocity)),
            instantaneous_radial_closing_speed_mps=-float(np.dot(relative_position,relative_velocity))/max(distance,1e-30),
            recorded_interval_relative_velocity_mps=(obs2-obs1).tolist(),
            recorded_interval_s=dt))
    for i in range(len(boats)):
        for j in range(i+1,len(boats)):
            kind='intra_collision' if assignments[i]>=0 and assignments[i]==assignments[j] else 'inter_collision'
            pair(kind,i,j,positions[i],positions[j],velocities[i],velocities[j],
                 z['state'][-2,i,:2],z['state'][-2,j,:2],observed_boat_velocity[i],observed_boat_velocity[j])
        for j in range(record['n_targets']):
            if z['confirmed'][-1,j]: continue
            pair('target_collision',i,j,positions[i],targets[j],velocities[i],target_velocities[j],
                 z['state'][-2,i,:2],z['target_pos'][-2,j],observed_boat_velocity[i],observed_target_velocity[j])
    matching=[p for p in candidates if p['kind']==record['reason'] and p['endpoint_violates']]
    chord_matches=[p for p in candidates if p['kind']==record['reason']]
    return dict(reason=record['reason'],time_s=record['elapsed_s'],
        identity_resolution='unique_matching_terminal_endpoint_pair' if len(matching)==1 else
            'ambiguous_terminal_candidates' if matching else 'chord_candidates_only',
        matching_endpoint_candidates=matching,all_recorded_candidates=candidates,
        matching_chord_candidate_count=len(chord_matches),
        limitation='last_collision physics-substep witness is not serialized; chord is a recorded-control-frame approximation')

def analyze(root,label):
    episodes=[]; task_rows=[]; wait_rows=[]; reinforcement_rows=[]; grouped=defaultdict(list)
    for path in sorted((root/'episodes').rglob('*.json')):
        r=reader.json(root,str(path.relative_to(root)),label)
        assert r['scene_id'] in lookup and r['scene_sha256']==lookup[r['scene_id']]['sha256']
        if label=='400k': assert r['checkpoint_sha256']==SHA
        scene=reader.json(DEV,lookup[r['scene_id']]['path'],'dev')
        assert scene['split']=='dev'
        z=reader.npz(root,r['trajectory'],label)
        events=reader.jsonl(root,r['events'],label)
        t=z['time']; a=z['assignments']; n=r['n_targets']
        starts=[e for e in events if e['kind']=='task_started']
        reinforcements=[e for e in events if e['kind']=='task_reinforced']
        waits=[e for e in events if e['kind']=='wait_for_crew_finished' and e.get('actual_wait') is True]
        starts_by_id={e['wait_id']:e for e in events if e['kind']=='wait_for_crew_started'}
        # Reconstruct action-time ownership from recorded dispatch events only.
        post=a[:-1].copy()
        for e in starts+reinforcements:
            k=int(np.argmin(np.abs(t-e['time'])))
            assert abs(float(t[k])-e['time'])<1e-6 and k<len(post)
            post[k,e['members']]=int(e['target_id'])
        episode_tasks=[]
        for j,spec in enumerate(scene['targets']):
            assigned=(a==j).sum(axis=1)>0
            active=assigned & ~z['confirmed'][:,j]
            enough=z['valid_counts'][:,j]>=3
            covered=enough & (z['gaps'][:,j]<=float(z['phi_gap_max']))
            bad=active & enough & ~covered
            good=active & covered
            hold=z['hold'][:,j]
            resets=(hold[:-1]>1e-8)&(hold[1:]<=1e-8)&(~z['confirmed'][1:,j])
            start=next((float(e['time']) for e in starts if int(e['target_id'])==j),None)
            confirmed=bool(z['confirmed'][-1,j]); deadline=float(spec['deadline'])
            if confirmed: phase='confirmed'
            elif not assigned.any(): phase='never_dispatched'
            elif int(z['valid_counts'][:,j].max())<3: phase='never_three_valid_in_saved_frames'
            elif not good.any(): phase='three_valid_but_no_saved_angular_coverage'
            else: phase='saved_coverage_without_confirmation'
            row=dict(label=label,group=r['group'],method=r['method'],scene_id=r['scene_id'],target_id=j,
                episode_reason=r['reason'],target_difficulty=spec['difficulty'],confirmed=confirmed,
                deadline_s=deadline,started_at_s=start,completion_s=r['completion_times'][j],
                dispatch_slack_s=None if start is None else deadline-start,
                remaining_at_episode_end_s=deadline-float(t[-1]),
                unstarted=start is None and not confirmed,
                deadline_expired_unconfirmed=not confirmed and float(t[-1])>=deadline-1e-7,
                max_valid_count=int(z['valid_counts'][:,j].max()),
                three_valid_gap_bad_frames=int(bad.sum()),
                three_valid_gap_bad_right_endpoint_exposure_s=float(np.sum(np.diff(t)[bad[1:]])),
                good_coverage_frames=int(good.sum()),max_recorded_hold_s=float(hold.max()),
                visible_hold_resets=int(resets.sum()),
                visible_hold_reset_times_s=t[1:][resets].tolist(),
                final_valid_count=int(z['valid_counts'][-1,j]),
                final_gap_deg=float(np.rad2deg(z['gaps'][-1,j])),
                final_hold_s=float(hold[-1]),recorded_phase=phase,
                global_collision_censored=not confirmed and r['reason'].endswith('collision'))
            episode_tasks.append(row); task_rows.append(row)
        real_waits=[]
        for e in waits:
            began=starts_by_id[e['wait_id']]
            k=min(int(np.argmin(np.abs(t-began['time']))),len(post)-1)
            crew=began['members']; busy=[int(i) for i in crew if post[k,i]>=0]
            row=dict(label=label,group=r['group'],method=r['method'],scene_id=r['scene_id'],
                target_id=e['target_id'],wait_id=e['wait_id'],start_s=float(began['time']),end_s=float(e['time']),
                duration_s=float(e['duration_s']),outcome=e['outcome'],members=crew,
                busy_members_after_same_time_dispatch=busy,idle_count_after_dispatch=int((post[k]<0).sum()))
            real_waits.append(row); wait_rows.append(row)
        episode_reinforcements=[]
        for e in reinforcements:
            j=int(e['target_id']); k=min(int(np.argmin(np.abs(t-e['time']))),len(post)-1)
            arrivals=[]
            for i in e['members']:
                distances=np.linalg.norm(z['state'][:,i,:2]-z['target_pos'][:,j],axis=1)
                eligible=(t>=e['time']-1e-8)&(a[:,i]==j)&(distances>=float(z['r_min']))&(distances<=float(z['r_max']))
                index=np.flatnonzero(eligible)
                arrivals.append(dict(member=int(i),first_recorded_effective_time_s=float(t[index[0]]) if len(index) else None))
            row=dict(label=label,group=r['group'],method=r['method'],scene_id=r['scene_id'],target_id=j,
                dispatched_at_s=float(e['time']),added_members=e['members'],
                crew_size_after_dispatch=int((post[k]==j).sum()),arrivals=arrivals)
            episode_reinforcements.append(row); reinforcement_rows.append(row)
        assert len(waits)==r['wait_for_crew_count'] and len(reinforcements)==r['reinforcement_count']
        row={k:r[k] for k in ('group','method','scene_id','scene_sha256','trained_seed','checkpoint_sha256','reason','elapsed_s','confirmed_count','n_targets','constraint_violations','safety_interventions','idle_override_vessel_steps') if k in r}
        row.update(label=label,source_record=str(path.relative_to(root)),
            real_wait_segments=len(waits),real_wait_seconds=sum(e['duration_s'] for e in waits),
            waits_with_busy_crew=sum(bool(e['busy_members_after_same_time_dispatch']) for e in real_waits),
            real_reinforcements=len(reinforcements),reinforced_members=sum(len(e['members']) for e in reinforcements),
            unstarted_targets=sum(x['unstarted'] for x in episode_tasks),
            expired_unconfirmed_targets=sum(x['deadline_expired_unconfirmed'] for x in episode_tasks),
            three_valid_gap_bad_targets=sum(x['three_valid_gap_bad_frames']>0 for x in episode_tasks),
            three_valid_gap_bad_frames=sum(x['three_valid_gap_bad_frames'] for x in episode_tasks),
            visible_hold_resets=sum(x['visible_hold_resets'] for x in episode_tasks),
            task_phase_counts=dict(Counter(x['recorded_phase'] for x in episode_tasks)),
            collision=collision_details(r,z,scene))
        episodes.append(row); grouped[r['group'],r['method']].append(row)
    assert len(episodes)==32
    aggregates=[]
    for (group,method),rows in sorted(grouped.items()):
        reasons=Counter(r['reason'] for r in rows)
        aggregates.append(dict(label=label,group=group,method=method,episodes=len(rows),
            **{key:reasons[key] for key in REASONS},
            **{key:sum(r[key] for r in rows) for key in ('confirmed_count','n_targets','constraint_violations',
                'real_wait_segments','real_wait_seconds','waits_with_busy_crew','real_reinforcements','reinforced_members',
                'unstarted_targets','expired_unconfirmed_targets','three_valid_gap_bad_targets','three_valid_gap_bad_frames','visible_hold_resets')}))
    return dict(episodes=episodes,tasks=task_rows,waits=wait_rows,reinforcements=reinforcement_rows,aggregate=aggregates)

new=analyze(NEW,'400k'); old=analyze(OLD,'30k')
old_by_key={(r['scene_sha256'],r['method']):r for r in old['episodes']}
paired=[]
for r in new['episodes']:
    prior=old_by_key[r['scene_sha256'],r['method']]
    paired.append(dict(scene_id=r['scene_id'],scene_sha256=r['scene_sha256'],method=r['method'],
        old_reason=prior['reason'],new_reason=r['reason'],
        old_confirmed=prior['confirmed_count'],new_confirmed=r['confirmed_count'],
        old_unstarted=prior['unstarted_targets'],new_unstarted=r['unstarted_targets'],
        old_waits=prior['real_wait_segments'],new_waits=r['real_wait_segments'],
        old_gap_bad_frames=prior['three_valid_gap_bad_frames'],new_gap_bad_frames=r['three_valid_gap_bad_frames'],
        old_visible_hold_resets=prior['visible_hold_resets'],new_visible_hold_resets=r['visible_hold_resets']))

def totals(data):
    rows=data['episodes']; reasons=Counter(r['reason'] for r in rows)
    collisions=[r for r in rows if r['collision']]
    matches=[pair for r in collisions for pair in r['collision']['matching_endpoint_candidates']]
    return dict(episodes=len(rows),terminals={key:reasons[key] for key in REASONS},
        **{key:sum(r[key] for r in rows) for key in ('confirmed_count','n_targets','constraint_violations','real_wait_segments',
            'real_wait_seconds','real_reinforcements','reinforced_members','unstarted_targets',
            'expired_unconfirmed_targets','three_valid_gap_bad_targets','three_valid_gap_bad_frames','visible_hold_resets')},
        target_phase_counts=dict(Counter(t['recorded_phase'] for t in data['tasks'])),
        collision_identity_resolution=dict(Counter(r['collision']['identity_resolution'] for r in collisions)),
        collision_status_pairs=dict(Counter('/'.join(p['statuses']) for p in matches)),
        tasks_unstarted_in_timeout=sum(t['unstarted'] and t['episode_reason']=='timeout' for t in data['tasks']),
        tasks_collision_censored=sum(t['global_collision_censored'] for t in data['tasks']))

summary=dict(schema='v12-fixed32-multitarget-mechanism-analysis-v1',analyzed_at_utc=datetime.now(timezone.utc).isoformat(),
    no_new_simulation=True,no_eval_access=True,new_checkpoint_sha256=SHA,
    actual_cli_exit=exit_info,evidence_audit_passed=audit['checks_passed'],
    new_totals=totals(new),old_totals=totals(old),aggregate=new['aggregate'],historical_aggregate=old['aggregate'],
    terminal_transitions=dict(Counter(p['old_reason']+' -> '+p['new_reason'] for p in paired)),
    paired_scene_methods=len(paired),same_scene_sha_pairs=True,
    new_execution_policy=new_manifest['definition'].get('execution_policy'),
    old_execution_policy=old_manifest['definition'].get('execution_policy'),
    new_implementation=new_manifest['definition']['implementation'],old_implementation=old_manifest['definition']['implementation'],
    limitations=['Different policy seed/attempt/step and ALNS seed; not a training-duration causal ablation.',
        'Current common IDLE execution layer differs from historical 32-episode diagnostic.',
        'Uncalibrated planning estimator; no estimator calibration or formal performance ranking.',
        'Stored frames are control cadence: visible hold resets are a lower bound, not all physics-substep resets.',
        'Physics-substep last_collision witness is not stored; report terminal candidates and ambiguity, never invent the selected pair.',
        'Relative velocities derive from actual recorded states/current/target_vel; the separate finite difference is the recorded last-control-interval average.',
        'Only four fixed scenes per group/method; failures and censored unfinished tasks are retained.'])

if OUT.exists(): raise FileExistsError('Refusing to overwrite an existing analysis archive')
OUT.mkdir()
source=globals().get('ANALYSIS_SOURCE')
if source is None: raise RuntimeError('Archival analysis source must be supplied explicitly')
(OUT/'analysis.py').write_text(source,encoding='utf-8')
for name,value in [('summary.json',summary),('episodes_400k.json',new['episodes']),('tasks_400k.json',new['tasks']),
                   ('waits_400k.json',new['waits']),('reinforcements_400k.json',new['reinforcements']),
                   ('historical_30k.json',old),('paired_descriptive_comparison.json',paired)]:
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
for name,rows in [('terminal_table.csv',new['aggregate']),('historical_terminal_table.csv',old['aggregate'])]:
    with (OUT/name).open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
files=[dict(path=p.name,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(OUT.iterdir()) if p.is_file()]
archive=dict(schema='usv-mechanism-analysis-input-sha256-v1',source_files=files,
    input_files=list(reader.files.values()),raw_evidence_unchanged=True,
    no_new_simulation=True,no_eval_access=True)
(OUT/'sha256_manifest.json').write_text(json.dumps(archive,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(dict(out=str(OUT),summary={k:summary[k] for k in ('analyzed_at_utc','actual_cli_exit','evidence_audit_passed',
    'new_totals','old_totals','aggregate','historical_aggregate','terminal_transitions','paired_scene_methods')},
    collisions=[dict(scene_id=r['scene_id'],method=r['method'],group=r['group'],**r['collision']) for r in new['episodes'] if r['collision']],
    archive_manifest_sha256=hashlib.sha256((OUT/'sha256_manifest.json').read_bytes()).hexdigest()),ensure_ascii=False,allow_nan=False))
