"""Recorded-state analysis only; no resimulation, smoothing or target oracle."""
from pathlib import Path
import csv,hashlib,json,sys
import numpy as np
project=Path('/root/autodl-tmp/usv_foundation_v12');sys.path.insert(0,str(project))
from env.dynamics import derivative,earth_velocity,to_thrust,wrap
from scripts.audit_release_evidence import audit_trajectory,audit_events,audit_idle_execution,audit_fusion
from data.records import validate_execution_policy
root=project/'results/v12/dev/sac120k_failure_diagnostic001'
protocol=json.loads((root/'diagnostic_protocol.json').read_text())
manifest=json.loads((root/'evaluation_manifest.json').read_text())
assert manifest['definition']['partial'] is True
dev=project/'data/benchmarks_v12/dev'
summaries=[]
for selection in protocol['selected']:
    original=selection['record'];scene_id=original['scenario_id'];group=f"{original['n_usv']}_1"
    record_path=root/'episodes'/group/'SAC'/'seed-41'/f'{scene_id}.json'
    rec=json.loads(record_path.read_text())
    same=dict(reason=rec['reason']==original['reason'],elapsed_s=rec['elapsed_s']==original['elapsed_s'],
              control_calls=rec['control_calls']==original['policy_steps'],confirmed=rec['confirmed_count']==original['confirmed'],
              safety_interventions=rec['safety_interventions']==original['safety_interventions'],
              scene_sha256=rec['scene_sha256']==original['scenario_sha256'],
              checkpoint_sha256=rec['checkpoint_sha256']==protocol['checkpoint_sha256'])
    assert all(same.values()),(scene_id,same)
    with np.load(root/rec['trajectory'],allow_pickle=False) as data:z={key:data[key] for key in data.files}
    events=[json.loads(s) for s in (root/rec['events']).read_text().splitlines()]
    validate_execution_policy(rec,manifest['definition'])
    audit_trajectory(rec,z);post,_=audit_events(rec,z,events);audit_idle_execution(rec,z,post);audit_fusion(rec,z,post)
    assert not z['idle_override'].any() and np.all(z['fusion_weights']==1.)
    assert rec['completion_times']==[None]
    raw_scene=(dev/original['scenario_path']).read_bytes()
    assert hashlib.sha256(raw_scene).hexdigest()==original['scenario_sha256']
    scene=json.loads(raw_scene);assert scene['split']=='dev'
    times=z['time'];state=z['state'];velocity=earth_velocity(state,np.asarray(scene['current']))
    relative=state[:,:,:2]-z['target_pos'][:,0,None,:]
    distance=np.linalg.norm(relative,axis=2);normal=relative/np.maximum(distance[:,:,None],1e-12)
    boat_radial=np.sum(normal*velocity,axis=2)
    target_radial=np.sum(normal*z['target_vel'][:,0,None,:],axis=2)
    radial=boat_radial-target_radial
    target_bearing=np.arctan2(-relative[:,:,1],-relative[:,:,0])
    heading_error=np.degrees(wrap(target_bearing-state[:,:,2]))
    raw=z['raw_action'][1:];applied=z['applied_action'][1:]
    raw_thrust=to_thrust(raw);applied_thrust=z['thrust'][1:]
    raw_rates=derivative(state[:-1],raw_thrust,np.asarray(scene['current']))
    applied_rates=derivative(state[:-1],applied_thrust,np.asarray(scene['current']))
    start=float(times[-1]-10.)
    indices=np.flatnonzero(times[1:]>start)
    duration=np.maximum(0.,times[indices+1]-np.maximum(times[indices],start))
    closest=np.argmin(distance,axis=1);uid=int(closest[-1])
    def snapshot(k):
        action_index=min(k,len(raw)-1)
        return dict(time_s=float(times[k]),vessel_id=uid,distance_m=float(distance[k,uid]),
                    closest_vessel_id=int(closest[k]),relative_radial_velocity_mps=float(radial[k,uid]),
                    vessel_radial_velocity_mps=float(boat_radial[k,uid]),target_radial_velocity_mps=float(target_radial[k,uid]),
                    body_u_v_r=state[k,uid,3:].tolist(),heading_deg=float(np.degrees(state[k,uid,2])),
                    heading_error_to_target_deg=float(heading_error[k,uid]),target_velocity=z['target_vel'][k,0].tolist(),
                    target_heading_deg=float(np.degrees(z['target_heading'][k,0])),
                    command_from_time_s=float(times[action_index]),
                    raw_action=raw[action_index,uid].tolist(),applied_action=applied[action_index,uid].tolist(),
                    raw_thrust_N=raw_thrust[action_index,uid].tolist(),applied_thrust_N=applied_thrust[action_index,uid].tolist(),
                    raw_surge_force_N=float(raw_thrust[action_index,uid].sum()),applied_surge_force_N=float(applied_thrust[action_index,uid].sum()),
                    raw_body_du_mps2=float(raw_rates[action_index,uid,3]),applied_body_du_mps2=float(applied_rates[action_index,uid,3]))
    selected_indices=sorted(set([int(np.argmin(abs(times-t))) for t in (start,times[-1]-5,times[-1]-2,times[-1]-1,times[-1]-.5,times[-1])]+[len(times)-2]))
    output=root/'diagnostics'/scene_id;output.mkdir(parents=True,exist_ok=True)
    columns=['command_time_s','interval_end_s','window_overlap_s','vessel_id','closest_vessel_id','distance_m',
             'relative_radial_velocity_mps','vessel_radial_velocity_mps','target_radial_velocity_mps',
             'u_mps','v_mps','r_radps','heading_deg','heading_error_to_target_deg',
             'raw_left','raw_right','applied_left','applied_right','raw_left_N','raw_right_N','applied_left_N','applied_right_N',
             'raw_surge_force_N','applied_surge_force_N','raw_du_mps2','applied_du_mps2','safety_changed']
    with (output/'last10s.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader()
        for offset,k in enumerate(indices):
            for i in range(state.shape[1]):
                writer.writerow(dict(zip(columns,[float(times[k]),float(times[k+1]),float(duration[offset]),i,int(closest[k]),float(distance[k,i]),
                    float(radial[k,i]),float(boat_radial[k,i]),float(target_radial[k,i]),
                    *state[k,i,3:].tolist(),float(np.degrees(state[k,i,2])),float(heading_error[k,i]),
                    *raw[k,i].tolist(),*applied[k,i].tolist(),*raw_thrust[k,i].tolist(),*applied_thrust[k,i].tolist(),
                    float(raw_thrust[k,i].sum()),float(applied_thrust[k,i].sum()),float(raw_rates[k,i,3]),float(applied_rates[k,i,3]),
                    bool(np.any(abs(raw[k,i]-applied[k,i])>1e-10))])))
    force=raw_thrust[indices,uid].sum(axis=1);body_u=state[indices,uid,3]
    changed=np.any(abs(raw[:,uid]-applied[:,uid])>1e-10,axis=1)
    intervention_indices=np.flatnonzero(changed)
    raw_brake=force*body_u<0
    damped_surge=raw_rates[indices,uid,3]*body_u<0
    heading_span=np.degrees(np.unwrap(z['target_heading'][indices[0]:,0]))
    threshold_rows={}
    for threshold in (13.,10.,8.,6.):
        matching=indices[distance[indices,uid]<=threshold]
        threshold_rows[str(threshold)]=snapshot(int(matching[0])) if len(matching) else None
    summary=dict(scene_id=scene_id,difficulty=selection['difficulty'],mode=original['mode'],validation_original_index=selection['original_index'],
        validation_match=same,recorded_evidence_audits='PASS',idle_override_steps=0,pure_sac_theta_one=True,
        reason=rec['reason'],termination_time_s=rec['elapsed_s'],confirmed=rec['confirmed_count'],completion_times=rec['completion_times'],
        terminal_closest_vessel_id=uid,terminal_ranges_m=distance[-1].tolist(),minimum_global_separation_m=rec['minimum_separation'],
        window_s=[start,float(times[-1])],sampled_interval_count=len(indices),
        boundary_sample_note='CSV includes the preceding stored control state when its interval overlaps the window; no state interpolation or smoothing.',
        snapshots=[snapshot(k) for k in selected_indices],threshold_observations=threshold_rows,
        selected_vessel_window=dict(mean_sampled_boat_radial_mps=float(np.average(boat_radial[indices,uid],weights=duration)),
            mean_sampled_target_radial_mps=float(np.average(target_radial[indices,uid],weights=duration)),
            mean_sampled_relative_radial_mps=float(np.average(radial[indices,uid],weights=duration)),
            raw_thrust_opposes_body_surge_s=float(duration[raw_brake].sum()),
            raw_instantaneous_surge_deceleration_sample_duration_s=float(duration[damped_surge].sum()),
            raw_positive_surge_force_s=float(duration[force>0].sum()),
            target_heading_change_deg=float(heading_span[-1]-heading_span[0]),
            target_heading_span_deg=float(heading_span.max()-heading_span.min())),
        selected_vessel_safety_interventions=[snapshot(int(k)) for k in intervention_indices],
        trajectory=str(Path(rec['trajectory'])),last10s_csv=str((output/'last10s.csv').relative_to(root)),
        checkpoint_sha256=rec['checkpoint_sha256'],scene_sha256=rec['scene_sha256'])
    (output/'diagnostic.json').write_text(json.dumps(summary,indent=2))
    summaries.append(summary)
    print('CASE',json.dumps({k:v for k,v in summary.items() if k not in ('snapshots','threshold_observations','selected_vessel_safety_interventions')}))
    for row in summary['snapshots']:print('SNAPSHOT',json.dumps(row))
    print('SAFETY_TIMES',[row['time_s'] for row in summary['selected_vessel_safety_interventions']])
receipt=dict(schema='v12-sac120k-two-failure-summary-v1',formal_evaluation=False,overall_failure_rate_claim=False,
             checkpoint_sha256=protocol['checkpoint_sha256'],cases=summaries,
             source_unchanged=all(hashlib.sha256((project/p).read_bytes()).hexdigest()==s for p,s in protocol['source_sha256'].items()))
(root/'failure_diagnostics.json').write_text(json.dumps(receipt,indent=2))
