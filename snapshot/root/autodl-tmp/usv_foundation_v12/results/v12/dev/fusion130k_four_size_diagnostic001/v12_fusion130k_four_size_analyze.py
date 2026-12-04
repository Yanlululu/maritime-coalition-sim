"""Analyze four recorded trajectories without target prediction or new simulation."""
from pathlib import Path
import csv
import hashlib
import json
import sys
import numpy as np

project = Path('/root/autodl-tmp/usv_foundation_v12')
sys.path.insert(0, str(project))
from env.world import World
from env.dynamics import earth_velocity, wrap
from env.geometry import max_gap
from scripts.audit_release_evidence import audit_trajectory, audit_events, audit_idle_execution, audit_fusion
from data.records import validate_execution_policy

root = project/'results/v12/dev/fusion130k_four_size_diagnostic001'
protocol = json.loads((root/'diagnostic_protocol.json').read_text())
manifest = json.loads((root/'evaluation_manifest.json').read_text())
assert manifest['definition']['partial'] is True
dev = project/'data/benchmarks_v12/dev'
all_arrays, results = {}, []

def qstats(value, weights):
    value = np.asarray(value, dtype=float)
    weights = np.broadcast_to(np.asarray(weights, dtype=float).reshape((-1,) + (1,)*(value.ndim-1)), value.shape)
    values, mass = value.ravel(), weights.ravel()
    take = np.isfinite(values) & (mass > 0)
    if not take.any():
        return None
    values, mass = values[take], mass[take]
    order = np.argsort(values, kind='stable')
    values, mass = values[order], mass[order]
    cumulative = np.cumsum(mass)
    quantiles = {name: float(values[min(int(np.searchsorted(cumulative, fraction*cumulative[-1], side='left')), len(values)-1)])
                 for name, fraction in [('p05',.05),('p50',.5),('p95',.95),('max',1.)]}
    return dict(quantiles, mean=float(np.average(values, weights=mass)), min=float(values[0]))

def first_time(times, condition):
    indices = np.flatnonzero(condition)
    return float(times[indices[0]]) if len(indices) else None

for selected in protocol['selected']:
    m = selected['m']; scene_id = selected['scene_id']
    original = selected['originals'][0]['record'] if selected['originals'] else None
    record_file = root/'episodes'/f'{m}_1'/'ARBoids'/'seed-73'/f'{scene_id}.json'
    record = json.loads(record_file.read_text())
    original_path = original['scenario_path'] if original else selected['entry']['path']
    scene_bytes = (dev/original_path).read_bytes()
    scene = json.loads(scene_bytes)
    assert scene['split'] == 'dev' and hashlib.sha256(scene_bytes).hexdigest() == record['scene_sha256']
    world = World(scene)  # Initial static role identity only; never step or predict.
    pi = np.asarray(world.coalition_configs[0]['pi'], dtype=int)
    with np.load(root/record['trajectory'], allow_pickle=False) as data:
        z = {k: data[k] for k in data.files}
    all_arrays[m] = z
    events = [json.loads(s) for s in (root/record['events']).read_text().splitlines()]
    validate_execution_policy(record, manifest['definition'])
    audit_trajectory(record,z); post,_ = audit_events(record,z,events)
    audit_idle_execution(record,z,post); audit_fusion(record,z,post)
    assert not z['idle_override'].any()
    same = None
    if original:
        same = dict(reason=record['reason']==original['reason'],
                    elapsed_s=record['elapsed_s']==original['elapsed_s'],
                    control_calls=record['control_calls']==original['policy_steps'],
                    confirmed=record['confirmed_count']==original['confirmed'],
                    safety_interventions=record['safety_interventions']==original['safety_interventions'],
                    scene_sha256=record['scene_sha256']==original['scenario_sha256'],
                    checkpoint_sha256=record['checkpoint_sha256']==protocol['checkpoint_sha256'])
        assert all(same.values()), (m,same)
    times, state = z['time'], z['state']
    dt = np.diff(times)
    velocities = earth_velocity(state, np.asarray(scene['current']))
    speed = np.linalg.norm(velocities,axis=-1)
    target_velocity = z['target_vel'][:,0]
    target_speed = np.linalg.norm(target_velocity,axis=-1)
    rel = state[:,:,:2]-z['target_pos'][:,0,None,:]
    rel_velocity = velocities-target_velocity[:,None,:]
    distance = np.linalg.norm(rel,axis=-1)
    radial_rate = np.sum(rel*rel_velocity,axis=-1)/distance
    rmin,rmax,radius = world.r_min,world.r_max,world.radius
    effective = (distance>=rmin)&(distance<=rmax)
    counts = effective.sum(axis=1)
    assert np.array_equal(counts,z['valid_counts'][:,0])
    effective_gap = np.array([max_gap(rel[k,effective[k]]) for k in range(len(times))])
    assert np.allclose(effective_gap,z['gaps'][:,0],rtol=0,atol=1e-12)
    all_member_gap = np.array([max_gap(x) for x in rel])
    enough, all_effective = counts>=3, counts==m
    coverage = enough & (effective_gap<=world.phi_gap_max)
    phase = np.where(target_speed>1e-8,np.arctan2(target_velocity[:,1],target_velocity[:,0]),z['target_heading'][:,0])
    omega = wrap(np.diff(phase))/dt
    tangential_demand = radius*np.abs(omega)
    angles = np.arctan2(rel[:,:,1],rel[:,:,0])
    role_angles = phase[:,None]-2*np.pi*pi[None,:]/m
    role_error = np.degrees(wrap(role_angles-angles))
    references = z['target_pos'][:,0,None,:]+radius*np.stack((np.cos(role_angles),np.sin(role_angles)),axis=-1)
    role_position_error = np.linalg.norm(references-state[:,:,:2],axis=-1)
    orbit_rate = (rel[:,:,0]*rel_velocity[:,:,1]-rel[:,:,1]*rel_velocity[:,:,0])/distance**2
    orbit_in_motion_frame = orbit_rate[:-1]-omega[:,None]
    ring_error = distance-radius
    ring_violation = np.maximum(np.maximum(rmin-distance,distance-rmax),0.)
    hold = z['hold'][:,0]
    total = float(dt.sum())
    seconds = lambda cond: float(dt[np.asarray(cond)[:-1]].sum())
    later = np.maximum(0,times[1:]-np.maximum(times[:-1],times[-1]-10.))
    def window_stats(weights):
        duration = float(weights.sum())
        mask = weights>0
        return dict(duration_s=duration,
                    target_speed_mps=qstats(target_speed[:-1],weights),
                    vessel_speed_mps=qstats(speed[:-1],weights),
                    abs_ring_radius_error_m=qstats(abs(ring_error[:-1]),weights),
                    ring_band_violation_m=qstats(ring_violation[:-1],weights),
                    at_least_3_effective_fraction=float(np.dot(weights,enough[:-1])/duration),
                    all_effective_fraction=float(np.dot(weights,all_effective[:-1])/duration),
                    count_and_gap_eligible_fraction=float(np.dot(weights,coverage[:-1])/duration),
                    effective_gap_deg_when_ge3=qstats(np.degrees(effective_gap[:-1]),weights*enough[:-1]),
                    effective_gap_deg_when_all=qstats(np.degrees(effective_gap[:-1]),weights*all_effective[:-1]),
                    all_member_gap_deg=qstats(np.degrees(all_member_gap[:-1]),weights),
                    abs_role_angle_error_deg=qstats(abs(role_error[:-1]),weights),
                    role_position_error_m=qstats(role_position_error[:-1],weights),
                    observed_reference_omega_radps=qstats(omega,weights),
                    abs_reference_omega_radps=qstats(abs(omega),weights),
                    reference_rotation_tangent_demand_mps=qstats(tangential_demand,weights),
                    vessel_orbit_rate_radps=qstats(orbit_rate[:-1],weights),
                    vessel_angle_rate_in_target_motion_frame_radps=qstats(orbit_in_motion_frame,weights),
                    observed_max_hold_s=float(hold[:-1][mask].max()) if mask.any() else None)
    per_member = []
    for i in range(m):
        per_member.append(dict(vessel_id=i, role_index=int(pi[i]),
            first_effective_sample_s=first_time(times,effective[:,i]),
            effective_fraction=seconds(effective[:,i])/total,
            outside_outer_fraction=seconds(distance[:,i]>rmax)/total,
            inside_inner_fraction=seconds(distance[:,i]<rmin)/total,
            speed_mps=qstats(speed[:-1,i],dt),
            abs_ring_error_m=qstats(abs(ring_error[:-1,i]),dt),
            abs_role_angle_error_deg=qstats(abs(role_error[:-1,i]),dt),
            role_position_error_m=qstats(role_position_error[:-1,i],dt),
            terminal_distance_m=float(distance[-1,i])))
    output = root/'diagnostics'/scene_id
    output.mkdir(parents=True,exist_ok=True)
    with (output/'target_timeseries.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['time_s','next_time_s','target_speed_mps','effective_count','effective_max_gap_deg','all_member_max_gap_deg',
                         'hold_s','reference_heading_deg','observed_interval_reference_omega_radps','rotation_tangent_demand_mps'])
        for k in range(len(dt)):
            writer.writerow([times[k],times[k+1],target_speed[k],counts[k],np.degrees(effective_gap[k]),
                             np.degrees(all_member_gap[k]),hold[k],np.degrees(phase[k]),omega[k],tangential_demand[k]])
    with (output/'member_timeseries.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['time_s','next_time_s','vessel_id','role_index','speed_mps','target_distance_m','radial_distance_rate_mps',
                         'signed_radius_error_m','band_violation_m','effective','role_angle_error_deg','role_position_error_m',
                         'orbit_rate_radps','orbit_rate_in_target_motion_frame_radps'])
        for k in range(len(dt)):
            for i in range(m):
                writer.writerow([times[k],times[k+1],i,pi[i],speed[k,i],distance[k,i],radial_rate[k,i],ring_error[k,i],
                                 ring_violation[k,i],bool(effective[k,i]),role_error[k,i],role_position_error[k,i],
                                 orbit_rate[k,i],orbit_in_motion_frame[k,i]])
    summary = dict(
        scene_id=scene_id,m=m,mode=scene['targets'][0]['mode'],split='dev',reason=record['reason'],
        termination_time_s=record['elapsed_s'],target_deadline_s=scene['targets'][0]['deadline'],
        completion_times=record['completion_times'],validation_match=same,evidence_audits='PASS',
        r_min_m=rmin,r_max_m=rmax,reference_radius_m=radius,gap_limit_deg=float(np.degrees(world.phi_gap_max)),hold_required_s=world.T_hold,
        maximum_effective_count=int(counts.max()),first_ge3_effective_sample_s=first_time(times,enough),
        first_all_effective_sample_s=first_time(times,all_effective),first_count_and_gap_eligible_sample_s=first_time(times,coverage),
        effective_count_sample_seconds={str(k):seconds(counts==k) for k in range(m+1)},
        exact_original_validation_hold_resets=original.get('hold_resets') if original else None,
        replay_endpoint_observed_hold_reset_count=int(np.sum((hold[:-1]>0)&(hold[1:]<hold[:-1]-1e-10))),
        replay_max_observed_hold_s=float(hold.max()),replay_terminal_hold_s=float(hold[-1]),
        whole_episode=window_stats(dt),last10s=window_stats(later),per_member=per_member,
        initial_fixed_member_to_role=pi.tolist(),
        target_reference_heading_total_variation_deg=float(np.degrees(np.abs(wrap(np.diff(phase))).sum())),
        terminal_closest_vessel_id=int(np.argmin(distance[-1])),terminal_min_target_distance_m=float(distance[-1].min()),
        safety_interventions=record['safety_interventions'],constraint_violations=record['constraint_violations'],
        fusion_weight_mean=record['fusion_weight_mean'],idle_override_vessel_steps=record['idle_override_vessel_steps'],
        trajectory=record['trajectory'],target_timeseries=str((output/'target_timeseries.csv').relative_to(root)),
        member_timeseries=str((output/'member_timeseries.csv').relative_to(root)),
        scene_sha256=record['scene_sha256'],checkpoint_sha256=record['checkpoint_sha256'])
    (output/'diagnostic.json').write_text(json.dumps(summary,indent=2))
    results.append(summary)
    print('CASE',json.dumps({k:summary[k] for k in ('m','reason','termination_time_s','maximum_effective_count',
        'first_ge3_effective_sample_s','first_all_effective_sample_s','replay_max_observed_hold_s','exact_original_validation_hold_resets')}))
    print('WHOLE',m,json.dumps(summary['whole_episode']))
    print('LAST10',m,json.dumps(summary['last10s']))

base=all_arrays[3]
homologous=[]
for m,z in all_arrays.items():
    matched=[]
    for k,t in enumerate(z['time']):
        where=np.flatnonzero(base['time']==t)
        if len(where):matched.append((k,int(where[0])))
    arrays={key:all(np.array_equal(z[key][k],base[key][j]) for k,j in matched)
            for key in ('target_pos','target_vel','target_heading')}
    homologous.append(dict(m=m,matched_timestamp_count=len(matched),last_shared_time_s=float(z['time'][matched[-1][0]]),
                           target_arrays_bitidentical=arrays))
receipt=dict(schema='v12-fusion130k-four-size-summary-v1',formal_evaluation=False,overall_performance_claim=False,
             selected_seed=protocol['selected_scene_seed'],checkpoint_sha256=protocol['checkpoint_sha256'],
             cases=results,recorded_target_motion_identity=homologous,
             source_unchanged=all(hashlib.sha256((project/p).read_bytes()).hexdigest()==s for p,s in protocol['source_sha256'].items()),
             limits=[
                 'Statistics are interval-duration weighted recorded control samples, not a claim of exact substep occupancy.',
                 'Exact hold-reset counters come from the original physical validation rows; replay NPZ does not store that counter, so its endpoint reset count is separate.',
                 'Reference tangential demand uses observed heading differences only. It is not supplied to control or safety.',
                 'Coverage is rotationally invariant; rotating assigned slots can be difficult to track without proving that physical ring coverage is impossible.',
                 'The m=5 early collision truncates exposure; whole-episode quantiles across sizes do not share the same observation duration.',
                 'Four fixed homologous trajectories cannot establish an aggregate performance ranking or isolate reward/training causes.'
             ])
(root/'four_size_diagnostics.json').write_text(json.dumps(receipt,indent=2))
print('IDENTITY',json.dumps(homologous))
print('SOURCE_UNCHANGED',receipt['source_unchanged'])
