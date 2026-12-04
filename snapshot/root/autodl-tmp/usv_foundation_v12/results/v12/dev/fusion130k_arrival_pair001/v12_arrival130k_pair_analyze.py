"""Compare four completed ArrivalCost+Fusion traces with existing ARBoids traces."""
from pathlib import Path
import hashlib,json,sys
import numpy as np

project=Path('/root/autodl-tmp/usv_foundation_v12');sys.path.insert(0,str(project))
from scripts.audit_release_evidence import audit_trajectory,audit_events,audit_idle_execution,audit_fusion
from data.records import validate_execution_policy
root=project/'results/v12/dev/fusion130k_arrival_pair001'
protocol=json.loads((root/'diagnostic_protocol.json').read_text())
reference=Path(protocol['reference_directory'])
prior_protocol=json.loads((reference/'diagnostic_protocol.json').read_text())
prior={r['m']:r for r in json.loads((reference/'four_size_diagnostics.json').read_text())['cases']}
observer=json.loads((root/'role_observer_receipt.json').read_text())
role_events=[json.loads(s) for s in (root/'actual_role_events.jsonl').read_text().splitlines()]
manifest=json.loads((root/'evaluation_manifest.json').read_text())
assert manifest['definition']['partial'] is True
results=[]
for m in (3,4,5,6):
    sid=f'dev-{m}_1-29100002'
    path=root/'episodes'/f'{m}_1'/'ArrivalCost_Fusion'/'seed-73'/f'{sid}.json'
    rec=json.loads(path.read_text());obs=observer['episodes'][sid]
    assert rec['checkpoint_sha256']==protocol['checkpoint_sha256']
    assert rec['scene_sha256']==prior[m]['scene_sha256']
    terminal=obs['physical_terminal']
    assert rec['reason']==terminal['reason'] and rec['elapsed_s']==terminal['time_s']
    assert rec['physics_steps']==terminal['physics_steps'] and rec['control_calls']==terminal['control_steps']
    with np.load(root/rec['trajectory'],allow_pickle=False) as a:z={k:a[k] for k in a.files}
    with np.load(reference/prior[m]['trajectory'],allow_pickle=False) as a:ar={k:a[k] for k in a.files}
    events=[json.loads(s) for s in (root/rec['events']).read_text().splitlines()]
    validate_execution_policy(rec,manifest['definition']);audit_trajectory(rec,z)
    post,_=audit_events(rec,z,events);audit_idle_execution(rec,z,post);audit_fusion(rec,z,post)
    t=z['time'];dt=np.diff(t);duration=float(dt.sum())
    counts=z['valid_counts'][:,0];gaps=z['gaps'][:,0];hold=z['hold'][:,0]
    enough=counts>=3;covered=enough&(gaps<=float(z['phi_gap_max']))
    times,idx,aridx=np.intersect1d(t,ar['time'],return_indices=True)
    state_diff=np.any(z['state'][idx]!=ar['state'][aridx],axis=(1,2))
    raw_diff=np.any(z['raw_action'][idx]!=ar['raw_action'][aridx],axis=(1,2))
    actual=[event for event in role_events if event['scene_id']==sid and event['kind']=='actual_configuration_write']
    changes=[event for event in actual if event['pi_changed']]
    assert len(changes)==obs['changed_configuration_count']==obs['actor_visible_role_change_count']
    compact_changes=[dict(time_s=e['time_s'],before_pi=e['before']['pi'],after_pi=e['after']['pi']) for e in changes]
    gap_good=gaps[:-1][enough[:-1]]
    first=lambda mask:float(t[np.flatnonzero(mask)[0]]) if np.any(mask) else None
    arrival=dict(reason=rec['reason'],termination_time_s=rec['elapsed_s'],completion_times=rec['completion_times'],
        max_observed_hold_s=float(hold.max()),terminal_hold_s=float(hold[-1]),exact_hold_resets=terminal['hold_resets'],
        first_ge3_effective_sample_s=first(enough),first_coverage_eligible_sample_s=first(covered),
        at_least_3_effective_fraction=float(np.dot(dt,enough[:-1])/duration),
        all_effective_fraction=float(np.dot(dt,counts[:-1]==m)/duration),
        count_and_gap_eligible_fraction=float(np.dot(dt,covered[:-1])/duration),
        count_and_gap_eligible_sample_seconds=float(np.dot(dt,covered[:-1])),
        min_effective_max_gap_deg_when_ge3=float(np.degrees(gap_good.min())) if len(gap_good) else None,
        constraint_violations=rec['constraint_violations'],safety_interventions=rec['safety_interventions'],
        trajectory=rec['trajectory'])
    previous=prior[m]
    baseline=dict(reason=previous['reason'],termination_time_s=previous['termination_time_s'],
        max_observed_hold_s=previous['replay_max_observed_hold_s'],terminal_hold_s=previous['replay_terminal_hold_s'],
        exact_validation_hold_resets=previous['exact_original_validation_hold_resets'],
        at_least_3_effective_fraction=previous['whole_episode']['at_least_3_effective_fraction'],
        all_effective_fraction=previous['whole_episode']['all_effective_fraction'],
        count_and_gap_eligible_fraction=previous['whole_episode']['count_and_gap_eligible_fraction'],
        first_coverage_eligible_sample_s=previous['first_count_and_gap_eligible_sample_s'],
        trajectory=str(reference/previous['trajectory']))
    compare=dict(shared_timestamps=len(times),last_shared_timestamp_s=float(times[-1]),
        first_different_physical_state_time_s=float(times[np.flatnonzero(state_diff)[0]]) if state_diff.any() else None,
        first_different_logged_action_endpoint_s=float(times[np.flatnonzero(raw_diff)[0]]) if raw_diff.any() else None,
        target_observables_bitidentical_at_shared_times={k:np.array_equal(z[k][idx],ar[k][aridx]) for k in ('target_pos','target_vel','target_heading')})
    result=dict(m=m,scene_id=sid,ARBoids=baseline,ArrivalCostFusion=arrival,physical_pairing=compare,
        configuration_write_count=obs['configuration_write_count'],actual_role_change_count=obs['changed_configuration_count'],
        actual_role_changes_after_t0=obs['changed_configuration_after_t0_count'],
        actor_visible_role_change_count=obs['actor_visible_role_change_count'],
        actor_visible_role_observations=obs['actor_visible_role_observations'],
        active_role_mapping_checks='PASS',actual_pi_changes=compact_changes,
        scene_sha256=rec['scene_sha256'],checkpoint_sha256=rec['checkpoint_sha256'],evidence_audits='PASS')
    results.append(result)
    print('PAIRED',json.dumps(result))
receipt=dict(schema='v12-arrival130k-fixed-pair-summary-v1',split='dev',partial=True,formal_evaluation=False,
    overall_performance_claim=False,selected_seed=29100002,checkpoint_sha256=protocol['checkpoint_sha256'],cases=results,
    paired_core_source_identical=protocol['source_sha256']==prior_protocol['source_sha256'],
    source_unchanged=all(hashlib.sha256((project/p).read_bytes()).hexdigest()==s for p,s in protocol['source_sha256'].items()),
    observation_only='No core function replaced. Python call/return observation reads actual World configurations and Actor-visible role maps.',
    limits=['One previously fixed dev scene per size cannot establish aggregate improvement or a capability gradient.',
            'Coverage fractions are real interval-duration weighted control-frame states; exact hold/reset values come from physical World counters.',
            'Different natural terminal times produce different exposure; all failures and full trajectories are retained.'])
(root/'paired_diagnostics.json').write_text(json.dumps(receipt,indent=2))
print('CORE_SOURCE',json.dumps({k:receipt[k] for k in ('paired_core_source_identical','source_unchanged')}))
