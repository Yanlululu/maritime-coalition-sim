"""Compact evidence and interpretations from existing four-size replay output."""
from pathlib import Path
import csv
import json

root=Path('/root/autodl-tmp/usv_foundation_v12/results/v12/dev/fusion130k_four_size_diagnostic001')
full=json.loads((root/'four_size_diagnostics.json').read_text())
cases=[]
for item in full['cases']:
    whole,last=item['whole_episode'],item['last10s']
    case={k:item[k] for k in ('m','scene_id','reason','termination_time_s','target_deadline_s','completion_times',
        'validation_match','constraint_violations','safety_interventions','first_ge3_effective_sample_s',
        'first_all_effective_sample_s','first_count_and_gap_eligible_sample_s','replay_max_observed_hold_s',
        'replay_terminal_hold_s','exact_original_validation_hold_resets','replay_endpoint_observed_hold_reset_count',
        'terminal_closest_vessel_id','terminal_min_target_distance_m','target_reference_heading_total_variation_deg','trajectory')}
    case['whole_episode']={k:whole[k] for k in ('target_speed_mps','vessel_speed_mps','at_least_3_effective_fraction',
        'all_effective_fraction','count_and_gap_eligible_fraction','abs_ring_radius_error_m','abs_role_angle_error_deg',
        'effective_gap_deg_when_ge3','effective_gap_deg_when_all','abs_reference_omega_radps','reference_rotation_tangent_demand_mps')}
    case['last10s']={k:last[k] for k in ('vessel_speed_mps','abs_ring_radius_error_m','at_least_3_effective_fraction',
        'all_effective_fraction','count_and_gap_eligible_fraction','effective_gap_deg_when_ge3','effective_gap_deg_when_all',
        'abs_role_angle_error_deg','role_position_error_m')}
    case['terminal_ranges_m']=[p['terminal_distance_m'] for p in item['per_member']]
    case['per_member_effective_fraction']=[p['effective_fraction'] for p in item['per_member']]
    case['per_member_outer_fraction']=[p['outside_outer_fraction'] for p in item['per_member']]
    case['per_member_inner_fraction']=[p['inside_inner_fraction'] for p in item['per_member']]
    with (root/item['target_timeseries']).open() as f:rows=list(csv.DictReader(f))
    high=[r for r in rows if abs(float(r['observed_interval_reference_omega_radps']))>.2]
    case['rotation_abs_above_0p2_radps']=dict(
        duration_s=sum(float(r['next_time_s'])-float(r['time_s']) for r in high),
        first_time_s=float(high[0]['time_s']) if high else None,
        last_interval_end_s=float(high[-1]['next_time_s']) if high else None)
    if item['m']==3:
        case['interpretation']='All three vessels reach the ring by 45.2 s and are all effective at every sampled state in the final 10 s, but effective maximum gap remains above 219 degrees. This run has angular coverage failure after delayed approach, not repeated hold interruption.'
    elif item['m']==4:
        case['uninterrupted_hold_start_from_terminal_timer_s']=item['termination_time_s']-item['replay_terminal_hold_s']
        case['hold_shortfall_at_deadline_s']=item['hold_required_s']-item['replay_terminal_hold_s']
        case['interpretation']='Coverage finally becomes valid late and continuous hold reaches 6.5494 s without a recorded reset before the natural deadline; 8 s is required. This is late achievement of coverage with insufficient remaining time, not hold instability after successful sustained coverage.'
    elif item['m']==5:
        case['interpretation']='The run ends in a target collision at 11.75 s, so it cannot diagnose eventual steady ring coverage. Preserve this failure and do not compare its short exposure as if it ran to the common deadline.'
    else:
        case['interpretation']='No more than three of six vessels are effective simultaneously. At least three are effective for only 5.10 percent of sampled episode duration; when they are, the angular gap remains above 219 degrees. Both radial occupancy and angular coverage fail; vessel speed magnitudes alone do not establish that the target is uncatchable.'
    cases.append(case)
    print('COMPACT',json.dumps(dict(m=item['m'],reason=item['reason'],
        last10=case['last10s'],terminal_ranges=case['terminal_ranges_m'],
        outer=case['per_member_outer_fraction'],inner=case['per_member_inner_fraction'],
        first_coverage=item['first_count_and_gap_eligible_sample_s'],hold=item['replay_terminal_hold_s'],
        rotation_high=case['rotation_abs_above_0p2_radps'],heading_variation=item['target_reference_heading_total_variation_deg'])))
receipt=dict(schema='v12-fusion130k-four-size-mechanisms-v1',split='dev',partial=True,
    formal_evaluation=False,overall_performance_claim=False,selected_seed=full['selected_seed'],
    checkpoint_sha256=full['checkpoint_sha256'],source_unchanged=full['source_unchanged'],
    findings=[
        'Three- and six-member cases fail coverage for different radial-occupancy reasons; neither establishes a simple maximum-speed deficit.',
        'The four-member case achieves valid coverage too late: hold is 6.5494/8 s at the unchanged deadline, with original exact hold resets zero.',
        'The five-member case is an early physical target collision and remains in the paired evidence.',
        'Observed reference rotation implies a time-varying tangential role demand (radius times absolute heading rate); it is a geometric diagnostic, not evidence that the rotationally invariant coverage task is impossible.'
    ],cases=cases,limits=full['limits'],full_diagnostics='four_size_diagnostics.json',protocol='diagnostic_protocol.json')
(root/'mechanism_summary.json').write_text(json.dumps(receipt,indent=2))
