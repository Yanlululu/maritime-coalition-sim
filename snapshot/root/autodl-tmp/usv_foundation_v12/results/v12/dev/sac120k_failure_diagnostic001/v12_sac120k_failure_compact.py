"""Summarize the two fixed, completed dev replays; never run a simulation."""
from pathlib import Path
import csv
import json

root = Path('/root/autodl-tmp/usv_foundation_v12/results/v12/dev/sac120k_failure_diagnostic001')
protocol = json.loads((root / 'diagnostic_protocol.json').read_text())
detailed = json.loads((root / 'failure_diagnostics.json').read_text())
cases = []
for item in detailed['cases']:
    uid = item['terminal_closest_vessel_id']
    with (root / item['last10s_csv']).open() as f:
        rows = [r for r in csv.DictReader(f) if int(r['vessel_id']) == uid]
    def moment(time):
        row = min(rows, key=lambda r: abs(float(r['command_time_s']) - time))
        return dict(
            t_s=float(row['command_time_s']), d_m=float(row['distance_m']),
            distance_rate_mps=float(row['relative_radial_velocity_mps']),
            boat_radial_mps=float(row['vessel_radial_velocity_mps']),
            target_radial_mps=float(row['target_radial_velocity_mps']),
            body_u_v_r=[float(row[k]) for k in ('u_mps', 'v_mps', 'r_radps')],
            heading_error_deg=float(row['heading_error_to_target_deg']),
            raw_action=[float(row[k]) for k in ('raw_left', 'raw_right')],
            applied_action=[float(row[k]) for k in ('applied_left', 'applied_right')],
            raw_net_surge_N=float(row['raw_surge_force_N']),
            applied_net_surge_N=float(row['applied_surge_force_N']))
    first_guard = item['selected_vessel_safety_interventions'][0]
    reverse = [r for r in rows if float(r['u_mps']) < 0]
    case = dict(
        scene_id=item['scene_id'], difficulty=item['difficulty'], mode=item['mode'],
        m=4, original_record_index=item['validation_original_index'],
        validation_record_match=item['validation_match'],
        reason=item['reason'], termination_time_s=item['termination_time_s'],
        completion_times=item['completion_times'], closest_terminal_vessel_id=uid,
        closest_terminal_distance_m=item['terminal_ranges_m'][uid],
        last10s=item['selected_vessel_window'],
        first_negative_u_sample_s=float(reverse[0]['command_time_s']) if reverse else None,
        first_safety_change=dict(t_s=first_guard['time_s'], d_m=first_guard['distance_m']),
        safety_changed_commands=len(item['selected_vessel_safety_interventions']),
        evidence_audits=item['recorded_evidence_audits'],
        all_vessels_active=True, theta_exactly_one=item['pure_sac_theta_one'],
        trajectory=item['trajectory'], last10s_csv=item['last10s_csv'])
    if item['difficulty'] == 'low':
        case['key_command_samples'] = [moment(t) for t in (70.6, 71.0, 71.6)]
        case['supported_mechanism'] = (
            'Powered pursuit closes on a departing target: the vessel has positive body surge '
            'and raw net surge force throughout the last 10 s. It still commands +415 N at '
            '5.55 m; safety subsequently reduces and reverses thrust but collision occurs. '
            'Positive thrust does not imply positive acceleration at every sample because of drag.')
        case['target_reversal_evidence'] = False
    else:
        case['key_command_samples'] = [moment(t) for t in (22.4, 25.4, 26.8)]
        case['supported_mechanism'] = (
            'Oncoming target maintains constant linear velocity. The vessel initially moves '
            'outward, decelerates through zero body surge, and then backs toward the target '
            'under negative raw surge force. At 25.4 s both inward vessel motion and target '
            'motion contribute to closure. Safety later applies forward thrust to arrest '
            'reverse motion; the vessel is moving outward again at collision but too slowly '
            'to eliminate closing speed. This is not a target reversal.')
        case['target_reversal_evidence'] = False
    cases.append(case)

receipt = dict(
    schema='v12-sac120k-two-failure-mechanisms-v1', split='dev', partial=True,
    formal_evaluation=False, overall_failure_rate_claim=False,
    checkpoint_sha256=protocol['checkpoint_sha256'],
    checkpoint='attempt002 SAC seed 41, exact validation_000120000.pt',
    selection_rule='First m=4 target_collision for low and medium in the original 100-record validation order; fallback was not needed.',
    source_unchanged=detailed['source_unchanged'],
    conventions=dict(
        radial='n=(boat_position-target_position)/distance; distance_rate=n dot (boat_velocity-target_velocity). Negative is closing.',
        components='Positive boat_radial is outward vessel motion. Positive target_radial is target motion toward the vessel.',
        body='u/v in m/s; r in rad/s. Heading error is target bearing minus vessel yaw, degrees.',
        thrust='Each physical thrust [N] = 750*normalized_action+250. Normalized -1/3 is zero thrust.',
        timing='Command samples apply to the following physical interval. Last-10-s CSV retains preceding stored state for any boundary-overlapping interval; no interpolation or smoothing.'),
    cases=cases,
    limits=[
        'Original validation stores terminal records, not full trajectories; only original terminal fields and identities are verified, not trajectory bit identity to the original validation.',
        'These two preselected failures establish local kinematics and commanded forces, not overall failure rate or the reward/entropy cause of policy behavior.',
        'No alternative controller, reward, safety rule, or physical dynamics was tested. Physical inevitability is not established.'
    ],
    detailed_evidence='failure_diagnostics.json', protocol='diagnostic_protocol.json')
(root / 'mechanism_summary.json').write_text(json.dumps(receipt, indent=2))
print(json.dumps(dict(output=str(root / 'mechanism_summary.json'), source_unchanged=receipt['source_unchanged'],
                     cases=[{k: c[k] for k in ('scene_id','termination_time_s','closest_terminal_vessel_id',
                                              'closest_terminal_distance_m','first_negative_u_sample_s','first_safety_change')}
                            for c in cases]), indent=2))
