"""Physical episode traces and descriptive failure attribution, not causal claims.

Data come from the authoritative mission event loop. Safety interventions,
policy actions and executed actions remain separate. Failure classification is
based on the actual swept collision object, not guessed from plot endpoints.
"""
from __future__ import annotations
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import numpy as np
from data.records import atomic_json, atomic_npz, canonical_json, file_sha256, json_value
from scheduling.engine import run_mission
from scheduling.execution import ensure_fleet_execution_controller
from .evidence import new_run
from .protocol import PROTOCOL


class RecordingController:
    def __init__(self, controller):
        self.controller = ensure_fleet_execution_controller(controller)
        self.execution_policy = self.controller.execution_policy
        self.last = None

    def __getattr__(self, name):
        return getattr(self.controller, name)

    def act(self, world):
        self.last = self.controller.action_details(world)
        return self.last['action']


def collision_context(collision, before):
    if collision is None:
        return None
    usvs = {u['id']: u for u in before['usvs']}
    first = usvs[int(collision['first'])]
    result = deepcopy(collision)
    result['first_status_before'] = first['status']
    result['first_assignment_before'] = first['target_id']
    result['first_released_before'] = first['release_time'] >= 0
    if collision['reason'] == 'target_collision':
        tid = int(collision['second'])
        result['relation'] = ('idle_vs_target' if first['target_id'] < 0 else
                              'assigned_target' if first['target_id'] == tid else 'external_target')
    else:
        second = usvs[int(collision['second'])]
        result['second_status_before'] = second['status']
        result['second_assignment_before'] = second['target_id']
        result['second_released_before'] = second['release_time'] >= 0
        result['relation'] = ('includes_idle' if min(first['target_id'], second['target_id']) < 0 else
                              'same_coalition' if first['target_id'] == second['target_id'] else 'cross_coalition')
    return result


def classify_progress(world, frames):
    result = []
    for tid, spec in enumerate(world.target_specs):
        maximum_hold = max((float(f['hold'][tid]) for f in frames), default=0.)
        maximum_effective = max((int(f['effective'][tid]) for f in frames), default=0)
        if world.confirmed[tid]:
            label = 'confirmed'
        elif np.isnan(world.started_at[tid]):
            label = 'never_dispatched'
        elif world.hold_resets[tid]:
            # The integrator can accumulate and reset a hold between recorded
            # control frames. Its exact interruption counter outranks a zero
            # sampled maximum; frame absence is not proof of physical absence.
            label = 'holding_interrupted'
        elif maximum_effective < 3:
            label = 'three_effective_members_not_observed_at_control_frames'
        elif maximum_hold == 0:
            label = 'valid_angular_coverage_not_observed_at_control_frames'
        else:
            label = 'insufficient_continuous_hold_before_terminal'
        result.append({'target_id': tid, 'stage': label, 'max_effective_members': maximum_effective,
            'max_observed_hold_s': maximum_hold, 'hold_resets': int(world.hold_resets[tid]),
            'terminal_hold_s': float(world.hold[tid]),
            'progress_evidence': 'integrator_reset_counter_and_sampled_control_frames',
            'target_mode': spec['mode'],
            'difficulty': spec['difficulty']})
    return result


def trace_episode(world, controller, scheduler, output, *, max_steps=None, definition=None):
    """Run an actual episode and retain every control transition and event.

    max_steps is an explicit engineering truncation, not timeout or failure.
    Model weights may be historical; this function never certifies convergence.
    """
    if world.config.get('task_protocol') != PROTOCOL:
        raise ValueError('Thesis traces require the new explicit protocol')
    if world.time != 0 or world.done:
        raise ValueError('Episode tracing starts from an unexecuted scene')
    out = Path(output)
    wrapped = RecordingController(controller)
    checkpoint = getattr(controller, 'checkpoint', None)
    planned = {'scene': world.scene, 'scene_sha256': hashlib.sha256(canonical_json(world.scene)).hexdigest(),
        'executed_config': deepcopy(world.config),
        'baseline': getattr(controller, 'baseline', type(controller).__name__),
        'controller_checkpoint_sha256': file_sha256(checkpoint) if checkpoint else None,
        'execution_policy': wrapped.execution_policy, 'scheduler': type(scheduler).__name__,
        'max_steps': max_steps, 'formal_evaluation': False, **(definition or {})}
    manifest = new_run(out, planned)
    frames, before_frames = [], []
    configuration_events=[];seen_configuration_events=set()
    episode_before = None
    def capture(before, after, action):
        nonlocal episode_before
        episode_before = deepcopy(before)
        details = wrapped.last
        for tid, decision in details.get('configuration_search', {}).items():
            key=(int(tid),float(decision['time']),tuple(decision['members']))
            if key not in seen_configuration_events:
                seen_configuration_events.add(key)
                configuration_events.append({'target_id':int(tid),**deepcopy(decision)})
        n = world.n_usv
        frames.append({'time': float(world.time), 'state': world.state.copy(),
            'target_pos': world.target_pos.copy(), 'target_vel': world.target_vel.copy(),
            'assignments': world.assignments.copy(), 'status': world.status.copy(),
            'hold': world.hold.copy(), 'effective': world.valid_counts.copy(), 'gap': world.gaps.copy(),
            'hold_resets': world.hold_resets.copy(), 'raw_action': world.last_raw_action.copy(),
            'applied_action': world.last_action.copy(), 'thrust': world.last_thrust.copy(),
            'policy_action': np.asarray(details.get('policy_action', action)).copy(),
            'decision_action': np.asarray(details.get('decision', np.full((n,2),np.nan))).copy(),
            'boids_action': (np.asarray(details['boids']).copy() if details.get('boids') is not None
                             else np.full((n,2),np.nan)),
            'idle_override': np.asarray(details.get('idle_override', np.zeros(n, bool))).copy(),
            'lambda': np.asarray(details.get('theta', np.zeros((n, 1)))).reshape(n).copy(),
            'safety_mask': world.safety_filter.last_mask.copy(),
            'safety_infeasible': world.safety_filter.last_prediction_feasible is False})
        before_frames.append({'time': float(before['time']),
            'assignments': [u['target_id'] for u in before['usvs']],
            'status': [u['status'] for u in before['usvs']],
            'position': [u['position'] for u in before['usvs']],
            'velocity': [u['velocity'] for u in before['usvs']],
            'target_pos': [t['position'] for t in before['targets']],
            'target_vel': [t['velocity'] for t in before['targets']]})
    try:
        mission = run_mission(world, wrapped, scheduler, max_steps=max_steps, step_callback=capture)
    except Exception as exc:
        atomic_json(out / 'failure.json', {'status': 'execution_error', 'type': type(exc).__name__,
            'message': str(exc), 'physical_time': float(world.time), 'steps': len(frames)})
        raise
    arrays = {name: np.asarray([f[name] for f in frames]) for name in frames[0]} if frames else {}
    arrays.update({'before_' + name: np.asarray([f[name] for f in before_frames])
                   for name in before_frames[0]} if before_frames else {})
    collision = collision_context(world.last_collision, episode_before) if episode_before else None
    arrays['terminal_collision_json'] = np.asarray(json.dumps(collision, sort_keys=True))
    arrays['initial_state'] = np.asarray(world.scene['usv_state'])
    atomic_npz(out / 'trajectory.npz', **arrays)
    (out / 'events.jsonl').write_bytes(b''.join(canonical_json(e) for e in mission.events))
    (out/'configurations.jsonl').write_bytes(b''.join(canonical_json(e) for e in configuration_events))
    finite_min = float(world.minimum_separation) if np.isfinite(world.minimum_separation) else None
    action_count = len(frames) * world.n_usv
    rates = {'vessel_action_count': action_count,
        'safety_intervention_count': int(world.safety_filter.interventions),
        'safety_infeasible_control_steps': int(world.safety_filter.infeasible_predictions),
        'actuator_saturation_count': int(np.count_nonzero(np.abs(arrays.get('applied_action', [])) >= 1. - 1e-7)),
        'idle_override_count': int(np.count_nonzero(arrays.get('idle_override', [])))}
    active = np.asarray(arrays.get('before_assignments', [])) >= 0
    weights = np.asarray(arrays.get('lambda', []))
    actual_weights = weights[active] if weights.size else np.asarray([])
    rates['active_lambda_mean'] = float(actual_weights.mean()) if actual_weights.size else None
    rates['active_lambda_std'] = float(actual_weights.std()) if actual_weights.size else None
    # Separate temporal adaptation from between-member variation. Group each
    # physical member by its actual assigned task before the action was issued.
    temporal=[]
    assignments=np.asarray(arrays.get('before_assignments',[]))
    if weights.size:
        for uid in range(world.n_usv):
            for tid in np.unique(assignments[:,uid]):
                if tid<0:continue
                sample=weights[assignments[:,uid]==tid,uid]
                temporal.append({'member_id':uid,'target_id':int(tid),'samples':len(sample),
                    'mean':float(np.mean(sample)),'temporal_std':float(np.std(sample))})
    rates['per_member_task_lambda']=temporal
    rates['mean_member_temporal_lambda_std']=(float(np.mean([x['temporal_std'] for x in temporal]))
                                           if temporal else None)
    rule=np.asarray(arrays.get('boids_action',[]))
    policy=np.asarray(arrays.get('policy_action',[]))
    if rule.size and np.isfinite(rule[active]).all() and np.any(active):
        difference=policy[active]-rule[active]
        rates['fusion_correction_rms']=float(np.sqrt(np.mean(difference**2)))
        rates['nonzero_fusion_correction_fraction']=float(np.mean(np.max(np.abs(difference),axis=1)>1e-5))
    else:
        rates['fusion_correction_rms']=None
        rates['nonzero_fusion_correction_fraction']=None
    result = {'schema': 'thesis-episode-v1', 'run_fingerprint': manifest['fingerprint'],
        'reason': mission.reason, 'safe_success': mission.reason == 'safe_success',
        'terminal_observed': world.done, 'right_censored': not world.done,
        'elapsed_s': float(world.time), 'successful_completion_time_s': float(world.time) if mission.reason == 'safe_success' else None,
        'physics_steps': int(world.physics_steps), 'control_steps': mission.steps,
        'confirmed_targets': mission.confirmed, 'completion_times': mission.completion_times,
        'constraint_violations': mission.constraint_violations,
        'minimum_swept_separation_m': finite_min, 'terminal_collision': collision,
        'progress': classify_progress(world, frames), 'action_audit': rates,
        'schedule_calls': mission.schedule_calls, 'source_sha256': manifest['source_sha256'],
        'trajectory_sha256': file_sha256(out / 'trajectory.npz'),
        'events_sha256': file_sha256(out / 'events.jsonl'),
        'configuration_decisions':len(configuration_events),
        'configuration_latency_mean_s':float(np.mean([e['wall_seconds'] for e in configuration_events])) if configuration_events else None,
        'configuration_latency_p95_s':float(np.quantile([e['wall_seconds'] for e in configuration_events],.95)) if configuration_events else None,
        'configuration_no_feasible_screen_count':sum(e['accepted'] is None for e in configuration_events),
        'configuration_events_sha256':file_sha256(out/'configurations.jsonl')}
    atomic_json(out / 'result.json', result)
    return result


def historical_summary(csv_gz, *, attempt='main_training_attempt003', step=700000):
    import csv, gzip
    with gzip.open(csv_gz, 'rt', encoding='utf-8-sig') as stream:
        rows = [r for r in csv.DictReader(stream) if r['attempt'] == attempt and
                int(r['world_step']) == step and r['kind'] == 'multi']
    if not rows:
        raise ValueError('No matching historical rows')
    return {'source_sha256': file_sha256(csv_gz), 'attempt': attempt, 'world_step': step,
        'episodes': len(rows), 'terminal_reasons': dict(Counter(r['terminal_reason'] for r in rows)),
        'training_seeds': sorted({int(r['training_seed']) for r in rows}),
        'interpretation': 'Historical development observations; not a new evaluation or causal attribution'}
