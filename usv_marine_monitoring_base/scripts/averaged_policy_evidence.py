"""Independent verification of a preregistered final Actor parameter mean.

Raw SAC training and its plateau remain separate evidence. A parameter mean is
eligible only after its own complete physical development measurements satisfy
the unchanged registered stability criteria. No metric smoothing or fallback
to a better intermediate window is permitted.
"""
from __future__ import annotations
from datetime import datetime
import hashlib
import json
from pathlib import Path
import numpy as np

RULE = 'final rolling five-actor parameter mean; no best-score selection'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()


def read(path): return json.loads(Path(path).read_text(encoding='utf8'))
def require(condition, message):
    if not condition: raise ValueError(message)


def plateau_receipt(rows, config):
    """Recalculate the declared criterion without importing the learner."""
    require(config['plateau_window'] == 5, 'Require the registered five-point window')
    eligible = [row for row in rows if row.get('final_curriculum') is True]
    result = dict(met=False, status='insufficient_final_curriculum_points', window=5,
                  eligible_points=len(eligible), mathematical_convergence_claim=False)
    if len(eligible) < 5: return result
    recent = eligible[-5:]
    rates = np.asarray([r['safe_completion_rate'] for r in recent])
    collisions = np.asarray([r['collisions']/r['episodes'] for r in recent])
    returns = np.asarray([r['mean_return'] for r in recent])
    times = [r['success_mean_completion_s'] for r in recent]
    return_span = float(np.ptp(returns)/max(1., abs(float(returns.mean()))))
    time_span = None if any(t is None for t in times) else float(np.ptp(times)/max(1., float(np.mean(times))))
    checks = dict(success_floor=bool(rates.min() >= config['plateau_success_threshold']),
        collision_ceiling=bool(collisions.max() <= config['plateau_max_collision_rate']),
        success_stability=bool(np.ptp(rates) <= config['plateau_success_span']),
        return_stability=bool(return_span <= config['plateau_return_rtol']),
        completion_time_stability=bool(time_span is not None and time_span <= config['plateau_time_rtol']),
        minimum_rl_steps=bool(recent[-1]['step'] >= config['plateau_min_steps']),
        minimum_rl_updates=bool(recent[-1]['SAC_updates'] >= config['plateau_min_updates']))
    result.update(met=all(checks.values()), status='empirical_plateau' if all(checks.values()) else 'not_stable',
        checks=checks, first_step=recent[0]['step'], last_step=recent[-1]['step'],
        minimum_success_rate=float(rates.min()), maximum_collision_rate=float(collisions.max()),
        success_rate_span=float(np.ptp(rates)), return_relative_span=return_span,
        completion_time_relative_span=time_span)
    return result


def verify_parameter_mean(snapshots, actor):
    """Exact float64 accumulation/float32 publication, including every layer."""
    import torch
    require(len(snapshots) == 5 and all(set(x) == set(actor) for x in snapshots), 'Incomplete five-Actor state dictionaries')
    for name, value in actor.items():
        require(torch.is_tensor(value) and torch.isfinite(value).all().item(), 'Nonfinite/missing derived tensor: '+name)
        require(all(torch.is_tensor(x[name]) and x[name].shape == value.shape and x[name].dtype == value.dtype
                    and torch.isfinite(x[name]).all().item() for x in snapshots), 'Incompatible source tensor: '+name)
        expected = torch.stack([x[name].double() for x in snapshots]).mean(dim=0).to(value.dtype)
        require(torch.equal(expected, value), 'Derived tensor differs from the fixed arithmetic mean: '+name)


def _same(first, second):
    import torch
    if torch.is_tensor(first):
        return torch.is_tensor(second) and first.dtype == second.dtype and torch.equal(first, second)
    if isinstance(first, dict):
        return isinstance(second, dict) and set(first) == set(second) and all(_same(first[k], second[k]) for k in first)
    if isinstance(first, (list, tuple)):
        return type(second) is type(first) and len(first) == len(second) and all(_same(a, b) for a, b in zip(first, second))
    return type(first) is type(second) and first == second


def verify_final_average(directory):
    """Return evidence only for the completed final window; otherwise fail."""
    directory = Path(directory).resolve()
    config, raw_summary = read(directory/'config.json'), read(directory/'summary.json')
    summary = read(directory/'averaged_policy_summary.json')
    observer = config.get('observer_protocol', {})
    require(observer.get('final_selection_rule') == RULE and observer.get('actor_average_window') == 5 and
        observer.get('actor_snapshot_every') == 10000 and observer.get('actor_average_validation_every') == 20000,
        'Missing or changed predeclared final-average rule')
    final_step = config['steps']
    require(type(final_step) is int and final_step % 20000 == 0 and config.get('early_stop_plateau') is False and
        summary.get('step') == raw_summary.get('step') == final_step and
        summary.get('RL_updates') == raw_summary.get('SAC_updates') and
        summary.get('policy_rule') == observer and summary.get('selected_by_rule') == 'last_five_parameter_mean',
        'Completed original budget and final-average identity are required')
    relative = f'averaged_checkpoints/average_{final_step:09d}.pt'
    require(summary.get('selected_checkpoint') == relative, 'Intermediate/best-score average selection is forbidden')
    validation_path = directory/'averaged_validation.jsonl'
    rows = [json.loads(line) for line in validation_path.read_text(encoding='utf8').splitlines() if line.strip()]
    require([r.get('step') for r in rows] == list(range(60000, final_step+1, 20000)), 'Missing or extra averaged-policy measurements')
    identities = None
    for index, row in enumerate(rows):
        records = row.get('records', [])
        require(row.get('event') == 'validation' and row.get('split') == 'validation' and
            row.get('episodes') == len(records) == config['validation_episodes'], 'Incomplete actual development episodes')
        require(all(r.get('terminal') is True and r.get('L_agi') == 1. and r.get('reason') in
            {'safe_success','intra_collision','inter_collision','target_collision','timeout'} for r in records),
            'Development labels must be genuine full-curriculum terminals')
        current = sorted((r['n_usv'], r['scenario_seed'], r['scenario_sha256']) for r in records)
        if identities is None: identities = current
        require(current == identities and len(set(current)) == len(current), 'The fixed development population changed')
        require(type(row.get('SAC_updates')) is int and row['SAC_updates'] > 0 and
            (index == 0 or row['SAC_updates'] > rows[index-1]['SAC_updates']) and
            row.get('BC_updates') == config['imitation_updates'], 'Actual RL/BC counters are missing or inconsistent')
        safe = [r for r in records if r['reason'] == 'safe_success']
        collision = sum(r['reason'].endswith('collision') for r in records)
        completion = float(np.mean([r['elapsed_s'] for r in safe])) if safe else None
        require(row['successes'] == len(safe) and row['collisions'] == collision and
            row['timeouts'] == len(records)-len(safe)-collision and row['safe_completion_rate'] == len(safe)/len(records)
            and row['mean_return'] == float(np.mean([r['return'] for r in records])) and
            row['success_mean_completion_s'] == completion, 'Reported performance differs from its real episode labels')
        require(row['empirical_plateau'] == plateau_receipt(rows[:index+1], config), 'Averaged plateau receipt is not reproducible')
    compact = [{k:v for k,v in r.items() if k not in ('records','policy_postprocessing','empirical_plateau')} for r in rows]
    observed = plateau_receipt(rows, config)
    require(summary.get('actual_measured_history') == compact and summary.get('empirical_plateau') == observed,
        'Final derived-policy summary differs from recorded physical measurements')
    require(rows[-1]['SAC_updates'] == summary['RL_updates'], 'Final measured policy predates the claimed learner updates')
    require(observed['met'], 'The fixed final averaged policy has not met its registered empirical plateau')
    # Only after the measured plateau passes do we allocate the real tensor audit.
    import torch
    from control.sac import read_checkpoint
    selected_path = directory/relative
    saved = read_checkpoint(selected_path)
    raw_path = directory/f'checkpoints/validation_{final_step:09d}.pt'
    raw = read_checkpoint(raw_path)
    processing = saved.get('policy_postprocessing', {})
    require(processing == rows[-1].get('policy_postprocessing') and processing.get('kind') == 'rolling_actor_parameter_mean'
        and processing.get('no_optimizer_updates') is True and processing.get('no_metric_smoothing') is True,
        'Missing or inconsistent parameter-mean provenance')
    require(sha(selected_path) == rows[-1]['checkpoint_sha256'] and sha(raw_path) == processing['raw_checkpoint_sha256'],
        'Selected/raw weights differ from their measured identities')
    parent = directory.parent
    protocol_path = parent/'protocol.json'
    protocol = read(protocol_path)
    require(sha(protocol_path) == processing['protocol_sha256'] and protocol.get('final_average_plateau_required') is True
        and protocol.get('from_scratch') is True and protocol.get('checkpoint_loaded') is False and
        protocol.get('harness_sha256') == config.get('observer_harness_sha256') == sha(parent/'harness.py')
        and datetime.fromisoformat(protocol['created_at_utc']) < datetime.fromisoformat(saved['run_origin']['created_at_utc']),
        'The averaging rule lacks immutable, pretraining provenance')
    request_relative = f"configs/{config['policy_mode']}_seed_{config['seed']}.json"
    require(config['seed'] in protocol['seeds'] and final_step == protocol['world_steps_per_seed'] and
        summary['RL_updates'] == protocol['RL_updates_per_seed'] and
        sha(parent/request_relative) == protocol['files'].get(request_relative) and
        read(parent/request_relative) == saved['run_origin']['requested_config'] and
        all(r.get('library_manifest_sha256') == protocol['manifests']['dev'] for row in rows for r in row['records']),
        'The measured training request or development identities differ from preregistration')
    window = processing.get('window', [])
    require([r.get('step') for r in window] == list(range(final_step-40000, final_step+1, 10000)),
        'Only the final five consecutive Actor snapshots may be selected')
    tensors, files = [], [selected_path, raw_path, validation_path, directory/'averaged_policy_summary.json', protocol_path, parent/'harness.py', parent/request_relative]
    for row in window:
        path = directory/f"monitor_actor_snapshots/actor_{row['step']:09d}.pt"
        require(Path(row['path']).name == path.name and sha(path) == row['sha256'], 'Missing/changed source Actor snapshot')
        source = torch.load(path, map_location='cpu', weights_only=True)
        require(source.get('format') == 'usv-raw-actor-monitor-v1' and source['step'] == row['step']
            and source.get('protocol_sha256') == processing['protocol_sha256'], 'Incorrect Actor source metadata')
        tensors.append(source['actor']); files.append(path)
    verify_parameter_mean(tensors, saved['training']['actor'])
    require(_same(tensors[-1], raw['training']['actor']), 'Final source Actor is not the actual raw training Actor')
    require(_same({k:v for k,v in saved.items() if k not in ('training','policy_postprocessing')},
                  {k:v for k,v in raw.items() if k != 'training'}) and
            _same({k:v for k,v in saved['training'].items() if k != 'actor'},
                  {k:v for k,v in raw['training'].items() if k != 'actor'}), 'Averaging changed non-Actor training metadata')
    return {'kind':'fixed_final_actor_parameter_mean','path':str(selected_path), 'sha256':sha(selected_path),
        'step':final_step,'SAC_updates':summary['RL_updates'],'empirical_plateau':observed,
        'raw_actor_empirical_plateau':raw_summary.get('empirical_plateau'), 'outcome_smoothing':False,
        'source_snapshots':window, 'evidence_files':{str(path):sha(path) for path in files}}
