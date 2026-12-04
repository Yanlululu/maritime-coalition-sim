"""Authorized dev-only seed-41 preflight, with one CPU worker pool at a time.

Run on the remote host with its foundation Python runtime. No eval directory
is read. An incomplete/incompatible training result or output is not reused.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

ROOT = Path('/root/autodl-tmp/usv_foundation_v11')
TRAINING = ROOT / 'results/v11/main_training/fusion_seed_41'
OUT = ROOT / 'results/v11/dev/main_seed41_preflight'
DATASET = ROOT / 'data/benchmarks_v11/dev'
sys.path.insert(0, str(ROOT))


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            result.update(block)
    return result.hexdigest()


def memory_budget():
    """Use a finite container cgroup limit when psutil exposes host memory."""
    import psutil
    available = psutil.virtual_memory().available
    report = {'host_available_gib': available / 1024**3, 'budget_source': 'host'}
    for limit_path, current_path in [('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory.current'),
                                     ('/sys/fs/cgroup/memory/memory.limit_in_bytes', '/sys/fs/cgroup/memory/memory.usage_in_bytes')]:
        try:
            limit = int(Path(limit_path).read_text().strip())
            current = int(Path(current_path).read_text().strip())
        except (OSError, ValueError):
            continue
        if 0 < limit < 2**60:
            available = min(available, max(0, limit - current))
            report.update(budget_source=limit_path, limit_gib=limit / 1024**3, current_gib=current / 1024**3)
            break
    report['available_budget_gib'] = available / 1024**3
    return available, report


def write_json(path, value):
    path = Path(path)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if path.exists():
        if read_json(path) != value:
            raise FileExistsError(f'Refusing to overwrite different evidence: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        stream.write(text)


def classify_window(row, horizon):
    status = row['label_status']
    elapsed = float(row['future_elapsed_s'])
    if status == 'safe_confirmation' and float(row['remaining_confirmation_time_s']) <= horizon + 1e-8:
        return 'safe_confirmation'
    if status in ('observed_collision', 'deadline_failure') and elapsed <= horizon + 1e-8:
        return status
    if elapsed < horizon - 1e-8 and row['right_censored']:
        return 'earlier_external_censoring'
    return 'right_censored_at_window'


def horizon_analysis(rows):
    windows = []
    for horizon in (20.0, 30.0, 45.0, 60.0, 180.0):
        counts = Counter(classify_window(row, horizon) for row in rows)
        observed_failures = counts['observed_collision'] + counts['deadline_failure']
        censored = counts['right_censored_at_window'] + counts['earlier_external_censoring']
        later_success = sum(classify_window(row, horizon).startswith(('right_censored', 'earlier_external'))
                            and row['label_status'] == 'safe_confirmation' for row in rows)
        strata = {}
        for size in range(3, 7):
            for tier in ('low', 'medium', 'high'):
                subset = [row for row in rows if row['members_after'] == size and row['difficulty'] == tier]
                strata[f'{size}:{tier}'] = {'n': len(subset), 'outcomes': dict(Counter(classify_window(row, horizon) for row in subset))}
        windows.append({'horizon_s': horizon, 'n': len(rows), 'outcomes': dict(counts),
                        'observed_failure_fraction': observed_failures / len(rows),
                        'right_censored_fraction': censored / len(rows),
                        'failure_or_censoring_fraction': (observed_failures + censored) / len(rows),
                        'short_window_censored_then_confirmed_in_full_observation': later_success,
                        'strata': strata})
    phases = {}
    for name, selected in [('approach', [row for row in rows if row['hold_fraction'] == 0]),
                           ('positive_hold', [row for row in rows if row['hold_fraction'] > 0]),
                           ('midtask_reinforcement', [row for row in rows if row['midtask_reinforcement']])]:
        phases[name] = {'n': len(selected), 'windows': {str(int(h)): dict(Counter(classify_window(row, h) for row in selected)) for h in (20, 30, 45, 60, 180)}}
    return {'schema': 'usv-dev-ch5-window-analysis-v1', 'source': str(OUT / 'ch5/dataset.jsonl'),
            'source_sha256': digest(OUT / 'ch5/dataset.jsonl'), 'same_measured_futures': True,
            'no_new_rollouts_or_resampling': True, 'windows': windows, 'phases': phases,
            'full_observation_label_status': dict(Counter(row['label_status'] for row in rows)),
            'interpretation': 'Nonconfirmation at a shortened window is censoring unless a collision or deadline failure was actually observed by that time. Later known confirmations are not physical failures.'}


def run_stage(name, command):
    log_path = OUT / f'{name}.log'
    print(json.dumps({'stage': name, 'command': shlex.join(command), 'log': str(log_path)}), flush=True)
    with log_path.open('a', encoding='utf-8') as log:
        log.write(json.dumps({'command': command, 'started_at_utc': datetime.now(timezone.utc).isoformat()}) + '\n')
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding='utf-8', bufsize=1)
        for line in process.stdout:
            log.write(line)
            log.flush()
            try:
                progress = json.loads(line)
                count = progress.get('completed_states', progress.get('completed'))
                total = progress.get('total_states', progress.get('total'))
                if count is None or count == total or count % 50 == 0:
                    print(json.dumps({'stage': name, **progress}), flush=True)
            except json.JSONDecodeError:
                print(line, end='', flush=True)
        code = process.wait()
    if code:
        raise RuntimeError(f'{name} exited with status {code}; preserve and inspect {log_path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error('This preflight is authorized for one pool of at most eight CPU workers.')
    summary_path = TRAINING / 'summary.json'
    if not summary_path.is_file():
        raise RuntimeError('Training has not written its final summary; wait for the parent notification.')
    summary = read_json(summary_path)
    if summary.get('empirical_plateau', {}).get('met') is not True:
        raise RuntimeError('The final summary does not meet the empirical plateau criterion.')
    selected = summary.get('selected_checkpoint')
    if not selected or Path(selected).name != 'stable_best.pt':
        raise RuntimeError('The selected checkpoint is not stable_best.pt.')
    checkpoint_source = Path(selected) if Path(selected).is_absolute() else TRAINING / selected
    if not checkpoint_source.is_file():
        raise FileNotFoundError(checkpoint_source)
    dataset_manifest = read_json(DATASET / 'manifest.json')
    if dataset_manifest.get('split') != 'dev':
        raise RuntimeError('Preflight requires the declared dev library, never eval.')
    memory_available, resource_report = memory_budget()
    if memory_available < 4 * 1024**3:
        raise RuntimeError('Less than 4 GiB available RAM; do not start this worker pool.')
    print(json.dumps({'training_plateau_met': True, 'training_step': summary['step'],
                      'memory_budget': resource_report, 'workers': args.workers}), flush=True)
    checkpoint = OUT / 'checkpoints/stable_best.pt'
    ch5 = OUT / 'ch5'
    calibration = ch5 / 'efficacy_calibration.json'
    evaluation = OUT / 'multi'
    collect_command = [sys.executable, '-u', str(ROOT / 'scripts/collect_ch5_efficacy_data.py'),
                       '--out', str(ch5), '--checkpoint', str(checkpoint), '--baseline', 'ARBoids',
                       '--states', '240', '--horizon', '180', '--split', 'dev',
                       '--scenario-dataset', str(DATASET), '--workers', str(args.workers)]
    evaluate_command = [sys.executable, '-u', str(ROOT / 'evaluate_foundation.py'), 'multi',
                        '--dataset', str(DATASET), '--out', str(evaluation),
                        '--checkpoint', '41=' + str(checkpoint), '--trained-seeds', '41',
                        '--groups', '6_3', '9_4', '--allow-partial', '--workers', str(args.workers),
                        '--alns-iterations', '16', '--efficacy-calibration', str(calibration)]
    definition = {'schema': 'usv-main-seed41-dev-preflight-v1', 'split': 'dev', 'training_summary_sha256': digest(summary_path),
                  'checkpoint_source': str(checkpoint_source), 'checkpoint_sha256': digest(checkpoint_source),
                  'dataset_manifest_sha256': digest(DATASET / 'manifest.json'), 'states': 240, 'horizon_s': 180,
                  'groups': ['6_3', '9_4'], 'expected_episodes': 800, 'workers': args.workers,
                  'collect_command': collect_command, 'evaluate_command': evaluate_command}
    definition_path = OUT / 'preflight_definition.json'
    if OUT.exists() and any(OUT.iterdir()) and not definition_path.is_file():
        raise FileExistsError('Existing output has no compatible preflight definition; do not overwrite it.')
    write_json(definition_path, definition)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if checkpoint.exists():
        if digest(checkpoint) != definition['checkpoint_sha256']:
            raise FileExistsError('Frozen checkpoint differs from the selected training artifact.')
    else:
        shutil.copyfile(checkpoint_source, checkpoint)
    write_json(OUT / 'training_summary.json', summary)
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    run_stage('collect_ch5', collect_command)
    rows = [json.loads(line) for line in (ch5 / 'dataset.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    if len(rows) != 240 or len({row['state_id'] for row in rows}) != 240:
        raise RuntimeError('Balanced preflight collection must have exactly 240 measured states/futures.')
    from scheduling import CalibratedEfficacyEstimator
    estimator = CalibratedEfficacyEstimator.fit(rows)
    artifact = estimator.to_dict()
    write_json(calibration, artifact)
    analysis = horizon_analysis(rows)
    write_json(OUT / 'horizon_analysis.json', analysis)
    print(json.dumps({'stage': 'calibration', 'bins': {key: {field: cell[field] for field in ('n', 'success', 'fail', 'time_n', 'probability', 'duration_scale')}
                                                     for key, cell in artifact['parameters']['bins'].items()}}), flush=True)
    print(json.dumps({'stage': 'horizon_analysis', 'windows': [{key: value for key, value in row.items() if key != 'strata'} for row in analysis['windows']]}), flush=True)
    run_stage('evaluate_multi', evaluate_command)
    episodes = [read_json(path) for path in (evaluation / 'episodes').rglob('*.json')]
    if len(episodes) != 800 or any(row['complete'] is not True for row in episodes):
        raise RuntimeError('The preflight evaluation has not completed all 800 episodes.')
    aggregates = []
    for group, method in sorted({(row['group'], row['method']) for row in episodes}):
        subset = [row for row in episodes if row['group'] == group and row['method'] == method]
        counts = Counter(row['reason'] for row in subset)
        aggregates.append({'group': group, 'method': method, 'n': len(subset), 'terminal_counts': dict(counts),
                           'success_rate': counts['safe_success'] / len(subset),
                           'reinforcements': sum(row['reinforcement_count'] for row in subset),
                           'constraint_violations': sum(row['constraint_violations'] for row in subset)})
    result = {'schema': 'usv-main-seed41-dev-preflight-summary-v1', 'diagnostic_only': True,
              'definition': definition, 'calibration_sha256': digest(calibration), 'aggregates': aggregates,
              'horizon_analysis': str(OUT / 'horizon_analysis.json'), 'evaluation_manifest': str(evaluation / 'evaluation_manifest.json')}
    write_json(OUT / 'preflight_summary.json', result)
    print(json.dumps({'stage': 'complete', 'out': str(OUT), 'aggregates': aggregates}), flush=True)


if __name__ == '__main__':
    main()
