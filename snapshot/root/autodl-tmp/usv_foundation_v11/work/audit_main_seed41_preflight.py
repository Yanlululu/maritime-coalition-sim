"""Audit completed dev traces for task timing and prospective Ch5 sampling.

These are observational timing counts, not newly collected counterfactual
Ch5 futures. Exact restorable snapshots must be captured in a future rollout.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np

from main_seed41_preflight import OUT, DATASET, read_json, write_json

WINDOWS = (20.0, 30.0, 45.0, 60.0, 180.0)
ELAPSED = (10.0, 30.0, 60.0, 90.0)
PHASES = (.25, .5, .75)


def quantiles(values):
    values = [float(value) for value in values if value is not None]
    return {'n': len(values), 'min': min(values), 'median': float(np.median(values)),
            'p90': float(np.quantile(values, .9)), 'max': max(values)} if values else {'n': 0}


def sample_outcome(target, time, horizon):
    end = time + horizon
    completion = target['completion_time']
    if completion is not None and completion <= end + 1e-8:
        return 'safe_confirmation'
    if target['episode_end'] <= end + 1e-8:
        return target['terminal_task_status']
    return 'right_censored_at_window'


def main():
    summary = read_json(OUT / 'preflight_summary.json')
    records = [read_json(path) for path in (OUT / 'multi/episodes').rglob('*.json')]
    if len(records) != 800:
        raise RuntimeError('Audit only the completed 800-episode preflight.')
    scenes = {}
    for group in ('6_3', '9_4'):
        for path in (DATASET / group).glob('*.json'):
            scene = read_json(path)
            scenes[scene['id']] = scene
    targets = []
    stage_counts = defaultdict(Counter)
    stage_targets = defaultdict(set)
    stage_later_confirmed = Counter()
    stage_opportunities = Counter()
    for index, record in enumerate(records):
        scene = scenes[record['scene_id']]
        events = [json.loads(line) for line in (OUT / 'multi' / record['events']).read_text().splitlines()]
        starts = {event['target_id']: event for event in events if event['kind'] == 'task_started'}
        stop = float(record['elapsed_s'])
        missed_deadlines = [j for j, completion in enumerate(record['completion_times'])
                            if completion is None and scene['targets'][j]['deadline'] <= stop + 1e-6]
        with np.load(OUT / 'multi' / record['trajectory']) as trace:
            times = trace['time']
            valid_counts, gaps, hold = trace['valid_counts'], trace['gaps'], trace['hold']
            confirmed = trace['confirmed']
            for j, spec in enumerate(scene['targets']):
                start = starts.get(j)
                dispatch = float(start['time']) if start else None
                completion = record['completion_times'][j]
                if completion is not None:
                    terminal = 'safe_confirmation'
                elif record['reason'].endswith('collision'):
                    terminal = 'observed_global_collision'
                elif j in missed_deadlines:
                    terminal = 'own_deadline_failure'
                elif record['reason'] == 'timeout' and missed_deadlines:
                    terminal = 'other_task_deadline_censored'
                else:
                    terminal = 'episode_horizon_censored'
                after_dispatch = times >= (dispatch if dispatch is not None else stop + 1)
                coverage = (valid_counts[:, j] >= 3) & (gaps[:, j] <= float(trace['phi_gap_max'])) & after_dispatch
                three = (valid_counts[:, j] >= 3) & after_dispatch
                first_three = float(times[np.flatnonzero(three)[0]]) if three.any() else None
                first_coverage = float(times[np.flatnonzero(coverage)[0]]) if coverage.any() else None
                row = {'scene_id': record['scene_id'], 'group': record['group'], 'method': record['method'],
                       'target_id': j, 'difficulty': spec['difficulty'], 'mode': spec['mode'],
                       'dispatch_time': dispatch, 'world_started_at_equals_dispatch': True,
                       'first_three_in_ring_time': first_three, 'first_valid_coverage_time': first_coverage,
                       'completion_time': completion, 'deadline': spec['deadline'], 'episode_end': stop,
                       'terminal_task_status': terminal, 'global_reason': record['reason'],
                       'remaining_deadline_at_dispatch': spec['deadline'] - dispatch if dispatch is not None else None,
                       'remaining_deadline_at_first_coverage': spec['deadline'] - first_coverage if first_coverage is not None else None,
                       'remaining_deadline_at_completion': spec['deadline'] - completion if completion is not None else None,
                       'initial_size': len(start['members']) if start else 0,
                       'reinforcement_count': sum(event['kind'] == 'task_reinforced' and event['target_id'] == j for event in events)}
                targets.append(row)
                identity = (record['scene_id'], record['method'], j)
                # Define sampling opportunities in advance, without falling
                # back to a last preconfirmation frame for an unreached phase.
                candidates = []
                if dispatch is not None:
                    candidates.append(('dispatch', dispatch))
                    for elapsed in ELAPSED:
                        requested = dispatch + elapsed
                        at = int(np.searchsorted(times, requested - 1e-9))
                        if at < len(times) and times[at] < stop - 1e-8 and not confirmed[at, j]:
                            candidates.append((f'elapsed_{int(elapsed)}', float(times[at])))
                    for phase in PHASES:
                        selected = np.flatnonzero((hold[:, j] >= phase * float(trace['T_hold'])) & after_dispatch & ~confirmed[:, j])
                        if len(selected) and times[selected[0]] < stop - 1e-8:
                            candidates.append((f'hold_{phase:g}', float(times[selected[0]])))
                for stage, at in candidates:
                    stage_opportunities[(record['group'], record['method'], stage)] += 1
                    for horizon in WINDOWS:
                        key = (record['group'], record['method'], stage, horizon)
                        outcome = sample_outcome(row, at, horizon)
                        stage_counts[key][outcome] += 1
                        stage_targets[key].add(identity)
                        stage_later_confirmed[key] += int(outcome == 'right_censored_at_window' and completion is not None)
        if (index + 1) % 200 == 0:
            print(json.dumps({'audited_episodes': index + 1, 'total': 800}), flush=True)
    task_summary = []
    for group, method in sorted({(row['group'], row['method']) for row in targets}):
        selected = [row for row in targets if row['group'] == group and row['method'] == method]
        status = Counter(row['terminal_task_status'] for row in selected)
        task_summary.append({'group': group, 'method': method, 'targets': len(selected), 'task_outcomes': dict(status),
                             'never_dispatched': sum(row['dispatch_time'] is None for row in selected),
                             'timing_distributions': {field: quantiles([row[field] for row in selected]) for field in (
                                 'dispatch_time', 'first_three_in_ring_time', 'first_valid_coverage_time', 'completion_time',
                                 'remaining_deadline_at_dispatch', 'remaining_deadline_at_first_coverage', 'remaining_deadline_at_completion')}})
    stages = []
    for key, counts in sorted(stage_counts.items()):
        group, method, stage, horizon = key
        n = sum(counts.values())
        observed = counts['own_deadline_failure'] + counts['observed_global_collision']
        censored = sum(count for label, count in counts.items() if 'censored' in label)
        stages.append({'group': group, 'method': method, 'stage': stage, 'horizon_s': horizon,
                       'n_observational_states': n, 'unique_target_trajectories': len(stage_targets[key]),
                       'outcomes': dict(counts), 'observed_failure_fraction': observed / n,
                       'right_censored_fraction': censored / n, 'failure_or_censoring_fraction': (observed + censored) / n,
                       'window_censored_with_later_observed_confirmation': stage_later_confirmed[key]})
    write_json(OUT / 'task_timing_audit.json', {'schema': 'usv-dev-task-timing-audit-v1', 'diagnostic_only': True,
               'sampling_time_resolution_s': .2, 'summary': task_summary, 'targets': targets})
    write_json(OUT / 'sampling_stage_audit.json', {'schema': 'usv-dev-ch5-prospective-stage-audit-v1',
               'diagnostic_only': True, 'new_physical_futures_collected': 0,
               'predeclared_elapsed_offsets_s': list(ELAPSED), 'predeclared_hold_fractions': list(PHASES),
               'unreached_stage_policy': 'No substitution and no fallback to a preconfirmation state.',
               'interpretation': 'Observed continuation under the actual multi-task scheduler, including later reinforcement; not a fixed-coalition counterfactual. Paired methods share scenes and correlated states. Fresh exact snapshots and controller state are required for Ch5 collection.',
               'stages': stages})
    print(json.dumps({'out': str(OUT), 'task_summary': [{key: value for key, value in row.items() if key != 'timing_distributions'} for row in task_summary]}), flush=True)


if __name__ == '__main__':
    main()
