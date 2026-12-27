"""Integration-step sensitivity of the actual thesis execution stack.

This diagnostic does not tune target speeds, deadlines, weights or safety rules.
The same declared source cases are run at three nested physics steps. Endpoint
ODE error and closed-loop terminal sensitivity are different reported quantities;
agreement on these cases is not a proof of global numerical or safety accuracy.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from data.records import atomic_json, file_sha256
from env.dynamics import advance_hulls, derivative, wrap
from env.scenarios import benchmark_scenes
from .evidence import new_run, source_receipt
from .profiles import apply_profile
from .protocol import adapt_scene

STEPS = (.05, .025, .0125)


def held_input_reference():
    """Compare the production Euler hull step against an accurate ODE solution."""
    initial = np.array([[0., 0., .3, 1.2, .15, .05]])
    current = np.array([.04, -.02])
    outputs = []
    for name, thrust in [('straight', [800., 800.]), ('turning', [900., 100.]),
                         ('unforced_damping', [0., 0.])]:
        forcing = np.asarray([thrust], dtype=float)
        reference = solve_ivp(lambda t, y: derivative(y.reshape(1, 6), forcing, current).ravel(),
            (0., 10.), initial.ravel(), method='DOP853', rtol=1e-11, atol=1e-12)
        if not reference.success:
            raise RuntimeError(reference.message)
        truth = reference.y[:, -1].reshape(1, 6)
        rows = []
        for dt in STEPS:
            state = initial.copy()
            for _ in range(round(10. / dt)):
                advance_hulls(state, forcing, current, dt)
            error = state - truth
            error[:, 2] = wrap(error[:, 2])
            rows.append({'dt_sim_s': dt, 'position_error_m': float(np.linalg.norm(error[:, :2])),
                'heading_error_rad': float(abs(error[0, 2])),
                'body_velocity_error': error[0, 3:].tolist(),
                'final_state': state[0].tolist()})
        outputs.append({'name': name, 'duration_s': 10., 'thrust_N': thrust,
            'initial_state': initial[0].tolist(), 'current_mps': current.tolist(),
            'reference_final_state': truth[0].tolist(), 'steps': rows,
            'position_error_decreases_on_halving': all(rows[i+1]['position_error_m'] < rows[i]['position_error_m']
                                                      for i in range(len(rows)-1))})
    return {'reference_solver': 'scipy.integrate.solve_ivp DOP853',
            'reference_rtol': 1e-11, 'reference_atol': 1e-12, 'cases': outputs}


def _worker(job):
    import torch
    from env.world import World
    from .controllers import ProfiledFusionController
    from .diagnostics import trace_episode
    from .scheduling import DistanceDispatcher
    torch.set_num_threads(1)
    if source_receipt()['source_sha256'] != job['source_sha256']:
        raise ValueError('The declared executable source changed')
    if file_sha256(job['checkpoint']) != job['checkpoint_sha256']:
        raise ValueError('The fixed feedback policy changed')
    world = World(job['scene'], {'dt_sim': job['dt_sim']})
    result = trace_episode(world, ProfiledFusionController(job['checkpoint'], baseline='ArrivalCost+Fusion'),
        DistanceDispatcher(), job['out'], definition={
            'experiment': 'integration-step-sensitivity-v1',
            'source_entry': job['source_entry'], 'physics_step_override_s': job['dt_sim'],
            'unchanged_control_period_s': world.dt_control,
            'unchanged_configuration_period_s': world.dt_config})
    return {'id': job['id'], 'source_seed': job['scene']['seed'], 'group': job['group'],
            'dt_sim': job['dt_sim'], 'result': result}


def run(library, checkpoint, out, *, count=2, workers=4):
    library, checkpoint, out = map(Path, (library, checkpoint, out))
    if not 1 <= count <= 100 or not 1 <= workers <= 8:
        raise ValueError('Invalid predeclared case or worker count')
    if json.loads((library/'manifest.json').read_text())['split'] != 'dev':
        raise ValueError('Numerical development checks may not read evaluation scenes')
    groups = ('3_1', '6_1', '6_3', '9_4')
    counts = Counter()
    jobs = []
    for entry, source in benchmark_scenes(library, groups):
        group = f"{source['n_usv']}_{source['n_targets']}"
        if counts[group] >= count:
            continue
        counts[group] += 1
        scene = apply_profile(adapt_scene(source, batch_deadline_s=(source['config']['horizon']
                    if source['n_targets'] == 1 else 240.)), 'task-guidance-v3')
        for dt in STEPS:
            index = len(jobs)
            jobs.append({'id': index, 'group': group, 'scene': deepcopy(scene),
                'source_entry': entry, 'dt_sim': dt,
                'checkpoint': str(checkpoint.resolve()), 'checkpoint_sha256': file_sha256(checkpoint),
                'out': str(out.resolve()/f'episode-{index:04d}')})
    if any(counts[group] != count for group in groups):
        raise ValueError('A requested development group is incomplete')
    manifest = new_run(out, {'experiment': 'integration-step-sensitivity-v1', 'jobs': jobs,
        'selection': 'first N frozen development cases in each declared group, before outcomes',
        'source_library_sha256': file_sha256(library/'manifest.json'),
        'formal_evaluation': False, 'control_and_task_parameters_changed': False})
    atomic_json(out/'held_input_reference.json', held_input_reference())
    for job in jobs:
        job['source_sha256'] = manifest['source_sha256']
    results, errors = [], []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        pending = {pool.submit(_worker, job): job['id'] for job in jobs}
        for future in as_completed(pending):
            try:
                result = future.result()
                results.append(result)
                print(json.dumps({'completed': result['id'], 'reason': result['result']['reason']}), flush=True)
            except Exception as exc:
                errors.append({'id': pending[future], 'type': type(exc).__name__, 'message': str(exc)})
    cases = []
    for group, seed in sorted({(row['group'], row['source_seed']) for row in results}):
        rows = sorted([row for row in results if (row['group'], row['source_seed']) == (group, seed)],
                      key=lambda row: -row['dt_sim'])
        complete = len(rows) == len(STEPS)
        safe = all(row['result']['safe_success'] for row in rows) if complete else False
        cases.append({'group': group, 'source_seed': seed, 'complete': complete,
            'terminal_class_consistent': complete and len({row['result']['reason'] for row in rows}) == 1,
            'successful_completion_time_spread_s': (max(row['result']['elapsed_s'] for row in rows) -
                min(row['result']['elapsed_s'] for row in rows)) if safe else None,
            'steps': [{'dt_sim_s': row['dt_sim'], 'reason': row['result']['reason'],
                'elapsed_s': row['result']['elapsed_s'],
                'minimum_swept_separation_m': row['result']['minimum_swept_separation_m'],
                'confirmed_targets': row['result']['confirmed_targets']} for row in rows]})
    report = {'schema': 'thesis-integration-sensitivity-v1',
        'complete': len(results) == len(jobs) and not errors, 'declared_episodes': len(jobs),
        'executed_episodes': len(results), 'errors': errors, 'cases': cases,
        'held_input': json.loads((out/'held_input_reference.json').read_text()),
        'all_terminal_classes_consistent': all(case['terminal_class_consistent'] for case in cases) and not errors,
        'formal_performance_claim': False, 'global_numerical_accuracy_claim': False,
        'episodes': sorted(results, key=lambda row: row['id'])}
    atomic_json(out/'sensitivity.json', report)
    if not report['complete']:
        raise RuntimeError('Numerical experiment has execution errors; see sensitivity.json')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, default=Path('data/benchmarks_v12/dev'))
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--count', type=int, default=2)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    result = run(args.library, args.checkpoint, args.out, count=args.count, workers=args.workers)
    print(json.dumps({'complete': result['complete'], 'executed': result['executed_episodes']}))


if __name__ == '__main__':
    main()
