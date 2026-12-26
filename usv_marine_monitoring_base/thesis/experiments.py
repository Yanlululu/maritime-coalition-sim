"""Predeclared development diagnosis; never formal-test selection or filtering."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import multiprocessing as mp
from pathlib import Path
from data.records import atomic_json, file_sha256
from env.scenarios import benchmark_scenes
from .evidence import new_run, source_receipt
from .protocol import adapt_scene


def _worker(job):
    import torch
    from control.controller import FusionController
    from env.world import World
    from .controllers import FixedFusionController, ProfiledFixedFusionController, HungarianBoidsController, ProfiledFusionController
    from .diagnostics import trace_episode
    from .scheduling import DistanceDispatcher
    torch.set_num_threads(1)
    if source_receipt()['source_sha256'] != job['source_sha256']:
        raise RuntimeError('Runtime source changed after declaration')
    checkpoint, method = job['checkpoint'], job['method']
    if checkpoint and file_sha256(checkpoint) != job['checkpoint_sha256']:
        raise RuntimeError('Checkpoint changed after declaration')
    if method == 'HungarianBoids':
        controller = HungarianBoidsController()
    elif method.startswith('FixedLambda:'):
        controller = (ProfiledFixedFusionController if job.get('task_trained') else FixedFusionController)(
            checkpoint, float(method.split(':')[1]))
    elif job.get('task_trained', False):
        controller = ProfiledFusionController(checkpoint, baseline=method)
    else:
        controller = FusionController(checkpoint, baseline=method)
    result = trace_episode(World(job['scene'], config=job.get('rule_overrides', {})), controller, DistanceDispatcher(job['crew_size']),
        job['out'], definition={'experiment_id': job['id'], 'method_label': method,
            'training_seed': job['training_seed'], 'upstream_replication': False,
            'checkpoint_role': 'task_trained_final_step' if job.get('task_trained') else 'historical_fixed_step_diagnostic', 'source_entry': job['source_entry']})
    return {'id': job['id'], 'method': method, 'training_seed': job['training_seed'],
            'group': job['group'], 'scene_seed': job['scene']['seed'],
            'guard': job['scene']['config']['safety_guard_version'], 'crew_size': job['crew_size'],
            'result': result}


def run_matrix(library, checkpoints, output, *, count=6, seeds=(41,),
               groups=('3_1','4_1','5_1','6_1','6_3','9_4'),
               methods=('Boids','SAC','ARBoids','ArrivalCost+Fusion','FixedLambda:0.25','FixedLambda:0.5','FixedLambda:0.75'),
               guard='intermediate-projection-v2', multi_deadline=240., crew_size=3, workers=4, rule_overrides=None, profile=None, task_checkpoints=None):
    library, checkpoints, output = Path(library), Path(checkpoints), Path(output)
    if count < 1 or count > 100 or workers < 1 or workers > 8:
        raise ValueError('Use 1..100 cases per group and 1..8 workers')
    rule_overrides = dict(rule_overrides or {})
    if not set(rule_overrides) <= {'boids_max_speed','boids_phase_gain'}:
        raise ValueError('Only declared rule speed/phase diagnostic overrides are allowed')
    for key,value in rule_overrides.items():
        if not math.isfinite(value) or value < 0:
            raise ValueError('Rule overrides must be finite and nonnegative')
    if not 0 < rule_overrides.get('boids_max_speed',2.2) <= 10./3.:
        raise ValueError('Rule desired speed must not exceed the straight full-thrust reference')
    library_manifest = json.loads((library/'manifest.json').read_text())
    if library_manifest['split'] != 'dev':
        raise ValueError('This command is development-only, never eval/holdout')
    permitted = {'Boids','HungarianBoids','SAC','ARBoids','ArrivalCost+Fusion','FixedLambda:0.25','FixedLambda:0.5','FixedLambda:0.75'}
    if not set(methods) <= permitted or len(set(methods)) != len(methods):
        raise ValueError('Unknown or duplicated diagnostic method')
    sources = defaultdict(list)
    for entry, source in benchmark_scenes(library, groups):
        group = f"{source['n_usv']}_{source['n_targets']}"
        if len(sources[group]) < count:
            sources[group].append((entry, source))
    jobs = []
    for group in groups:
        if len(sources[group]) != count:
            raise ValueError('Incomplete source group')
        for entry, source in sources[group]:
            deadline = source['config']['horizon'] if source['n_targets'] == 1 else multi_deadline
            scene = adapt_scene(source, batch_deadline_s=deadline, guard_version=guard)
            if profile is not None:
                from .profiles import apply_profile
                scene = apply_profile(scene, profile)
            for method in methods:
                for seed in ((None,) if method in ('Boids','HungarianBoids') else seeds):
                    if method in ('Boids','HungarianBoids'):
                        checkpoint = None
                    elif task_checkpoints is not None:
                        role='sac' if method=='SAC' else 'fusion'
                        directory=Path(task_checkpoints)/f'{role}_seed_{seed}'
                        checkpoint=directory/('actor.pt' if (directory/'actor.pt').is_file() else 'final.pt')
                    elif method == 'SAC':
                        checkpoint = checkpoints / f'main_training_attempt002/sac_seed_{seed}/checkpoints/validation_000600000.pt'
                    else:
                        checkpoint = checkpoints / f'main_training_attempt003/fusion_seed_{seed}/checkpoints/validation_000700000.pt'
                    if checkpoint and not checkpoint.is_file():
                        raise FileNotFoundError(checkpoint)
                    index = len(jobs)
                    jobs.append({'id': index, 'group': group, 'source_entry': entry, 'scene': scene,
                        'method': method, 'training_seed': seed, 'task_trained':task_checkpoints is not None and method not in ('Boids','HungarianBoids'), 'crew_size': crew_size, 'rule_overrides':rule_overrides,
                        'checkpoint': str(checkpoint.resolve()) if checkpoint else None,
                        'checkpoint_sha256': file_sha256(checkpoint) if checkpoint else None,
                        'out': str(output.resolve()/f'episode-{index:05d}')})
    manifest = new_run(output, {'experiment': 'fixed-step-development-diagnosis-v1',
        'formal_evaluation': False, 'selection': 'first N frozen dev entries, before any outcome',
        'library_manifest_sha256': file_sha256(library/'manifest.json'),
        'count_per_group': count, 'jobs': jobs, 'control_profile':profile, 'rule_overrides':rule_overrides, 'single_deadline_rule': 'original single deadline unchanged',
        'multi_common_deadline_s': multi_deadline, 'workers': workers,
        'method_comparison_scope': 'task training protocol' if task_checkpoints else 'diagnostic; historical budgets/architectures are not matched'})
    for job in jobs:
        job['source_sha256'] = manifest['source_sha256']
    results, errors = [], []
    if workers == 1:
        for job in jobs:
            try:
                item = _worker(job)
                results.append(item)
                print(json.dumps({'completed': item['id'], 'reason': item['result']['reason']}), flush=True)
            except Exception as exc:
                errors.append({'id': job['id'], 'type': type(exc).__name__, 'message': str(exc)})
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
            pending = {pool.submit(_worker, job): job['id'] for job in jobs}
            for future in as_completed(pending):
                try:
                    item = future.result()
                    results.append(item)
                    print(json.dumps({'completed': item['id'], 'reason': item['result']['reason']}), flush=True)
                except Exception as exc:
                    errors.append({'id': pending[future], 'type': type(exc).__name__, 'message': str(exc)})
    results.sort(key=lambda row: row['id'])
    aggregate = defaultdict(list)
    for row in results:
        aggregate[(row['method'], row['group'])].append(row['result'])
    summary = []
    for (method, group), rows in sorted(aggregate.items()):
        times = [row['successful_completion_time_s'] for row in rows if row['safe_success']]
        summary.append({'method': method, 'group': group, 'episodes': len(rows),
            'safe_successes': len(times), 'terminal_reasons': dict(Counter(row['reason'] for row in rows)),
            'mean_success_time_s': sum(times)/len(times) if times else None,
            'collision_relations': dict(Counter(row['terminal_collision']['relation'] for row in rows if row['terminal_collision'])),
            'constraint_violations': sum(len(row['constraint_violations']) for row in rows)})
    report = {'schema': 'thesis-development-matrix-v1', 'planned': len(jobs), 'completed': len(results),
        'errors': errors, 'complete': len(results)==len(jobs) and not errors,
        'source_sha256': manifest['source_sha256'], 'summary': summary, 'episodes': results,
        'not_formal_performance_evidence': True}
    atomic_json(output/'matrix.json', report)
    if errors:
        raise RuntimeError(f'{len(errors)} declared jobs failed; see matrix.json')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library',type=Path,default=Path('data/benchmarks_v12/dev'))
    parser.add_argument('--checkpoints',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--count',type=int,default=6)
    parser.add_argument('--seeds',type=int,nargs='+',default=[41])
    parser.add_argument('--groups',nargs='+',default=['3_1','4_1','5_1','6_1','6_3','9_4'])
    parser.add_argument('--methods',nargs='+',default=['Boids','SAC','ARBoids','ArrivalCost+Fusion','FixedLambda:0.25','FixedLambda:0.5','FixedLambda:0.75'])
    parser.add_argument('--guard',choices=['legacy-endpoint-v1','intermediate-projection-v2'],default='intermediate-projection-v2')
    parser.add_argument('--multi-deadline',type=float,default=240.)
    parser.add_argument('--crew-size',type=int,default=3)
    parser.add_argument('--task-checkpoints',type=Path)
    parser.add_argument('--profile',choices=['legacy-guidance-v1','task-guidance-v2','task-guidance-v3'])
    parser.add_argument('--rule-speed',type=float)
    parser.add_argument('--phase-gain',type=float)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    report=run_matrix(args.library,args.checkpoints,args.out,count=args.count,seeds=args.seeds,
        groups=args.groups,methods=args.methods,guard=args.guard,multi_deadline=args.multi_deadline,
        crew_size=args.crew_size,workers=args.workers, profile=args.profile, task_checkpoints=args.task_checkpoints, rule_overrides={k:v for k,v in [('boids_max_speed',args.rule_speed),('boids_phase_gain',args.phase_gain)] if v is not None})
    print(json.dumps({'complete':report['complete'],'episodes':report['completed']}))

if __name__=='__main__':
    main()
