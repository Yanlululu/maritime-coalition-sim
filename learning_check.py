"""Measure native learning against initialization without changing either learner.

Runs a declared segment, preserving the original curriculum, batch and update
frequency. Final-point selection is fixed before observing outcomes. All scene
failures remain in paired comparisons. Intervals condition on one training seed:
they do not establish convergence or variability across training seeds.
"""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import json
import sys
import numpy as np
import torch
from core.training import atomic_save, json_dump


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def paired_comparison(current, reference, *, task: str, resamples: int = 5000):
    """Pair actual episode identities and retain failures, not just successes."""
    left, right = current['episodes'], reference['episodes']
    left_ids = [int(x['scene_seed']) for x in left]
    right_ids = [int(x['scene_seed']) for x in right]
    if not left_ids or len(set(left_ids)) != len(left_ids) or set(left_ids) != set(right_ids):
        raise ValueError('Require the same unique nonempty scene-seed set')
    if len(set(right_ids)) != len(right_ids):
        raise ValueError('Duplicate reference scene seeds')
    by_id = {int(x['scene_seed']): x for x in right}
    right = [by_id[key] for key in left_ids]
    if task == 'control':
        fields = {'success_difference': 'defense_success', 'return_difference': 'return_mean_vessel'}
        completed, time_field = 'defense_success', 'physical_time_s'
    elif task == 'mrta':
        fields = {'task_completion_fraction_difference': 'task_completion_fraction',
                  'reward_difference': 'reward', 'all_tasks_finished_difference': 'all_tasks_finished'}
        completed, time_field = 'all_tasks_finished', 'time'
    else:
        raise ValueError('Unknown task')
    rng = np.random.default_rng(271227)
    indices = rng.integers(0, len(left), size=(resamples, len(left)))
    result = {'paired_scenes': len(left), 'training_seeds': 1,
              'interval_scope': 'scene uncertainty conditional on this one trained policy',
              'bootstrap_resamples': resamples, 'failures_retained': True}
    for label, key in fields.items():
        differences = np.array([float(a[key])-float(b[key]) for a,b in zip(left,right)])
        if not np.isfinite(differences).all(): raise ValueError('Nonfinite paired outcome')
        result[label] = {'mean': float(differences.mean()),
                         'ci95': np.quantile(differences[indices].mean(axis=1), [.025,.975]).tolist()}
    common = [(a,b) for a,b in zip(left,right) if a[completed] and b[completed]]
    result['common_completed_scenes'] = len(common)
    result['mean_time_difference_common_completed'] = (
        float(np.mean([a[time_field]-b[time_field] for a,b in common])) if common else None)
    return result


def run(args):
    out = args.out.resolve()
    if out.exists(): raise FileExistsError('Use a new study directory')
    if min(args.stop_at,args.count,args.threads) < 1 or min(args.seed,args.scene_seed_start) < 0:
        raise ValueError('Invalid training segment, thread count or evaluation seeds')
    torch.set_num_threads(args.threads)
    seeds = list(range(args.scene_seed_start, args.scene_seed_start+args.count))
    out.mkdir(parents=True)
    protocol = {'schema':'native-learning-check-v1','algorithm':args.algorithm,'seed':args.seed,
                'stop_at':args.stop_at,'scene_seeds':seeds,'device':args.device,'threads':args.threads,
                'selection':'last declared point; no evaluation-based selection',
                'evaluation_changes_training_rng':False,'author_sources_modified':False,
                'extra_control_rules':False,'behavior_cloning_updates':0,'thesis_task_migrated':False,
                'driver_sha256':digest(Path(__file__)),
                'runtime':{'python':sys.version,'torch':str(torch.__version__),'numpy':np.__version__}}
    if args.algorithm != 'heteromrta':
        from core.training import Trainer, read_config, run_training, evaluate, implementation
        from core.inference import load_policy
        from core.source import LOCK
        config_path = Path(__file__).parent / 'configs' / f'{args.algorithm}.yaml'
        config = read_config(config_path)
        if not config['training']['warm_steps'] < args.stop_at <= config['training']['total_steps']:
            raise ValueError('Segment must include updates after warm-up, within original budget')
        protocol.update(full_budget=config['training']['total_steps'],configuration=config,
                        learning_sources=implementation(),config_sha256=digest(config_path))
        json_dump(protocol,out/'protocol.json')
        initial_trainer = Trainer(config,seed=args.seed,device=args.device,threads=args.threads)
        atomic_save({'schema':'native-arboids-actor-v1','config':config,'source':LOCK,'steps':0,
                     'actor':initial_trainer.agent.actor.state_dict()},out/'initial_actor.pt')
        initial = evaluate(initial_trainer.agent,config,seeds)
        boids = evaluate(None,config,seeds,method='Boids')
        json_dump(initial,out/'initial.json'); json_dump(boids,out/'boids.json')
        del initial_trainer
        print(json.dumps({'stage':'initial_evaluation','initial_success':initial['success_rate'],
                          'boids_success':boids['success_rate']}),flush=True)
        summary = run_training(config,out/'training',seed=args.seed,device=args.device,
                               threads=args.threads,stop_at=args.stop_at)
        policy,config,step = load_policy(out/'training/actor.pt',device=args.device)
        final = evaluate(policy,config,seeds)
        final['actual_training_step'] = step
        json_dump(final,out/'final.json')
        comparisons = {'against_initial':paired_comparison(final,initial,task='control'),
                       'against_boids':paired_comparison(final,boids,task='control')}
        positive = comparisons['against_initial']['success_difference']['ci95'][0] > 0
        task = 'native_target_defense_not_thesis_sustained_encirclement'
    else:
        from mrta.training import Trainer,run_training,implementation,native_config
        from mrta.inference import load_policy
        from mrta.rollout import evaluate
        from mrta.source import LOCK, ROOT
        if not args.stop_at <= args.group_budget: raise ValueError('Segment exceeds group budget')
        protocol.update(full_budget=args.group_budget,native_config=native_config(),
                        learning_sources=implementation(),execution='serial native sequential decisions',
                        micro_batch=args.micro_batch)
        json_dump(protocol,out/'protocol.json')
        initial_trainer = Trainer(seed=args.seed,device=args.device,threads=args.threads,
                                  micro_batch=args.micro_batch)
        atomic_save({'schema':'native-heteromrta-actor-v1','upstream':LOCK,
                     'native_config':native_config(),'groups':0,'updates':0,
                     'model':initial_trainer.learner.network.state_dict(),
                     'best_model':initial_trainer.learner.baseline.state_dict()},out/'initial_actor.pt')
        initial = evaluate(initial_trainer.learner.network,seeds,device=args.device)
        json_dump(initial,out/'initial.json'); del initial_trainer
        author_path = ROOT/'refs/HeteroMRTA/model/save/checkpoint.pth'
        author,metadata = load_policy(author_path,device=args.device,weights_key='best_model',author_checkpoint=True)
        reference = evaluate(author,seeds,device=args.device)
        reference['provenance'] = {**metadata,'checkpoint_sha256':digest(author_path)}
        json_dump(reference,out/'author.json'); del author
        print(json.dumps({'stage':'initial_evaluation','initial_reward':initial['mean_reward'],
                          'author_reward':reference['mean_reward']}),flush=True)
        summary = run_training(out/'training',groups=args.group_budget,stop_at=args.stop_at,
                               seed=args.seed,device=args.device,threads=args.threads,
                               micro_batch=args.micro_batch,checkpoint_every=32)
        model,metadata = load_policy(out/'training/actor.pt',device=args.device)
        final = evaluate(model,seeds,device=args.device); final['policy'] = metadata
        json_dump(final,out/'final.json')
        comparisons = {'against_initial':paired_comparison(final,initial,task='mrta'),
                       'against_author':paired_comparison(final,reference,task='mrta')}
        positive = comparisons['against_initial']['reward_difference']['ci95'][0] > 0
        task = 'native_heterogeneous_allocation_with_given_service_times'
    report = {'schema':'native-learning-result-v1','task':task,'protocol':protocol,
              'actual_training':summary,'comparisons':comparisons,
              'improvement_over_initial_in_this_seed':bool(positive),'convergence_established':False,
              'published_performance_reproduced':False,'thesis_transfer_authorized_by_this_result':False,
              'artifacts':{str(p.relative_to(out)):digest(p) for p in
                           (out/'initial_actor.pt',out/'training/actor.pt',out/'training/final.pt',
                            out/'initial.json',out/'final.json')}}
    json_dump(report,out/'result.json')
    print(json.dumps({'stage':'completed','training':summary,'comparisons':comparisons},ensure_ascii=False),flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algorithm',choices=('arboids','sac','residual','heteromrta'),required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--stop-at',type=int,required=True,help='Actual stop; full budget remains unchanged')
    parser.add_argument('--group-budget',type=int,default=20000)
    parser.add_argument('--seed',type=int,default=41)
    parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--micro-batch',type=int,default=64)
    parser.add_argument('--count',type=int,default=100)
    parser.add_argument('--scene-seed-start',type=int,default=94000000)
    run(parser.parse_args())


if __name__=='__main__': main()
