"""Weight-loaded functional smoke; an untrained policy need not win a task."""
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--sadcher-source-root', type=Path, required=True)
    p.add_argument('--train-dataset', type=Path, default=ROOT/'data/benchmarks_v12/train')
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    import numpy as np
    import torch
    torch.set_num_threads(1)
    from env import World
    from data.scenarios import generate_scene, benchmark_scenes
    from data.acquisition import select_natural_design, NATURAL_PROTOCOL
    from data.collecting import prepare_collection
    from control.controller import FusionController
    from scheduling.execution import ensure_fleet_execution_controller
    from control.rollout import RolloutCost
    from scheduling import GenericALNS, run_mission
    from data.records import snapshot_hash, file_sha256, validate_cost_record, validate_efficacy_record
    from scripts.collect_ch4_rollout_data import collect_state as collect_ch4
    from scripts.collect_ch5_efficacy_data import collect_state as collect_ch5
    if a.checkpoint is None:
        from control.train import train
        train(dict(seed=222, experiment_role='pilot', steps=32, device='cpu', threads=1, worlds=1, workers=1,
                   batch_size=16, capacity=256, warmup=8, update_every=4,
                   imitation_steps=0, imitation_updates=0, validation_every=0, validate_initial=False,
                   checkpoint_every=0, save_replay=False, log_every=16), a.out/'microtrain')
        checkpoint = a.out/'microtrain/lower.pt'
    else:
        checkpoint = a.checkpoint
    controller = ensure_fleet_execution_controller(FusionController(checkpoint, baseline='ARBoids'))
    single = World(generate_scene(3, 1, 29_150_331, split='dev', difficulty='low'))
    initial = single.save_state()
    before = snapshot_hash(initial)
    scorer = RolloutCost(single, controller)
    pi = single.coalition_configs[0]['pi']
    first = scorer.rollout_cost(initial, pi, [.15]*3, .55)
    second = scorer.rollout_cost(initial, pi, [.15]*3, .55)
    assert first['J'] == second['J'] and np.array_equal(first['final_state'], second['final_state'])
    assert before == snapshot_hash(single.save_state())
    while not single.done:
        single.step(controller.act(single))
    terminal = {'safe_success','intra_collision','inter_collision','target_collision','timeout'}
    assert single.reason in terminal and single.physics_steps > 0 and single.time > 0
    assert (single.reason == 'safe_success') == bool(single.confirmed.all())
    assert all(float(t) > single.T_hold for t in single.completion_times[single.confirmed])
    multi = World(generate_scene(6, 3, 29_150_336, split='dev', difficulty='low'))
    mission = run_mission(multi, controller, GenericALNS(iterations=4, seed=222))
    assert multi.reason in terminal and multi.physics_steps > 0 and not mission.constraint_violations
    assert (multi.reason == 'safe_success') == bool(multi.confirmed.all())
    assert all(float(t) > multi.T_hold for t in multi.completion_times[multi.confirmed])
    common = dict(checkpoint=str(checkpoint), checkpoint_sha256=file_sha256(checkpoint),
                  baseline='ARBoids')
    fingerprint4, _ = prepare_collection(a.out/'ch4',
        dict(schema='usv-ch4-rollout-v1', states=5, baseline='ARBoids',
             scope='functional smoke subset, not a complete acceptance collection',
             smoke_state_ids=['state-000004'], horizon=.4, pi_count=2,
             random_pi_count=0, lambda_grid=[0.,1.], random_lambda_vectors=0,
             warmup_times=[0.]), checkpoint)
    marker4 = collect_ch4(dict(**common, fingerprint=fingerprint4, out=str(a.out/'ch4'), index=4, seed=28_150_004,
                             split='train', horizon=.4, pi_count=2, random_pi_count=0,
                             lambda_grid=[0.,1.], random_lambda_vectors=0, warmup_times=[0.]))
    rows4 = [json.loads(line) for line in (a.out/'ch4'/marker4['records']).read_text().splitlines()]
    assert rows4
    for row in rows4:
        validate_cost_record(row)
    sources = list(benchmark_scenes(a.train_dataset, ['6_1']))
    design = next(item for item in select_natural_design(sources) if item['sampling_design']['final_count']==4 and
                  item['sampling_design']['context_id']==1)
    fingerprint5, _ = prepare_collection(a.out/'ch5',
        dict(schema='usv-ch5-efficacy-v1', states=1, baseline='ARBoids',
             scope='functional smoke only, not population evidence',
             sampling_protocol=NATURAL_PROTOCOL,
             source_scene_sha256=design['source_scene_sha256'],
             sampling_design=design['sampling_design']), checkpoint)
    marker5 = collect_ch5(dict(**common, **design, fingerprint=fingerprint5, out=str(a.out/'ch5'), index=0,
                             seed=design['source_scene']['seed'], split='train', sampling_protocol=NATURAL_PROTOCOL))
    rows5 = [json.loads(line) for line in (a.out/'ch5'/marker5['records']).read_text().splitlines()]
    assert rows5
    for row in rows5:
        validate_efficacy_record(row)
        assert row['midtask_reinforcement'] and not row['right_censored']
    from scheduling import smoke_attention_wrappers
    wrappers = smoke_attention_wrappers(sadcher_source_root=a.sadcher_source_root)
    assert wrappers['passed'] is True
    result = dict(status='PASS', scope='functional smoke only; no completion-rate or convergence claim',
                  execution_policy=controller.execution_policy,
                  single_reason=single.reason, single_time=single.time, multi_reason=multi.reason,
                  multi_time=multi.time, schedule_calls=mission.schedule_calls, labels={'ch4':len(rows4),'ch5':len(rows5)},
                  exact_snapshot_repeated_rollout=True, valid_exclusive_physical_terminals=True,
                  checkpoint_sha256=file_sha256(checkpoint), attention_wrappers=wrappers)
    (a.out/'smoke.json').write_text(json.dumps(result,indent=2)+'\n', encoding='utf-8')
    print('SMOKE PASS '+json.dumps(result), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

