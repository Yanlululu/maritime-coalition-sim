"""Execute the small real-physics foundation path; no performance claims."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path)
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    import numpy as np
    import torch
    torch.set_num_threads(1)
    from env import World
    from env.scenarios import generate_scene
    from control.controller import FusionController
    from control.rollout import RolloutCost
    from scheduling import GenericALNS, run_mission
    from data.records import snapshot_hash, validate_cost_record, validate_efficacy_record
    if a.checkpoint is None:
        from control.train import train
        train(dict(seed=222, steps=32, device='cpu', threads=1, worlds=1, workers=1,
                   batch_size=16, capacity=256, warmup=8, update_every=4,
                   imitation_steps=16, imitation_updates=2, validation_every=0,
                   checkpoint_every=0, save_replay=False, log_every=16), a.out/'microtrain')
        checkpoint = a.out/'microtrain/lower.pt'
    else:
        checkpoint = a.checkpoint
    controller = FusionController(checkpoint, baseline='ARBoids')
    single = World(generate_scene(3, 1, 33331, 'validation', 'low'))
    initial = single.save_state(); before = snapshot_hash(initial)
    scorer = RolloutCost(single, controller)
    pi = single.coalition_configs[0]['pi']
    first = scorer.rollout_cost(initial, pi, [.15]*3, .55)
    second = scorer.rollout_cost(initial, pi, [.15]*3, .55)
    assert first['J'] == second['J'] and np.array_equal(first['final_state'], second['final_state'])
    assert before == snapshot_hash(single.save_state())
    while not single.done:
        single.step(controller.act(single))
    assert single.reason == 'safe_success' and single.time > single.T_hold
    multi = World(generate_scene(6, 3, 33336, 'validation', 'low'))
    mission = run_mission(multi, controller, GenericALNS(iterations=4, seed=222))
    assert multi.reason == 'safe_success' and not mission.constraint_violations
    commands = [
        [sys.executable, '-X', 'utf8', 'scripts/collect_ch4_rollout_data.py', '--out', str(a.out/'ch4'),
         '--checkpoint', str(checkpoint), '--states', '1', '--pi-count', '1', '--lambda-grid', '0', '1',
         '--random-lambda-vectors', '0', '--horizon', '.4', '--warmup-times', '0', '--workers', '1'],
        [sys.executable, '-X', 'utf8', 'scripts/collect_ch5_efficacy_data.py', '--out', str(a.out/'ch5'),
         '--checkpoint', str(checkpoint), '--states', '1', '--horizon', '.4', '--max-warmup', '0',
         '--hold-phases', '0', '--warmup-times', '0', '--workers', '1']]
    for command in commands:
        subprocess.run(command, cwd=ROOT, check=True)
    labels = {}
    for chapter, validator in (('ch4', validate_cost_record), ('ch5', validate_efficacy_record)):
        rows = [json.loads(line) for line in (a.out/chapter/'dataset.jsonl').read_text().splitlines()]
        assert rows
        for row in rows: validator(row)
        labels[chapter] = len(rows)
    result = dict(status='PASS', scope='functional smoke, not convergence or benchmark evidence',
                  single_reason=single.reason, single_time=single.time, multi_reason=multi.reason,
                  multi_time=multi.time, schedule_calls=mission.schedule_calls, labels=labels,
                  exact_snapshot_repeated_rollout=True,
                  checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    (a.out/'smoke.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
    print('SMOKE PASS '+json.dumps(result), flush=True)


if __name__ == '__main__': main()
