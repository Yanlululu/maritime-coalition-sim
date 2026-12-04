"""Development-only, real physics capability/difficulty pilot; no eval reads."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ['OMP_NUM_THREADS'] = os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np
from control.guidance import fields
from env.scenarios import DEV_SEED_START, generate_scene
from env.world import World


def episode(job):
    size, index, options = job
    scene = generate_scene(size, 1, DEV_SEED_START + index, split='dev', difficulty=('low', 'medium', 'high')[index % 3])
    world = World(scene, options)
    start = perf_counter()
    while not world.done:
        world.step(fields(world)['boids'])
    return {'n_usv': size, 'index': index, 'tier': scene['design']['difficulty'],
            'geometry': scene['design']['geometry'], 'mode': scene['targets'][0]['mode'],
            'reason': world.reason, 'elapsed_s': world.time, 'wall_s': perf_counter() - start,
            'hold_resets': world.hold_resets.tolist(), 'safety': world.safety_filter.interventions}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--count', type=int, default=60)
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--workers', type=int, default=10)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--config', default='{}')
    p.add_argument('--agility', type=float, default=1.)
    p.add_argument('--boids-max-speed', type=float, default=2.2)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    options = json.loads(a.config)
    options.update(L_agi=a.agility, boids_max_speed=a.boids_max_speed)
    records = []
    with ProcessPoolExecutor(a.workers) as pool:
        for row in pool.map(episode, [(m, i, options) for m in range(3, 7) for i in range(a.start, a.start+a.count)]):
            records.append(row)
            with (a.out/'episodes.jsonl').open('a', encoding='utf-8') as f:
                f.write(json.dumps(row) + '\n')
    summary = []
    for size in range(3, 7):
        for tier in ['all', 'low', 'medium', 'high']:
            rows = [r for r in records if r['n_usv'] == size and (tier == 'all' or r['tier'] == tier)]
            wins = [r for r in rows if r['reason'] == 'safe_success']
            summary.append({'size': size, 'tier': tier, 'n': len(rows), 'safe': len(wins)/len(rows),
                            'collisions': sum(r['reason'].endswith('collision') for r in rows)/len(rows),
                            'time': float(np.mean([r['elapsed_s'] for r in wins])) if wins else None})
    (a.out/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
