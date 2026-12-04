"""Summarize a completed common main-training point without new simulations."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import statistics

ROOT = Path('/root/autodl-tmp/usv_foundation_v12/results/v12/main_training_attempt003')
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
digest = lambda x: hashlib.sha256(json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def completed_rows(path):
    data = path.read_bytes()
    lines = data.splitlines()
    if not data.endswith(b'\n'):
        lines = lines[:-1]
    return [json.loads(line) for line in lines]


def summarize(step):
    if step not in range(500000, 1200001, 100000):
        raise ValueError('Use a registered common 100k milestone, from 500k through 1.2M')
    prior = ROOT / f'common_dev_{step - 100000}.json'
    previous = json.loads(prior.read_text())
    records = previous['records']
    assert records[-1]['step'] == step - 100000
    assert previous['protocol_sha256'] == sha(ROOT / 'protocol.json')
    item = {'step': step, 'policies': {}}
    controller, all_mean = [], []
    for kind in ('validation', 'averaged_validation', 'multi_validation'):
        selected, identities = [], []
        for seed in (41, 73, 109):
            path = ROOT / f'fusion_seed_{seed}/{kind}.jsonl'
            matches = [r for r in completed_rows(path) if r.get('step') == step]
            if len(matches) != 1:
                raise RuntimeError(f'Common point is not complete: {seed} {kind} {step}')
            row = matches[0]
            if kind != 'multi_validation':
                cases = row['records']
                assert len(cases) == row['episodes'] == 100
                safe = sum(r['reason'] == 'safe_success' for r in cases)
                collision = sum(r['reason'].endswith('collision') for r in cases)
                timeout = sum(r['reason'] == 'timeout' for r in cases)
                assert safe == row['successes'] and collision == row['collisions']
                assert timeout == row['timeouts'] and safe + collision + timeout == 100
                assert all(r['terminal'] and r['L_agi'] == 1 for r in cases)
                identities.append(sorted((r['n_usv'], r['scenario_seed'], r['scenario_sha256']) for r in cases))
                selected.append(dict(seed=seed, episodes=100, safe_successes=safe,
                    collisions=collision, timeouts=timeout, source=str(path), source_row_sha256=digest(row)))
                if kind == 'averaged_validation':
                    controller.append(dict(seed=seed,
                        episode_mean_lambda=statistics.mean(r['fusion_weight_mean'] for r in cases),
                        mean_episode_temporal_lambda_SD=statistics.mean(r['fusion_weight_temporal_std_mean'] for r in cases)))
                    all_mean.extend(cases)
            else:
                assert row['episodes'] == sum(row['terminal_counts'].values()) == 32
                selected.append(dict(seed=seed, **{k: row[k] for k in (
                    'episodes', 'safe_successes', 'collisions', 'confirmed_targets',
                    'constraint_violations', 'reinforcements', 'terminal_counts')},
                    source=str(path), source_row_sha256=digest(row)))
        if identities:
            assert identities[0] == identities[1] == identities[2]
        fields = ['episodes', 'safe_successes', 'collisions']
        if kind == 'multi_validation':
            fields += ['confirmed_targets', 'constraint_violations', 'reinforcements']
        totals = {k: sum(r[k] for r in selected) for k in fields}
        totals['timeouts'] = totals['episodes'] - totals['safe_successes'] - totals['collisions']
        item['policies'][kind] = dict(totals=totals, seeds=selected)
    high = []
    for m in (3, 4, 5, 6):
        rows = [r for r in all_mean if r['n_usv'] == m and r['difficulty'] == 'high']
        good = [r for r in rows if r['reason'] == 'safe_success']
        high.append(dict(m=m, episodes=len(rows), safe=len(good),
            collisions=sum(r['reason'].endswith('collision') for r in rows),
            successful_mean_time_s=statistics.mean(r['elapsed_s'] for r in good) if good else None))
    document = dict(schema='usv-common-development-milestones-v1',
        at_utc=datetime.now(timezone.utc).isoformat(), protocol_sha256=sha(ROOT / 'protocol.json'),
        preceding_summary_sha256=sha(prior), harness_sha256=sha(__file__), records=records + [item],
        controller_details=dict(step=step, weights=controller, high_difficulty=high),
        World_steps=0, optimizer_updates=0, formal_single_episodes=0, formal_multi_episodes=0,
        convergence_claim=False,
        interpretation='Same registered development populations at common training steps; retain all earlier points and deterioration. High-tier episodes across seeds share scenes. This summary executes no new physics and makes no formal acceptance claim.')
    out = ROOT / f'common_dev_{step}.json'
    with out.open('x') as f:
        json.dump(document, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(dict(step=step, totals={k: v['totals'] for k, v in item['policies'].items()},
        controller_details=document['controller_details'], summary_sha256=sha(out))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--step', type=int, required=True)
    summarize(parser.parse_args().step)
