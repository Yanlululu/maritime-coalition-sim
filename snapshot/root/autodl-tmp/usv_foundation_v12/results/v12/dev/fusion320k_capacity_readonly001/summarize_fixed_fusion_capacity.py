"""Summarize two prespecified dev validation records; never load a model."""
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
import argparse
import csv
import hashlib
import io
import json
import math
import os
import statistics

ROOT = Path('/root/autodl-tmp/usv_foundation_v12')
FIXED = [(73, 320000), (41, 310000)]
REASONS = {'safe_success', 'intra_collision', 'inter_collision', 'target_collision', 'timeout'}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def capture(path):
    with path.open('rb') as stream:
        before = os.fstat(stream.fileno())
        raw = stream.read()
        after = os.fstat(stream.fileno())
    return raw, {'path': str(path), 'read_sha256': digest(raw), 'read_bytes': len(raw),
                 'descriptor_stat_before': [before.st_ino, before.st_size, before.st_mtime_ns],
                 'descriptor_stat_after': [after.st_ino, after.st_size, after.st_mtime_ns],
                 'changed_during_read': (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)}


def statistics_for(records):
    counts = Counter(row['reason'] for row in records)
    times = [float(row['elapsed_s']) for row in records if row['reason'] == 'safe_success']
    n = len(records)
    success = counts['safe_success']
    collisions = sum(counts[key] for key in REASONS if key.endswith('collision'))
    timeout = counts['timeout']
    assert success+collisions+timeout == n
    return dict(n=n, safe=success, collision=collisions, timeout=timeout,
                safe_percent=100*success/n if n else None,
                collision_percent=100*collisions/n if n else None,
                success_time_mean_s=statistics.mean(times) if times else None,
                success_time_median_s=statistics.median(times) if times else None,
                reason_counts={key: counts[key] for key in sorted(REASONS)})


def compare_three_five(records, subset):
    selected = [row for row in records if subset == 'all' or row['difficulty'] == 'high']
    groups = {m: {row['scenario_seed']: row for row in selected if row['n_usv'] == m} for m in (3, 5)}
    if groups[3].keys() != groups[5].keys():
        raise ValueError('3/5 comparison does not have the same declared case seeds')
    if any(groups[3][seed]['difficulty'] != groups[5][seed]['difficulty'] for seed in groups[3]):
        raise ValueError('Same-case difficulty labels differ between sizes')
    paired = [(groups[3][seed], groups[5][seed]) for seed in sorted(groups[3])]
    common = [(a, b) for a, b in paired if a['reason'] == b['reason'] == 'safe_success']
    stats = {m: statistics_for(list(groups[m].values())) for m in (3, 5)}
    return dict(subset=subset, paired_cases=len(paired),
                safe_change_percentage_points=stats[5]['safe_percent']-stats[3]['safe_percent'],
                collision_change_percentage_points=stats[5]['collision_percent']-stats[3]['collision_percent'],
                gains_3_failure_5_success=sum(a['reason'] != 'safe_success' and b['reason'] == 'safe_success' for a,b in paired),
                losses_3_success_5_failure=sum(a['reason'] == 'safe_success' and b['reason'] != 'safe_success' for a,b in paired),
                common_safe_cases=len(common),
                common_safe_mean_time_3_s=statistics.mean(a['elapsed_s'] for a,b in common) if common else None,
                common_safe_mean_time_5_s=statistics.mean(b['elapsed_s'] for a,b in common) if common else None,
                common_safe_mean_time_change_5_minus_3_s=statistics.mean(b['elapsed_s']-a['elapsed_s'] for a,b in common) if common else None,
                scope='single fixed checkpoint, descriptive paired dev comparison; no formal eval or multi-seed inference')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'results/v12/dev/fusion320k_capacity_readonly001')
    out = parser.parse_args().out.resolve()
    if not out.is_relative_to((ROOT/'results/v12/dev').resolve()) or out.exists():
        raise FileExistsError('Use a new directory within results/v12/dev; never overwrite prior evidence')
    retained, tables, comparisons, runs = {}, [], [], []
    for seed, step in FIXED:
        label = f'fusion_seed_{seed}_step_{step}'
        run = ROOT/f'results/v12/main_training_attempt002/fusion_seed_{seed}'
        raw, metadata = capture(run/'validation.jsonl')
        config_raw, config_meta = capture(run/'config.json')
        config = json.loads(config_raw)
        if config['seed'] != seed or config['policy_mode'] != 'fusion' or config['validation_episodes'] != 100:
            raise ValueError('Source run identity differs from the requested fixed fusion checkpoint')
        matches = []
        for number, line in enumerate(raw.splitlines(keepends=True), 1):
            try:
                row = json.loads(line)
            except ValueError:
                continue  # a concurrently appended trailing line is not selected
            if row.get('event') == 'validation' and row.get('step') == step:
                matches.append((number, line, row))
        if len(matches) != 1:
            runs.append(dict(label=label, seed=seed, step=step,
                             status='MISSING' if not matches else 'AMBIGUOUS_DUPLICATE_POINT',
                             exact_matches=len(matches), source_log=metadata))
            continue  # no substitution by the latest or best step
        number, line, document = matches[0]
        if document.get('policy_mode') != 'fusion' or document.get('split') != 'validation':
            raise ValueError('Requested record is not a fusion development validation')
        records = document['records']
        if len(records) != 100 or Counter(r['n_usv'] for r in records) != {3:25, 4:25, 5:25, 6:25}:
            raise ValueError('Expected all 100 records, exactly 25 at each size')
        if len({(r['n_usv'], r['scenario_seed']) for r in records}) != 100:
            raise ValueError('Duplicate scenario within a size')
        fallback = []
        for record in records:
            if (record['reason'] not in REASONS or record.get('terminal') is not True or
                    record['n_targets'] != 1 or record['step'] != step or record['L_agi'] != 1. or
                    not math.isfinite(record['elapsed_s']) or record['elapsed_s'] <= 0):
                raise ValueError('Unexpected or nonterminal physical validation record')
            if record.get('difficulty') not in {'low','medium','high'}:
                dev = Path(config['dev_library']).resolve()
                if dev != (ROOT/'data/benchmarks_v12/dev').resolve():
                    raise ValueError('Difficulty fallback must use the exact frozen dev source')
                case = (dev/record['scenario_path']).resolve()
                if not case.is_relative_to(dev):
                    raise ValueError('Scenario path escapes the dev library')
                source, source_metadata = capture(case)
                if digest(source) != record['scenario_sha256']:
                    raise ValueError('Difficulty fallback scenario SHA mismatch')
                scene = json.loads(source)
                if (scene['split'] != 'dev' or scene['seed'] != record['scenario_seed'] or
                        scene['n_usv'] != record['n_usv'] or scene['design']['difficulty'] not in {'low','medium','high'}):
                    raise ValueError('Difficulty fallback source identity mismatch')
                record['difficulty'] = scene['design']['difficulty']
                fallback.append(source_metadata)
        aggregate = statistics_for(records)
        if (aggregate['safe'] != document['successes'] or aggregate['collision'] != document['collisions'] or
                aggregate['timeout'] != document['timeouts'] or document['episodes'] != 100):
            raise ValueError('Original validation summary and raw categorical counts disagree')
        retained[f'{label}.validation.jsonl'] = line
        retained[f'{label}.config.json'] = config_raw
        runs.append(dict(label=label, seed=seed, step=step, status='READ', source_log=metadata,
            source_config=config_meta, selected_line_number=number, selected_line_sha256=digest(line),
            records=100, difficulty_source='original explicit record fields' if not fallback else 'SHA-verified dev fallback',
            difficulty_fallback_inputs=fallback, aggregate=aggregate))
        for subset in ('all','high'):
            selected = records if subset == 'all' else [r for r in records if r['difficulty']=='high']
            for size in (3,4,5,6):
                tables.append(dict(checkpoint=label, seed=seed, step=step, subset=subset, size=size,
                                   **statistics_for([r for r in selected if r['n_usv']==size])))
            comparisons.append(dict(checkpoint=label, **compare_three_five(records, subset)))
    source = globals().get('_CAPTURED_SOURCE')
    if source is None:
        source = Path(__file__).read_bytes()
    result = dict(schema='fixed-fusion-capacity-development-readonly-v1',
                  observed_at_utc=datetime.now(timezone.utc).isoformat(), fixed_requests=FIXED,
                  status='COMPLETE' if all(r['status']=='READ' for r in runs) else 'INCOMPLETE',
                  no_model_or_replay_loaded=True, no_new_rollouts=True, eval_or_holdout_read=False,
                  no_checkpoint_selection=True, no_three_seed_claim=True,
                  script_sha256=digest(source), source_runs=runs, table=tables, comparisons_3_to_5=comparisons,
                  timing_note='Per-cell success times condition on that cell succeeding. Paired times use only common-safe cases and report their n.',
                  checkpoint_identity='recorded fixed validation step; no weight file loaded or hashed')
    text = ['# Fixed fusion development capacity diagnostic', '',
            'Existing validation records only. Not formal eval, not a three-seed conclusion. All terminal outcomes retained.', '',
            '|Checkpoint|Subset|m|n|Safe|Collision|Timeout|Success mean (s)|Success median (s)|',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    fmt = lambda value: '—' if value is None else f'{value:.3f}'
    for row in tables:
        text.append(f"|{row['seed']}@{row['step']}|{row['subset']}|{row['size']}|{row['n']}|{row['safe']}|{row['collision']}|{row['timeout']}|{fmt(row['success_time_mean_s'])}|{fmt(row['success_time_median_s'])}|")
    text += ['', '## Within-checkpoint 3→5 comparisons', '',
             '|Checkpoint|Subset|Paired n|Safe Δ (pp)|Collision Δ (pp)|Gains / losses|Common-safe n|Common-safe mean time Δ5−3 (s)|',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for row in comparisons:
        text.append(f"|{row['checkpoint']}|{row['subset']}|{row['paired_cases']}|{row['safe_change_percentage_points']:.1f}|{row['collision_change_percentage_points']:.1f}|{row['gains_3_failure_5_success']} / {row['losses_3_success_5_failure']}|{row['common_safe_cases']}|{fmt(row['common_safe_mean_time_change_5_minus_3_s'])}|")
    for row in runs:
        if row['status'] != 'READ':
            text += ['', f"Requested point {row['label']}: {row['status']} (no replacement point used)."]
    text += ['', result['timing_note'], 'High tier comes from explicit difficulty labels; missing labels require a verified dev source SHA, never seed-number inference.',
             'Input selected lines are retained byte-for-byte with their SHA256. Full live-log hashes describe the captured read, which may differ after later appends.']
    out.mkdir(parents=True, exist_ok=False)
    (out/'inputs').mkdir()
    for name, data in retained.items():
        (out/'inputs'/name).write_bytes(data)
    (out/'summarize_fixed_fusion_capacity.py').write_bytes(source)
    (out/'summary.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    (out/'capacity.md').write_text('\n'.join(text)+'\n')
    columns = [key for key in tables[0] if key != 'reason_counts'] if tables else ['checkpoint','subset','size','n']
    with (out/'capacity.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(tables)
    checksums = {p.relative_to(out).as_posix():digest(p.read_bytes()) for p in sorted(out.rglob('*')) if p.is_file()}
    (out/'checksums.json').write_text(json.dumps(checksums,indent=2)+'\n')
    print(json.dumps({'out':str(out), 'status':result['status'], 'table':tables,
                      'comparisons_3_to_5':comparisons, 'source_runs':[{k:r.get(k) for k in
                       ('label','status','selected_line_sha256','difficulty_source')} for r in runs]},indent=2))


if __name__ == '__main__':
    main()
