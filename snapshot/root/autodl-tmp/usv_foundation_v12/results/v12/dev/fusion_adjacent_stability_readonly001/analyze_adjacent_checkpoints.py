"""Two prespecified adjacent dev checkpoint comparisons; logs only, no model loads."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import csv
import hashlib
import json
import math
import os
import statistics

ROOT = Path('/root/autodl-tmp/usv_foundation_v12')
OUT = ROOT / 'results/v12/dev/fusion_adjacent_stability_readonly001'
FIXED = [(41, 350000, 360000), (73, 360000, 370000)]
REASONS = ('safe_success', 'intra_collision', 'inter_collision', 'target_collision', 'timeout')
FIELDS = ('fusion_weight_mean', 'fusion_weight_temporal_std_mean', 'fusion_weight_sample_count')
PROGRESS = ('actor_loss', 'critic_loss', 'alpha', 'adapter_alpha', 'decision_entropy', 'adapter_entropy',
            'adapter_log_std', 'q_theta_gradient_mean', 'q_decision_gradient_norm',
            'adapter_gradient_norm', 'decision_gradient_norm', 'policy_theta_mean', 'deterministic_theta_mean')


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def capture(path):
    with path.open('rb') as stream:
        before = os.fstat(stream.fileno()); raw = stream.read(); after = os.fstat(stream.fileno())
    return raw, {'path': str(path), 'bytes_read': len(raw), 'sha256_of_read_bytes': digest(raw),
                 'changed_during_read': (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns),
                 'descriptor_stat_before': [before.st_ino, before.st_size, before.st_mtime_ns],
                 'descriptor_stat_after': [after.st_ino, after.st_size, after.st_mtime_ns]}


def parse_lines(raw):
    rows = []
    lines = raw.splitlines(keepends=True)
    for number, line in enumerate(lines, 1):
        if not line.strip(): continue
        try: value = json.loads(line)
        except ValueError:
            if number == len(lines) and not line.endswith(b'\n'): continue
            raise
        rows.append((number, line, value))
    return rows


def stats(values):
    values = [float(x) for x in values if isinstance(x, (int, float)) and math.isfinite(x)]
    return {'n': len(values), 'mean': statistics.mean(values) if values else None,
            'median': statistics.median(values) if values else None,
            'min': min(values) if values else None, 'max': max(values) if values else None}


def bucket(reason):
    return 'collision' if reason.endswith('collision') else reason


def hold_resets(record):
    value = record.get('hold_resets')
    return sum(value) if isinstance(value, list) and all(isinstance(x, int) for x in value) else None


def point(records):
    counts = Counter(record['reason'] for record in records)
    resets = [hold_resets(record) for record in records]
    return {'n': len(records), 'safe': counts['safe_success'],
            'collision': sum(counts[k] for k in REASONS if k.endswith('collision')), 'timeout': counts['timeout'],
            'reason_counts': {key: counts[key] for key in REASONS},
            'safe_time_s': stats(r['elapsed_s'] for r in records if r['reason'] == 'safe_success'),
            'collision_time_s': stats(r['elapsed_s'] for r in records if r['reason'].endswith('collision')),
            'lambda_episode_mean': stats(r.get('fusion_weight_mean') for r in records),
            'lambda_episode_temporal_std_mean': stats(r.get('fusion_weight_temporal_std_mean') for r in records),
            'hold_resets_total': sum(value for value in resets if value is not None),
            'episodes_with_hold_resets': sum(value is not None and value > 0 for value in resets),
            'missing_hold_reset_rows': sum(value is None for value in resets)}


def paired_summary(pairs):
    before, after = [a for a, _ in pairs], [b for _, b in pairs]
    lost = [(a, b) for a, b in pairs if a['reason'] == 'safe_success' and b['reason'] != 'safe_success']
    gained = [(a, b) for a, b in pairs if a['reason'] != 'safe_success' and b['reason'] == 'safe_success']
    common = [(a, b) for a, b in pairs if a['reason'] == b['reason'] == 'safe_success']
    exact = Counter((a['reason'], b['reason']) for a, b in pairs)
    coarse = Counter((bucket(a['reason']), bucket(b['reason'])) for a, b in pairs)
    deltas = {field: stats(b[field] - a[field] for a, b in pairs
                          if isinstance(a.get(field), (int, float)) and isinstance(b.get(field), (int, float))) for field in FIELDS}
    return {'before': point(before), 'after': point(after), 'safe_lost': len(lost), 'safe_gained': len(gained),
            'unchanged_exact_reason': sum(a['reason'] == b['reason'] for a, b in pairs),
            'transition_matrix': [{'before': a, 'after': b, 'n': n} for (a, b), n in sorted(exact.items())],
            'coarse_transitions': [{'before': a, 'after': b, 'n': n} for (a, b), n in sorted(coarse.items())],
            'paired_deltas': deltas, 'common_safe_n': len(common),
            'common_safe_elapsed_change_s': stats(b['elapsed_s'] - a['elapsed_s'] for a, b in common),
            'hold_reset_change': stats(hold_resets(b) - hold_resets(a) for a, b in pairs
                                       if hold_resets(a) is not None and hold_resets(b) is not None),
            'lost_unique_scene_seeds': sorted({a['scenario_seed'] for a, b in lost}),
            'lost_by_mode': dict(Counter(a.get('mode', 'MISSING') for a, b in lost)),
            'gained_unique_scene_seeds': sorted({a['scenario_seed'] for a, b in gained})}


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def main():
    if OUT.exists(): raise FileExistsError('Never overwrite previous evidence')
    retained, reports, case_rows, progress_rows = {}, [], [], []
    input_receipts = []
    for seed, first, last in FIXED:
        run = ROOT / f'results/v12/main_training_attempt002/fusion_seed_{seed}'
        raw, receipt = capture(run / 'validation.jsonl'); input_receipts.append(receipt)
        config_raw, config_receipt = capture(run / 'config.json'); input_receipts.append(config_receipt)
        config = json.loads(config_raw)
        assert config['seed'] == seed and config['policy_mode'] == 'fusion' and config['validation_episodes'] == 100
        retained[f'fusion_{seed}_config.json'] = config_raw
        parsed = parse_lines(raw)
        points = []
        selected_inputs = []
        for step in (first, last):
            matches = [(number, line, row) for number, line, row in parsed if row.get('event') == 'validation' and row.get('step') == step]
            if len(matches) != 1:
                raise ValueError(f'Exactly requested point seed{seed}@{step} is missing or duplicated; no substitution')
            number, line, row = matches[0]
            filename = f'fusion_{seed}_validation_{step}.jsonl'; retained[filename] = line
            selected_inputs.append({'file': filename, 'line_number': number, 'sha256': digest(line)})
            records = row['records']; assert len(records) == 100
            assert all(r['reason'] in REASONS and r['terminal'] is True for r in records)
            assert Counter(r['n_usv'] for r in records) == {3: 25, 4: 25, 5: 25, 6: 25}
            indexed = {(r['n_usv'], r['scenario_seed']): r for r in records}
            assert len(indexed) == 100
            assert point(records)['safe'] == row['successes'] and point(records)['collision'] == row['collisions']
            points.append(indexed)
        assert points[0].keys() == points[1].keys()
        pairs = [(points[0][key], points[1][key]) for key in sorted(points[0])]
        for a, b in pairs:
            for field in ('scenario_id', 'scenario_sha256', 'library_manifest_sha256', 'n_usv', 'n_targets', 'scenario_seed', 'L_agi'):
                assert a[field] == b[field], (seed, field, a.get('scenario_id'))
            if 'difficulty' in a or 'difficulty' in b: assert a.get('difficulty') == b.get('difficulty')
            item = {'training_seed': seed, 'before_step': first, 'after_step': last,
                    'n_usv': a['n_usv'], 'scenario_seed': a['scenario_seed'], 'scenario_id': a['scenario_id'],
                    'scenario_sha256': a['scenario_sha256'], 'difficulty': a.get('difficulty', 'MISSING'), 'mode': a.get('mode', 'MISSING'),
                    'before_reason': a['reason'], 'after_reason': b['reason'],
                    'before_elapsed_s': a['elapsed_s'], 'after_elapsed_s': b['elapsed_s'],
                    'before_hold_resets': hold_resets(a), 'after_hold_resets': hold_resets(b),
                    'before_policy_steps': a.get('policy_steps'), 'after_policy_steps': b.get('policy_steps')}
            for field in FIELDS:
                item['before_' + field], item['after_' + field] = a.get(field), b.get(field)
                item['delta_' + field] = b[field] - a[field] if isinstance(a.get(field), (int, float)) and isinstance(b.get(field), (int, float)) else None
            case_rows.append(item)
        report = {'training_seed': seed, 'before_step': first, 'after_step': last, 'input_lines': selected_inputs,
                  'overall': paired_summary(pairs), 'by_size': {}, 'by_difficulty': {}, 'by_size_difficulty': {}}
        difficulties = sorted({a.get('difficulty', 'MISSING') for a, b in pairs})
        for m in range(3, 7):
            report['by_size'][str(m)] = paired_summary([(a, b) for a, b in pairs if a['n_usv'] == m])
            for level in difficulties:
                report['by_size_difficulty'][f'{m}/{level}'] = paired_summary([(a, b) for a, b in pairs if a['n_usv'] == m and a.get('difficulty', 'MISSING') == level])
        for level in difficulties:
            report['by_difficulty'][level] = paired_summary([(a, b) for a, b in pairs if a.get('difficulty', 'MISSING') == level])
        categories = {'lost_safe': lambda a,b:a['reason']=='safe_success' and b['reason']!='safe_success',
                      'gained_safe': lambda a,b:a['reason']!='safe_success' and b['reason']=='safe_success',
                      'common_safe': lambda a,b:a['reason']==b['reason']=='safe_success',
                      'common_failure': lambda a,b:a['reason']!='safe_success' and b['reason']!='safe_success'}
        report['by_paired_outcome'] = {name: paired_summary([(a,b) for a,b in pairs if rule(a,b)]) for name,rule in categories.items()}
        report['collision_cases'] = [row for row in case_rows if row['training_seed'] == seed and ('collision' in row['before_reason'] or 'collision' in row['after_reason'])]
        report['missing_record_fields'] = {field: {'before':sum(a.get(field) is None for a,b in pairs), 'after':sum(b.get(field) is None for a,b in pairs)}
                                           for field in (*FIELDS, 'hold_resets', 'difficulty', 'fusion_weight_member_std')}
        raw, receipt = capture(run / 'train.jsonl'); input_receipts.append(receipt)
        selected = [(n,line,row) for n,line,row in parse_lines(raw)
                    if row.get('event') == 'progress' and first <= row.get('step', -1) <= last]
        assert [row['step'] for _,_,row in selected] == list(range(first,last+1,1000))
        filename=f'fusion_{seed}_progress_{first}_{last}.jsonl'; retained[filename]=b''.join(line for _,line,_ in selected)
        report['progress_source']={'file':filename,'sha256':digest(retained[filename]),'line_numbers':[n for n,_,_ in selected]}
        progress = [row for _,_,row in selected]
        report['progress'] = {}
        for metric in PROGRESS:
            values = [row.get(metric) for row in progress]
            valid = [value for value in values if isinstance(value,(int,float)) and math.isfinite(value)]
            report['progress'][metric]={'start':values[0],'end':values[-1],'delta_end_minus_start':values[-1]-values[0] if all(isinstance(v,(int,float)) for v in (values[0],values[-1])) else None,
                                        'logged_point_statistics':stats(values),'missing_or_nonfinite':len(values)-len(valid)}
        progress_rows.extend({'training_seed':seed,'step':row['step'],**{key:row.get(key) for key in PROGRESS}} for row in progress)
        reports.append(report)
    OUT.mkdir(); (OUT/'inputs').mkdir()
    for filename,raw in retained.items(): (OUT/'inputs'/filename).write_bytes(raw)
    source=globals().get('_ANALYSIS_SOURCE') or Path(__file__).read_bytes()
    (OUT/'analyze_adjacent_checkpoints.py').write_bytes(source)
    result={'schema':'readonly-adjacent-fusion-checkpoints-v1','created_at_utc':datetime.now(timezone.utc).isoformat(),
            'scope':'two prespecified development checkpoint pairs; no rollout, model/replay load, eval or holdout access',
            'script_sha256':digest(source),'input_log_reads':input_receipts,'comparisons':reports,
            'limitations':['paired units are (fleet size,scene_seed), with repeated target seeds across sizes; not three independent training seeds',
                           'lambda mean is per-episode vessel-time mean; genuine temporal metric is mean over per-member within-episode temporal standard deviations, not pooled fusion_weight_std',
                           'episode durations and visited states differ, so lambda/temporal-std changes are not causal effects',
                           'progress metrics are the most recently logged update every1000 world steps, not means over all updates or a fixed diagnostic batch',
                           'raw lambda time series, per-collision vessel identities/geometry and maximum hold/duration are not in these records; not inferred']}
    save_json(OUT/'summary.json',result)
    for name,rows in [('paired_cases.csv',case_rows),('progress_points.csv',progress_rows)]:
        with (OUT/name).open('w',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['# 固定相邻融合检查点：dev只读描述','',
           '|训练种子|检查点|安全/碰撞/超时 前→后|丢失/新增安全案例|终局类别不变|',
           '|---|---|---|---|---|']
    for r in reports:
        a,b=r['overall']['before'],r['overall']['after'];o=r['overall']
        lines.append(f"|{r['training_seed']}|{r['before_step']}→{r['after_step']}|{a['safe']}/{a['collision']}/{a['timeout']} → {b['safe']}/{b['collision']}/{b['timeout']}|{o['safe_lost']}/{o['safe_gained']}|{o['unchanged_exact_reason']}/100|")
    lines += ['', '全部200条配对行见paired_cases.csv；逐规模、难度、交叉格、碰撞时间/类型、hold重置、λ与日志梯度见summary.json。原始验证行与11点progress输入独立保留在inputs，并记录SHA。', '', *['- '+text for text in result['limitations']]]
    (OUT/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    save_json(OUT/'checksums.json',{'files':{str(path.relative_to(OUT)):digest(path.read_bytes()) for path in OUT.rglob('*') if path.is_file()}})
    print(json.dumps({'out':str(OUT),'script_sha256':digest(source),'comparisons':[
        {'seed':r['training_seed'],'steps':[r['before_step'],r['after_step']],
         'before':r['overall']['before'],'after':r['overall']['after'],
         'lost':r['overall']['safe_lost'],'gained':r['overall']['safe_gained'],
         'unchanged_exact_reason':r['overall']['unchanged_exact_reason']} for r in reports]},ensure_ascii=False))


if __name__=='__main__': main()
