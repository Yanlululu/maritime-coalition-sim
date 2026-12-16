"""Run in the extracted evidence package. Requires only the standard library."""
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path


folder = Path(__file__).resolve().parent / 'v1.2'
outcomes = ('safe_success', 'intra_collision', 'inter_collision', 'target_collision', 'timeout')
group = ('attempt', 'kind', 'method', 'training_seed', 'world_step', 'policy', 'scale')
counts = defaultdict(Counter)
scene_sets = defaultdict(set)
observed = set()
primary_multi = {}
with gzip.open(folder / 'v12_development_episodes.csv.gz', 'rt', encoding='utf8', newline='') as source:
    for row in csv.DictReader(source):
        key = tuple(row[f] for f in group)
        episode = (*key, row['scene_sha256'])
        if episode in observed or row['terminal_reason'] not in outcomes:
            raise ValueError('Duplicate primary episode or unknown outcome')
        observed.add(episode)
        scene_sets[row['kind']].add(row['scene_sha256'])
        counts[key][row['terminal_reason']] += 1
        if row['kind'] == 'multi':
            primary_multi[row['source_file']] = (row['scene_sha256'],row['terminal_reason'],float(row['elapsed_s']))
with (folder / 'v12_development_groups.csv').open(encoding='utf-8-sig', newline='') as source:
    matched = set()
    for row in csv.DictReader(source):
        key = tuple(row[f] for f in group)
        result = counts[key]
        if key in matched or sum(result.values()) != int(row['episodes']) or any(result[k] != int(row[k]) for k in outcomes):
            raise ValueError(f'Incorrect saved group {key}')
        matched.add(key)
    if set(counts) != matched:
        raise ValueError('Incomplete primary group table')
with gzip.open(folder / 'v12_indexed_episode_outcomes.csv.gz', 'rt', encoding='utf8', newline='') as source:
    indexed = {}
    for row in csv.DictReader(source):
        if row['source_file'] in indexed:
            raise ValueError('Duplicate indexed source path')
        indexed[row['source_file']] = (row['scene_sha256'],row['terminal_reason'],float(row['elapsed_s']))
    if any(indexed.get(k) != v for k,v in primary_multi.items()):
        raise ValueError('Mismatch between main multi-target entries and original record index')
summary = json.loads((folder / 'verification.json').read_bytes())
kind_counts = Counter()
for key,v in counts.items():
    kind_counts[key[1]] += sum(v.values())
if dict(kind_counts) != summary['primary_development_rows']:
    raise ValueError('Primary totals do not match.')
print(json.dumps(dict(primary_rows=dict(kind_counts), unique_scenes={k: len(v) for k,v in scene_sets.items()},
                      original_episode_files=len(indexed), overlapping_main_multi=len(primary_multi),
                      formal_evaluation=summary['formal_evaluation']),indent=2))
