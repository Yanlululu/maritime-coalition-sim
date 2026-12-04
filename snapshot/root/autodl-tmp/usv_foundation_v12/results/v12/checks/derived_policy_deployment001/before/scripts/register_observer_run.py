"""Attach a dated driver receipt to an existing, independently recorded run.

This never invents launch-time evidence: the request, predeclared protocol and
immutable run_origin must already exist in a real step-zero checkpoint. The
receipt explicitly states when it was attached and which prior bytes it binds.
It cannot select a policy, establish convergence, or authorize a release.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()


def read(path): return json.loads(Path(path).read_text(encoding='utf8'))
def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
        ensure_ascii=False, allow_nan=False).encode('utf8')).hexdigest()


def register(directory, protocol_path):
    from control.sac import read_checkpoint
    directory, protocol_path = Path(directory).resolve(), Path(protocol_path).resolve()
    protocol_root = protocol_path.parent
    if directory.parent != protocol_root:
        raise ValueError('Run and its predeclared observer protocol must share one root')
    if any((directory/name).exists() for name in ('provenance.json', 'requested_config.json')):
        raise FileExistsError('Existing origin/request receipts are immutable; no overwrite')
    protocol = read(protocol_path)
    if (protocol.get('schema') != 'usv-v12-main-mixed-mission-training-v1' or
        protocol.get('from_scratch') is not True or protocol.get('checkpoint_loaded') is not False):
        raise ValueError('This adapter requires the explicit from-scratch mixed-mission protocol')
    if sha(protocol_root/'harness.py') != protocol['harness_sha256']:
        raise ValueError('Registered observer harness changed')
    for relative, expected in protocol['files'].items():
        path = (protocol_root/relative).resolve()
        if not path.is_relative_to(protocol_root) or not path.is_file() or sha(path) != expected:
            raise ValueError('Predeclared source/config changed: '+relative)
    initial_path = directory/'initial.pt'
    saved = read_checkpoint(initial_path)
    origin, config = saved.get('run_origin', {}), read(directory/'config.json')
    if (saved.get('step') != 0 or saved['training'].get('updates') != 0 or
        origin.get('schema') != 'usv-training-origin-v1' or origin.get('experiment_role') != 'main' or
        config != origin.get('initial_settings') or config != saved.get('config') or
        saved.get('resume_chain') != []):
        raise ValueError('Missing actual step-zero, from-scratch immutable run origin')
    role, seed = origin['policy_mode'], origin['seed']
    if role != 'fusion' or seed not in protocol['seeds'] or directory.name != f'{role}_seed_{seed}':
        raise ValueError('Run identity differs from the predeclared independent seed')
    request_path = protocol_root/f'configs/{role}_seed_{seed}.json'
    request = read(request_path)
    if (request != origin.get('requested_config') or digest(request) != origin.get('requested_config_sha256') or
        request.get('observer_harness_sha256') != protocol['harness_sha256'] or
        request.get('steps') != protocol['world_steps_per_seed']):
        raise ValueError('Requested scientific settings do not match previously recorded origin')
    core = {path.relative_to(ROOT).as_posix(): sha(path)
            for folder in ('env', 'control', 'scheduling') for path in sorted((ROOT/folder).glob('*.py'))}
    if core != origin.get('core_source_sha256') or config.get('training_source_sha256') != core:
        raise ValueError('Current physical/control/event source differs from recorded training source')
    libraries = {split: sha(ROOT/f'data/benchmarks_v12/{split}/manifest.json') for split in ('train', 'dev', 'eval')}
    if libraries != origin.get('library_digests') or libraries != protocol['manifests']:
        raise ValueError('Frozen library manifest identity changed')
    created = datetime.fromisoformat(origin['created_at_utc'])
    if datetime.fromisoformat(protocol['created_at_utc']) >= created:
        raise ValueError('The claimed predeclared protocol is not earlier than the recorded origin')
    start = None
    with (directory/'train.jsonl').open(encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            if row.get('event') == 'start': start = row; break
    if (not start or start.get('step') != 0 or start.get('SAC_updates') != 0 or
        start.get('training_origin') != 'random_initialization' or start.get('run_origin_sha256') != digest(origin)):
        raise ValueError('Actual training journal does not corroborate the immutable origin')
    evidence = {'event': 'supplementary_receipt_from_preserved_origin', 'foundation_version': 'v1.2-foundation',
        'run_role': 'main', 'mode': role, 'seed': seed, 'source_sha256': core, 'library_digests': libraries,
        'requested_config_sha256': sha(request_path), 'started_at_unix': created.timestamp(),
        'recorded_at_utc': datetime.now(timezone.utc).isoformat(), 'not_claimed_written_at_launch': True,
        'origin_created_at_utc': origin['created_at_utc'], 'run_origin_sha256': digest(origin),
        'prior_evidence': {'initial_checkpoint_sha256': sha(initial_path), 'start_record_digest': digest(start),
            'predeclared_protocol_sha256': sha(protocol_path), 'predeclared_request_sha256': sha(request_path),
            'config_sha256': sha(directory/'config.json')},
        'registration_script_sha256': sha(__file__), 'establishes_convergence': False, 'authorizes_release': False}
    # Write exclusive files only after all checks. A request copy preserves the
    # exact pretraining bytes; it is not a reconstructed or reformatted request.
    with (directory/'requested_config.json').open('xb') as stream: stream.write(request_path.read_bytes())
    with (directory/'provenance.json').open('x', encoding='utf8') as stream:
        json.dump(evidence, stream, indent=2, allow_nan=False); stream.write('\n')
    return {'seed': seed, 'role': role, 'provenance_sha256': sha(directory/'provenance.json'),
            'run_origin_sha256': digest(origin), 'release_allowed': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(register(args.run, args.protocol)))
