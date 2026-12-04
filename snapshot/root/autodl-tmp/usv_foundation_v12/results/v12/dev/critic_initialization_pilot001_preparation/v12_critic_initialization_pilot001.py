"""Private critic-initialization diagnostic. No action is performed on import.

This file is a LOCAL PREPARATION. `static` uses only stdlib source parsing.
The separately authorized remote commands are prepare, check, launch, compare.
No checkpoint is loaded, no resume path exists, and the main source is read-only.
Resource/provenance checks reuse the previous curriculum/angular pilot design.
"""
from __future__ import annotations

import argparse
import ast
import copy
from datetime import datetime, timezone
import difflib
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/root/autodl-tmp/usv_foundation_v12')
NAME = 'critic_initialization_pilot001'
PILOT = ROOT / 'results/v12/dev' / NAME
REFERENCE = ROOT / 'results/v12/main_training_attempt002/sac_seed_41'
PREDECESSOR = ROOT / 'results/v12/dev/fusion_actor_lr_stability_diagnostic001'
CPUS = {197, 199}
STEPS = list(range(20000, 200001, 20000))
ADMIN = dict(experiment_role='pilot', steps=200000, validation_every=20000,
             checkpoint_every=20000, early_stop_plateau=False)
OLD_INIT = ('def _initialize(module: nn.Module) -> None:\n'
            '    if isinstance(module, nn.Linear):\n'
            '        nn.init.orthogonal_(module.weight, gain=0.1)\n'
            '        nn.init.zeros_(module.bias)')
NEW_INIT = ('def _initialize(module: nn.Module, *, gain: float = 0.1) -> None:\n'
            '    if isinstance(module, nn.Linear):\n'
            '        nn.init.orthogonal_(module.weight, gain=gain)\n'
            '        nn.init.zeros_(module.bias)')
NEW_CRITIC_APPLY = 'self.apply(lambda module: _initialize(module, gain=1.0))'
REASONS = {'safe_success', 'intra_collision', 'inter_collision', 'target_collision', 'timeout'}


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def digest_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def write_json(path, value):
    with Path(path).open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def core_hashes(root):
    return {p.relative_to(root).as_posix(): sha(p) for package in ('env', 'control')
            for p in sorted((root / package).glob('*.py'))}


def patched_source(raw):
    """Change one initialization pass, never add a second random initialization."""
    newline = '\r\n' if b'\r\n' in raw else '\n'
    source = raw.decode('utf8').replace('\r\n', '\n')
    if source.count(OLD_INIT) != 1:
        raise ValueError('Original initializer does not match the frozen source')
    start, end = source.index('class ActionValue('), source.index('class TwinCritic(')
    block = source[start:end]
    if block.count('self.apply(_initialize)') != 1:
        raise ValueError('Expected exactly one ActionValue initialization pass')
    changed = source[:start] + block.replace('self.apply(_initialize)', NEW_CRITIC_APPLY) + source[end:]
    changed = changed.replace(OLD_INIT, NEW_INIT)
    recovered = changed.replace(NEW_INIT, OLD_INIT).replace(NEW_CRITIC_APPLY, 'self.apply(_initialize)')
    if recovered != source:
        raise AssertionError('Patch modifies more than the declared critic gain')
    return changed.replace('\n', newline).encode('utf8')


def static_review(source_root, draft):
    """No torch import/model construction/physical step. Exact AST and shape audit."""
    original = (source_root / 'control/sac.py').read_bytes()
    changed = patched_source(original)
    before, after = ast.parse(original), ast.parse(changed)
    classes = lambda tree: {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    a, b = classes(before), classes(after)
    for name in ('MeanObservationEmbedding', 'LowerPolicy', 'TwinCritic', 'SharedSAC'):
        if ast.dump(a[name]) != ast.dump(b[name]):
            raise AssertionError('Actor/topology/optimizer code changed: ' + name)
    linear_calls = lambda node: [ast.dump(x) for x in ast.walk(node) if isinstance(x, ast.Call)
                                and isinstance(x.func, ast.Attribute) and x.func.attr == 'Linear']
    for name in ('MeanObservationEmbedding', 'LowerPolicy', 'ActionValue'):
        if linear_calls(a[name]) != linear_calls(b[name]):
            raise AssertionError('Layer construction or order changed')
    width = next(ast.literal_eval(node.value) for node in before.body if isinstance(node, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == 'WIDTH' for t in node.targets))
    if width != 512:
        raise ValueError('Expected original full-width 512 network, not an abbreviated model')
    shapes = {'observation.ego': [19, width // 2], 'observation.context': [8, width // 2],
              'observation.neighbor': [7, width // 4], 'joint_action': [2, width // 4],
              'hidden1': [width * 3 // 2, width], 'hidden2': [width, width], 'value': [width, 1]}
    obs_source = (source_root / 'control/observations.py').read_text(encoding='utf8')
    if 'ObservationSpec(PURE_SAC_SCHEMA, "sac", 19, 8,' not in obs_source:
        raise ValueError('Pure-observation contract changed; do not silently reuse shape arithmetic')
    count = sum((inputs + 1) * outputs for inputs, outputs in shapes.values())
    if len(linear_calls(a['ActionValue'])) != 4 or len(linear_calls(a['MeanObservationEmbedding'])) != 3:
        raise AssertionError('Expected seven Linear layers per Q branch')
    if count != 665729:
        raise AssertionError('Unexpected pure critic parameter count')
    if sum(step >= 4000 and step % 2 == 0 for step in range(1, 200001)) != 98001:
        raise AssertionError('Update-budget arithmetic changed')
    return dict(passed=True, scope='static source/AST/declared shape analysis only',
                critic_linear_layers=14, critic_parameters=2 * count, per_branch_shapes=shapes,
                expected_training_world_steps=200000, expected_rl_updates=98001,
                actor_source_identical=True, all_bias_initializers_identical=True,
                same_layer_construction_and_order=True,
                rng_path='Same 14 critic orthogonal_ calls in the same apply traversal; only scalar gain differs; no post-construction reinitialization. Dynamic RNG equality remains pending.',
                original_sac_sha256=digest_bytes(original), private_sac_sha256=digest_bytes(changed),
                harness_sha256=sha(__file__), protocol_draft_sha256=sha(draft),
                torch_imported=False, model_constructed=False, checkpoint_loaded=False,
                world_steps=0, optimizer_updates=0)


def case_key(record):
    return (int(record['n_usv']), int(record['n_targets']), int(record['scenario_seed']))


def outcome_counts(row):
    records = row['records']
    if len(records) != 100 or len({case_key(x) for x in records}) != 100:
        raise ValueError('Expected the complete 100-case validation, without duplicate cases')
    if (any(int(x['n_targets']) != 1 for x in records)
            or {size: sum(int(x['n_usv']) == size for x in records) for size in (3, 4, 5, 6)} != {3: 25, 4: 25, 5: 25, 6: 25}):
        raise ValueError('Expected original 25-per-size single-target dev validation')
    if any(x['reason'] not in REASONS or x.get('terminal') is not True for x in records):
        raise ValueError('Validation contains an unobserved/noncanonical terminal')
    safe = [x for x in records if x['reason'] == 'safe_success']
    counts = dict(safe=len(safe), collisions=sum(x['reason'].endswith('collision') for x in records),
                  timeouts=sum(x['reason'] == 'timeout' for x in records),
                  safe_target_scene_seeds=sorted({int(x['scenario_seed']) for x in safe}))
    if counts['safe'] + counts['collisions'] + counts['timeouts'] != 100:
        raise AssertionError('Outcome categories do not exhaust the frozen 100 cases')
    return counts


def selected_validations(path):
    found = {}
    with Path(path).open('rb') as stream:
        for raw in stream:
            row = json.loads(raw)
            step = row.get('step')
            if row.get('event') == 'validation' and step in STEPS:
                if step in found:
                    raise ValueError('Duplicate requested validation point; root must resolve provenance')
                outcome_counts(row)
                found[step] = (raw, row)
    if set(found) != set(STEPS):
        raise ValueError('Missing exact planned points; no best/neighboring-step substitution')
    return found


def prepare(draft):
    if PILOT.exists():
        raise FileExistsError('Preserve the existing attempt; no overwrite or resume')
    config_path, provenance_path = REFERENCE / 'requested_config.json', REFERENCE / 'provenance.json'
    resource_path = REFERENCE.parent / 'resource_protocol.json'
    reference, provenance, resources = map(read_json, (config_path, provenance_path, resource_path))
    before = core_hashes(ROOT)
    expected_core = {key: value for key, value in provenance['source_sha256'].items()
                     if key.startswith(('env/', 'control/'))}
    if before != resources['source_sha256'] or before != expected_core or sha(config_path) != provenance['requested_config_sha256']:
        raise ValueError('Source/config does not match immutable main attempt002 provenance')
    expected = dict(seed=41, policy_mode='sac', experiment_role='main', device='cpu', workers=2, worlds=2,
                    threads=2, capacity=200000, batch_size=256, curriculum_steps=80000,
                    agility_start=.4, agility_end=1., agility_jitter=.03, warmup=4000,
                    update_every=2, updates_per_step=1, validation_episodes=100, validation_workers=2,
                    imitation_steps=0, imitation_updates=0, validate_initial=True, learning_rate=.0003,
                    actor_learning_rate=.0001, initial_log_std=-.5, trim_action=-1/3, initial_alpha=.1, gamma=.995)
    if any(reference.get(key) != value for key, value in expected.items()):
        raise ValueError('Reference settings differ from the registered pure SAC comparison')
    if (reference.get('steps', 0) < 200000 or reference.get('bc_updates', 0) or reference.get('horizon') is not None
            or reference.get('validation_horizon') is not None or reference.get('world_config')):
        raise ValueError('Insufficient reference budget, BC or physical/deadline override')
    config = copy.deepcopy(reference)
    config.update(ADMIN)
    changes = {key: {'reference': reference.get(key), 'pilot': value}
               for key, value in config.items() if value != reference.get(key)}
    if set(changes) != set(ADMIN):
        raise ValueError('Unexpected administrative configuration difference')
    libraries = {}
    for split in ('train', 'dev'):
        path = Path(config[f'{split}_library']).resolve()
        if path != ROOT / 'data/benchmarks_v12' / split:
            raise ValueError('Only the original frozen train/dev libraries are allowed')
        manifest = read_json(path / 'manifest.json')
        if (manifest['split'] != split or not manifest.get('frozen_at_utc')
                or sha(path / 'manifest.json') != provenance['library_digests'][split]):
            raise ValueError('Frozen library identity drift')
        libraries[split] = dict(path=str(path), manifest_sha256=sha(path / 'manifest.json'))
    review = static_review(ROOT, draft)
    selected = selected_validations(REFERENCE / 'validation.jsonl')
    initial = read_json(REFERENCE / 'initial_validation.json')
    outcome_counts(initial)
    keys = sorted(case_key(row) for row in initial['records'])
    if any(sorted(case_key(row) for row in item[1]['records']) != keys for item in selected.values()):
        raise ValueError('Main reference validation case identities change across selected points')
    files = [p for package in ('env', 'control', 'scheduling', 'data', 'scripts')
             for p in sorted((ROOT / package).glob('*.py'))]
    files += [ROOT / name for name in ('pyproject.toml', 'requirements.txt', 'LICENSE', 'NOTICE') if (ROOT / name).is_file()]
    copied = {}
    for source in files:
        if source.is_symlink() or ROOT.resolve() not in source.resolve().parents:
            raise ValueError('Source symlink/path escape')
        copied[source.relative_to(ROOT).as_posix()] = sha(source)
    PILOT.mkdir(parents=True, exist_ok=False)
    for name, digest in copied.items():
        raw = (ROOT / name).read_bytes()
        if digest_bytes(raw) != digest:
            raise ValueError('Source changed while copying')
        for folder in ('reference_code', 'code'):
            target = PILOT / folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
    original = (ROOT / 'control/sac.py').read_bytes()
    changed = patched_source(original)
    (PILOT / 'code/control/sac.py').write_bytes(changed)
    snapshot = {name: sha(PILOT / 'code' / name) for name in copied}
    if [name for name in copied if copied[name] != snapshot[name]] != ['control/sac.py'] or core_hashes(ROOT) != before:
        raise ValueError('Unexpected source changes')
    diff = ''.join(difflib.unified_diff(original.decode().splitlines(True), changed.decode().splitlines(True),
                                      fromfile='reference/control/sac.py', tofile=NAME + '/code/control/sac.py', n=4))
    (PILOT / 'source_diff.patch').write_text(diff, encoding='utf8')
    (PILOT / 'harness.py').write_bytes(Path(__file__).read_bytes())
    (PILOT / 'protocol.md').write_bytes(draft.read_bytes())
    (PILOT / 'reference').mkdir()
    for path in (config_path, provenance_path, resource_path, REFERENCE / 'initial_validation.json'):
        (PILOT / 'reference' / path.name).write_bytes(path.read_bytes())
    for step, (raw, _) in selected.items():
        (PILOT / 'reference' / f'validation_{step:06d}.jsonl').write_bytes(raw)
    write_json(PILOT / 'requested_config.json', config)
    write_json(PILOT / 'static_review.json', review)
    protocol = dict(schema='usv-critic-initialization-development-pilot-v1', pilot_id=NAME,
        status='PREPARED_NOT_LAUNCHED', prepared_at_utc=now(), main_reference=str(REFERENCE),
        scientific_change={'component': 'TwinCritic.q1/q2 ActionValue Linear weights only', 'gain_before': .1, 'gain_after': 1.,
                           'one_orthogonal_call_per_linear_preserved': True, 'biases_unchanged': True, 'actor_unchanged': True},
        administrative_config_changes=changes, main_core_sha256=before, original_source_sha256=copied,
        snapshot_source_sha256=snapshot, libraries=libraries, reference_case_keys=keys,
        reference_sha256={p.name: sha(p) for p in (PILOT / 'reference').iterdir()},
        harness_sha256=sha(PILOT / 'harness.py'), protocol_draft_sha256=sha(PILOT / 'protocol.md'),
        source_diff_sha256=sha(PILOT / 'source_diff.patch'), requested_config_sha256=sha(PILOT / 'requested_config.json'),
        static_review_sha256=sha(PILOT / 'static_review.json'),
        budget={'world_steps': 200000, 'expected_rl_updates': 98001, 'validation_steps': [0] + STEPS,
                'checkpoint_every': 20000, 'early_stop': False, 'automatic_extension': False},
        screen={'steps': [180000, 200000], 'minimum_safe_per_100_at_each_point': 5,
                'minimum_distinct_safe_target_scene_seeds_at_each_point': 3,
                'collisions_no_more_than_same_step_main_at_each_point': True, 'convergence_claim': False},
        resources={'device': 'cpu', 'candidate_cpu_ids': sorted(CPUS), 'learner_threads': 2, 'physics_workers': 2,
                   'minimum_available_memory_bytes': 4 * 2**30, 'measurement_seconds': 3.,
                   'maximum_candidate_cpu_busy_fraction': .5,
                   'candidate_budget_cores': 2., 'total_target_cores': 18., 'quota_reserve_cores': 2.,
                   'resource_wait_seconds': 30, 'no_other_job_modification': True},
        predecessor=str(PREDECESSOR), authorization_required=True,
        scope={'from_scratch': True, 'checkpoint_load': False, 'BC_updates': 0, 'main_source_changed': False,
               'eval_scenes_or_results_used': False, 'holdout_access': False,
               'unchanged_trainer_may_record_eval_manifest_digest': True,
               'same_seed_is_not_independent_replication': True, 'later_task_sequences_may_diverge': True})
    write_json(PILOT / 'protocol.json', protocol)
    receipt = dict(status='PREPARED_NOT_LAUNCHED', protocol_sha256=sha(PILOT / 'protocol.json'),
                   static_review_sha256=sha(PILOT / 'static_review.json'), changed_source_paths=['control/sac.py'],
                   main_core_unchanged=True, model_constructed=False, checkpoint_loaded=False, world_steps=0, optimizer_updates=0)
    write_json(PILOT / 'preparation_receipt.json', receipt)
    print(json.dumps(receipt))


def check_files():
    protocol = read_json(PILOT / 'protocol.json')
    receipt = read_json(PILOT / 'preparation_receipt.json')
    if receipt['protocol_sha256'] != sha(PILOT / 'protocol.json') or protocol['harness_sha256'] != sha(__file__):
        raise ValueError('Prepared protocol or harness changed')
    for name, key in [('protocol.md', 'protocol_draft_sha256'), ('source_diff.patch', 'source_diff_sha256'),
                      ('requested_config.json', 'requested_config_sha256'), ('static_review.json', 'static_review_sha256')]:
        if sha(PILOT / name) != protocol[key]:
            raise ValueError('Prepared evidence drift: ' + name)
    for name, digest in protocol['main_core_sha256'].items():
        if sha(ROOT / name) != digest:
            raise ValueError('Main core changed; require a new review')
    for folder, key in [('reference_code', 'original_source_sha256'), ('code', 'snapshot_source_sha256')]:
        for name, digest in protocol[key].items():
            path = PILOT / folder / name
            if path.is_symlink() or (PILOT / folder).resolve() not in path.resolve().parents or sha(path) != digest:
                raise ValueError('Private/reference source drift: ' + name)
    for name, digest in protocol['reference_sha256'].items():
        if sha(PILOT / 'reference' / name) != digest:
            raise ValueError('Archived reference changed')
    for split, evidence in protocol['libraries'].items():
        if sha(Path(evidence['path']) / 'manifest.json') != evidence['manifest_sha256']:
            raise ValueError('Frozen library changed: ' + split)
    return protocol


def process_group_members(group):
    members = []
    for path in Path('/proc').glob('[0-9]*/stat'):
        try:
            fields = path.read_text().rsplit(') ', 1)[1].split()
        except FileNotFoundError:
            continue
        if int(fields[2]) == group:
            members.append(int(path.parent.name))
    return members


def authorize(path, action):
    decision = read_json(path)
    previous = read_json(PREDECESSOR / 'comparison.json')
    launch = read_json(PREDECESSOR / 'launch_receipt.json')
    if (decision.get('approved') is not True or decision.get('approved_by') != 'root' or decision.get('action') != action
            or decision.get('protocol_sha256') != sha(PILOT / 'protocol.json')
            or decision.get('predecessor_comparison_sha256') != sha(PREDECESSOR / 'comparison.json')
            or previous.get('complete') is not True):
        raise ValueError('Need explicit root action approval after the complete AR LR comparison')
    for arm in ('original_actor_lr', 'half_actor_lr'):
        summary = read_json(PREDECESSOR / arm / 'summary.json')
        if summary.get('complete') is not True or summary.get('world_steps') != 20000 or summary.get('updates') != 10000:
            raise ValueError('Previous AR arm has not completed its fixed budget')
        if previous['files'][arm + '/summary.json'] != sha(PREDECESSOR / arm / 'summary.json'):
            raise ValueError('Previous final summary provenance mismatch')
    if process_group_members(int(launch['process_group'])):
        raise RuntimeError('Previous AR process group has not fully exited')
    return dict(action=action, authorization_sha256=sha(path), predecessor_comparison_sha256=sha(PREDECESSOR / 'comparison.json'),
                predecessor_launch_sha256=sha(PREDECESSOR / 'launch_receipt.json'))


def resource_snapshot():
    rows = {}
    for line in Path('/proc/stat').read_text().splitlines():
        fields = line.split()
        if fields and fields[0] in {f'cpu{cpu}' for cpu in CPUS}:
            values = list(map(int, fields[1:9]))
            rows[int(fields[0][3:])] = (sum(values), values[3] + values[4])
    stats = dict(line.split() for line in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())
    return time.monotonic(), rows, int(stats['usage_usec'])


def wait_resources(protocol, stage):
    allowed = set(os.sched_getaffinity(0))
    main_resources = read_json(REFERENCE.parent / 'resource_protocol.json')
    if sha(REFERENCE.parent / 'resource_protocol.json') != protocol['reference_sha256']['resource_protocol.json']:
        raise ValueError('Main guard protocol changed; root must review resource placement')
    capacity = main_resources['concurrency_limit'] * max(main_resources['learner_threads'], main_resources['physics_workers_per_learner'])
    guard = set(sorted(allowed)[-min(len(allowed), int(capacity)):]) | set(range(200, 208))
    if not CPUS <= allowed or CPUS & guard:
        raise RuntimeError('Registered CPUs unavailable or overlap maximum main guard pool')
    rules = protocol['resources']
    while True:
        first = resource_snapshot()
        time.sleep(rules['measurement_seconds'])
        second = resource_snapshot()
        busy = {}
        for cpu in CPUS:
            total = second[1][cpu][0] - first[1][cpu][0]
            if total <= 0:
                raise RuntimeError('Insufficient per-core resource sample')
            busy[str(cpu)] = 1 - (second[1][cpu][1] - first[1][cpu][1]) / total
        quota, period = Path('/sys/fs/cgroup/cpu.max').read_text().split()
        maximum = float(quota) / float(period) if quota != 'max' else len(allowed)
        used = (second[2] - first[2]) / 1e6 / (second[0] - first[0])
        current = int(Path('/sys/fs/cgroup/memory.current').read_text())
        mem_max = Path('/sys/fs/cgroup/memory.max').read_text().strip()
        host_free = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))) * 1024
        free = min(host_free, int(mem_max) - current) if mem_max != 'max' else host_free
        total_limit = min(rules['total_target_cores'], maximum - rules['quota_reserve_cores'])
        projected_used = used + rules['candidate_budget_cores']
        checks = dict(memory_headroom=free >= rules['minimum_available_memory_bytes'],
                      candidate_cpus_quiet=all(x <= rules['maximum_candidate_cpu_busy_fraction'] for x in busy.values()),
                      cgroup_headroom=projected_used <= total_limit)
        row = dict(at_utc=now(), stage=stage, measurement_seconds=second[0] - first[0], busy_fraction=busy,
                   cgroup_used_cores=used, quota_cores=maximum, effective_free_memory_bytes=free,
                   candidate_budget_cores=rules['candidate_budget_cores'], total_target_cores=rules['total_target_cores'],
                   quota_reserve_cores=rules['quota_reserve_cores'], effective_total_limit_cores=total_limit,
                   projected_cgroup_used_cores=projected_used,
                   memory_current_bytes=current, checks=checks, passed=all(checks.values()),
                   only_resource_wait_not_training_budget_extension=True)
        with (PILOT / 'resource_checks.jsonl').open('a', encoding='utf8') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
        if row['passed']:
            return row
        time.sleep(rules['resource_wait_seconds'])


def environment(code):
    return {**os.environ, 'PYTHONPATH': str(code), 'PYTHONNOUSERSITE': '1', 'PYTHONDONTWRITEBYTECODE': '1',
            'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '1',
            'NUMEXPR_NUM_THREADS': '1', 'CUDA_VISIBLE_DEVICES': ''}


def probe(side):
    """Only called by explicitly approved check. Fresh construction; zero updates."""
    import numpy as np
    import torch
    from control.collectors import ProcessCollector
    from control.sac import SharedSAC
    from control.train import DEFAULTS
    settings = {**DEFAULTS, **read_json(PILOT / 'requested_config.json')}
    torch.set_num_threads(settings['threads'])
    torch.set_num_interop_threads(1)
    torch.manual_seed(settings['seed'])
    rng = np.random.default_rng(settings['seed'])
    sac = SharedSAC(settings)
    tensor_sha = lambda value: digest_bytes(value.detach().cpu().contiguous().numpy().tobytes())
    array_sha = lambda value: digest_bytes(np.ascontiguousarray(value).tobytes())
    actor = {key: tensor_sha(value) for key, value in sac.actor.state_dict().items()}
    critic = {}
    for key, value in sac.critic.state_dict().items():
        canonical = value * .1 if side == 'pilot' and key.endswith('.weight') else value
        critic[key] = {'shape': list(value.shape), 'sha256': tensor_sha(value), 'reference_scale_sha256': tensor_sha(canonical)}
    initial_rng = tensor_sha(torch.get_rng_state())
    target_equal = all(torch.equal(value, sac.target.state_dict()[key])
                       for key, value in sac.critic.state_dict().items())
    optimizers = {name: {'state_empty': not getattr(sac, name).state,
                         'groups': [{key: value for key, value in group.items() if key != 'params'}
                                    for group in getattr(sac, name).param_groups]}
                  for name in ('actor_optimizer', 'critic_optimizer', 'alpha_optimizer')}
    rows, first_state, first_action = [], None, None
    collector = ProcessCollector(settings, rng, sac.actor, 0)
    try:
        step = 0
        while step < 4:
            transitions = collector.batch(step, 4 - step)
            for transition in transitions:
                if first_state is None:
                    first_state, first_action = transition['state'].copy(), transition['joint'].copy()
                rows.append({key: array_sha(transition[key]) for key in ('state', 'joint', 'rewards', 'successor')}
                            | {'terminal': transition['terminal'], 'n_usv': transition['n_usv']})
                step += 1
    finally:
        collector.close()
    state = torch.as_tensor(first_state, dtype=torch.float32)
    action = torch.as_tensor(first_action, dtype=torch.float32).requires_grad_(True)
    q1, q2 = sac.critic(state, action)
    gradients = [torch.autograd.grad(q.sum(), action, retain_graph=True)[0][:, :2] for q in (q1, q2)]
    q_gradient = [{'mean_row_norm': float(torch.linalg.vector_norm(g, dim=1).mean()),
                   'max_row_norm': float(torch.linalg.vector_norm(g, dim=1).max())} for g in gradients]
    torch_rng = torch.get_rng_state()
    deterministic = sac.actor.behavior(first_state, explore=False)
    stochastic = sac.actor.behavior(first_state, explore=True)
    torch.set_rng_state(torch_rng)
    result = dict(side=side, actor_parameter_sha256=actor, critic_parameters=critic, optimizers=optimizers,
                  alpha_sha256=tensor_sha(sac.log_alpha), torch_rng_after_initialization_sha256=initial_rng,
                  torch_rng_after_four_steps_sha256=tensor_sha(torch.get_rng_state()), numpy_rng_after_four_steps=rng.bit_generator.state,
                  deterministic_action_sha256=array_sha(deterministic), stochastic_action_sha256=array_sha(stochastic),
                  transitions=rows, critic_action_gradient=q_gradient, target_equals_online_critic=target_equal,
                  world_steps=step, optimizer_updates=sac.updates,
                  checkpoint_loaded=False, replay_loaded=False)
    write_json(PILOT / 'preflight' / f'{side}.json', result)


def check(authorization):
    protocol = check_files()
    approval = authorize(authorization, 'preflight')
    if (PILOT / 'preflight').exists():
        raise FileExistsError('Preserve prior preflight evidence; do not overwrite')
    resource = wait_resources(protocol, 'before_initial_state_check')
    authorize(authorization, 'preflight')
    check_files()
    (PILOT / 'preflight').mkdir()
    write_json(PILOT / 'preflight/invocation.json', {'authorization_sha256': sha(authorization),
               'protocol_sha256': sha(PILOT / 'protocol.json'), 'resources_passed': resource['passed']})
    for side, folder in [('reference', 'reference_code'), ('pilot', 'code')]:
        code = PILOT / folder
        command = [sys.executable, str(PILOT / 'harness.py'), '_probe', '--side', side,
                   '--authorization', str(authorization.resolve())]
        with (PILOT / 'preflight' / f'{side}.log').open('x', encoding='utf8') as stream:
            subprocess.run(command, cwd=code, env=environment(code), stdout=stream, stderr=subprocess.STDOUT,
                           check=True, preexec_fn=lambda: os.sched_setaffinity(0, CPUS))
    a, b = (read_json(PILOT / 'preflight' / f'{side}.json') for side in ('reference', 'pilot'))
    equal_fields = ['actor_parameter_sha256', 'optimizers', 'alpha_sha256', 'torch_rng_after_initialization_sha256',
                    'torch_rng_after_four_steps_sha256', 'numpy_rng_after_four_steps', 'deterministic_action_sha256',
                    'stochastic_action_sha256', 'transitions']
    checks = {key: a[key] == b[key] for key in equal_fields}
    checks['four_steps_zero_updates_each'] = all(row['world_steps'] == 4 and row['optimizer_updates'] == 0 for row in (a, b))
    checks['target_copies_online_initialization'] = a['target_equals_online_critic'] and b['target_equals_online_critic']
    checks['critic_shape_and_orientation_same_gain_only'] = (a['critic_parameters'].keys() == b['critic_parameters'].keys()
        and all(a['critic_parameters'][key]['shape'] == b['critic_parameters'][key]['shape']
                and a['critic_parameters'][key]['sha256'] == b['critic_parameters'][key]['reference_scale_sha256']
                for key in a['critic_parameters']))
    receipt = dict(passed=all(checks.values()), checks=checks, approved=approval, resources=resource,
                   protocol_sha256=sha(PILOT / 'protocol.json'), harness_sha256=sha(__file__),
                   world_steps=8, optimizer_updates=0, model_constructed=True, checkpoint_loaded=False,
                   files={p.name: sha(p) for p in (PILOT / 'preflight').iterdir()})
    write_json(PILOT / 'preflight_receipt.json', receipt)
    print(json.dumps(receipt))
    if not receipt['passed']:
        raise AssertionError('Initial equivalence check failed; do not launch')


def launch(authorization):
    protocol = check_files()
    approval = authorize(authorization, 'launch')
    preflight = read_json(PILOT / 'preflight_receipt.json')
    if not preflight.get('passed') or preflight['protocol_sha256'] != sha(PILOT / 'protocol.json'):
        raise ValueError('Approved initial equivalence check required')
    for name, digest in preflight['files'].items():
        if sha(PILOT / 'preflight' / name) != digest:
            raise ValueError('Initial check evidence drift')
    decision = read_json(authorization)
    if decision.get('preflight_receipt_sha256') != sha(PILOT / 'preflight_receipt.json'):
        raise ValueError('Root launch decision must bind the actual preflight receipt')
    if any((PILOT / name).exists() for name in ('run', 'launch_intent.json', 'launch_receipt.json', 'console.log')):
        raise FileExistsError('No automatic restart/resume or evidence replacement')
    resource = wait_resources(protocol, 'before_training_launch')
    authorize(authorization, 'launch')
    check_files()
    code = PILOT / 'code'
    command = [sys.executable, '-u', '-m', 'control.train', '--config', str(PILOT / 'requested_config.json'), '--out', str(PILOT / 'run')]
    intent = dict(at_utc=now(), command=command, cwd=str(code), cpu_ids=sorted(CPUS), **approval,
                  protocol_sha256=sha(PILOT / 'protocol.json'), preflight_receipt_sha256=sha(PILOT / 'preflight_receipt.json'))
    write_json(PILOT / 'launch_intent.json', intent)
    with (PILOT / 'console.log').open('x', encoding='utf8') as stream:
        process = subprocess.Popen(command, cwd=code, env=environment(code), stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True, preexec_fn=lambda: os.sched_setaffinity(0, CPUS))
    receipt = dict(intent)
    receipt.update(status='LAUNCHED_DEVELOPMENT_ONLY', launched_at_utc=now(), pid=process.pid, process_group=process.pid,
                   actual_affinity=sorted(os.sched_getaffinity(process.pid)), resources=resource,
                   from_scratch=True, checkpoint_loaded=False, BC_updates=0, formal_release_eligible=False)
    write_json(PILOT / 'launch_receipt.json', receipt)
    print(json.dumps(receipt))


def compare():
    protocol = check_files()
    summary = read_json(PILOT / 'run/summary.json')
    if (summary.get('event') != 'finish' or summary.get('step') != 200000 or summary.get('SAC_updates') != 98001
            or summary.get('stopping_reason') != 'budget_exhausted'):
        raise ValueError('Full fixed-budget result is not available; never label incomplete work complete')
    initial = read_json(PILOT / 'run/initial_validation.json')
    original_initial = read_json(PILOT / 'reference/initial_validation.json')
    identity_fields = ('n_usv', 'n_targets', 'scenario_seed', 'reason', 'elapsed_s')
    initial_equal = sorted(tuple(row[key] for key in identity_fields) for row in initial['records']) == sorted(
        tuple(row[key] for key in identity_fields) for row in original_initial['records'])
    selected = selected_validations(PILOT / 'run/validation.jsonl')
    rows = []
    for step in STEPS:
        current = selected[step][1]
        reference = read_json(PILOT / 'reference' / f'validation_{step:06d}.jsonl')
        if sorted(case_key(row) for row in current['records']) != sorted(case_key(row) for row in reference['records']):
            raise ValueError('Unpaired validation cases')
        left, right = outcome_counts(reference), outcome_counts(current)
        rows.append(dict(step=step, main=left, pilot=right, safe_at_least_five=right['safe'] >= 5,
                         at_least_three_safe_target_seeds=len(right['safe_target_scene_seeds']) >= 3,
                         collisions_no_more=right['collisions'] <= left['collisions']))
    screened = [row for row in rows if row['step'] in protocol['screen']['steps']]
    passed = initial_equal and all(row['safe_at_least_five'] and row['at_least_three_safe_target_seeds'] and row['collisions_no_more'] for row in screened)
    result = dict(complete=True, diagnostic_screen_met=passed, initial_validation_physical_outcomes_match=initial_equal,
                  planned_points=rows, screen_steps=[180000, 200000], convergence_claim=False,
                  independent_replication=False, automatic_extension=False, mechanism_proven=False,
                  protocol_sha256=sha(PILOT / 'protocol.json'),
                  files={str(p.relative_to(PILOT)): sha(p) for p in (PILOT / 'run').rglob('*') if p.is_file()})
    write_json(PILOT / 'comparison.json', result)
    print(json.dumps(result, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['static', 'prepare', 'check', 'launch', 'compare', '_probe'])
    parser.add_argument('--source-root', type=Path)
    parser.add_argument('--draft', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--authorization', type=Path)
    parser.add_argument('--side', choices=['reference', 'pilot'])
    args = parser.parse_args()
    if args.action == 'static':
        if not args.source_root or not args.draft or not args.out:
            parser.error('static requires --source-root, --draft and a fresh --out')
        if args.out.exists() or args.out.with_suffix('.patch').exists():
            raise FileExistsError('Preserve prior static preparation versions')
        result = static_review(args.source_root, args.draft)
        original = (args.source_root / 'control/sac.py').read_bytes()
        diff = ''.join(difflib.unified_diff(original.decode().splitlines(True), patched_source(original).decode().splitlines(True),
                                          fromfile='reference/control/sac.py', tofile=NAME + '/code/control/sac.py', n=4))
        with args.out.with_suffix('.patch').open('x', encoding='utf8') as stream:
            stream.write(diff)
        result['source_diff_sha256'] = sha(args.out.with_suffix('.patch'))
        write_json(args.out, result)
        print(json.dumps(result))
    elif args.action == 'prepare':
        if not args.draft:
            parser.error('prepare requires --draft')
        prepare(args.draft)
    elif args.action in ('check', 'launch'):
        if not args.authorization:
            parser.error('explicit root --authorization required')
        (check if args.action == 'check' else launch)(args.authorization)
    elif args.action == '_probe':
        if not args.side or not args.authorization:
            parser.error('internal probe side and explicit preflight authorization required')
        check_files()
        authorize(args.authorization, 'preflight')
        invocation = read_json(PILOT / 'preflight/invocation.json')
        if (invocation.get('authorization_sha256') != sha(args.authorization)
                or invocation.get('protocol_sha256') != sha(PILOT / 'protocol.json')
                or invocation.get('resources_passed') is not True):
            raise ValueError('Probe must follow the approved resource-gated check entry point')
        probe(args.side)
    else:
        compare()


if __name__ == '__main__':
    main()
