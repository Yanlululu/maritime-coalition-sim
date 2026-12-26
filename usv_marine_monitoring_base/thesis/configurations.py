"""True same-state configuration experiments before learning/search innovation.

Plans are committed locally before the first physical future. There is no label
filter, forced variance, fitted surrogate or invented completion time here.
"""
from __future__ import annotations
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import numpy as np
from control.matching import top_k_matchings, reference_slots, arrival_cost_matrix, crossing_count
from control.rollout import RolloutCost
from data.acquisition import active_external_snapshot
from data.records import (atomic_json, canonical_json, encode_snapshot, file_sha256,
                          json_value, snapshot_hash)
from scheduling.execution import ensure_fleet_execution_controller
from .evidence import new_run, verify_bytes
from .protocol import PROTOCOL


@dataclass(frozen=True)
class Candidate:
    pi: tuple[int, ...]
    lambdas: tuple[float, ...]

    def __post_init__(self):
        m = len(self.pi)
        if not 3 <= m <= 6 or any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) for x in self.pi):
            raise ValueError('Permutation must contain 3..6 integer role indices')
        if sorted(self.pi) != list(range(m)) or len(self.lambdas) != m:
            raise ValueError('Permutation and member-ordered lambdas must cover the same crew')
        if any(isinstance(x,(bool,np.bool_)) or not math.isfinite(x) or not 0 <= x <= 1 for x in self.lambdas):
            raise ValueError('Lambda values must be finite and in [0,1]')
        object.__setattr__(self,'pi',tuple(int(x) for x in self.pi))
        object.__setattr__(self,'lambdas',tuple(float(x) for x in self.lambdas))

    def to_dict(self):
        return {'pi': list(self.pi), 'lambdas': list(self.lambdas)}

    @property
    def identity(self):
        return hashlib.sha256(canonical_json(self.to_dict())).hexdigest()


def candidate_grid(world, *, target_id=0, top_k=6, uniform_lambdas=(0., .25, .5, .75, 1.),
                   random_permutations=4, random_lambdas=4, seed=1327):
    """All six 3-member permutations; declared geometry/random proposals otherwise."""
    m = len(world._crews[target_id])
    if not 3 <= m <= 6 or top_k < 2 or min(random_permutations, random_lambdas) < 0:
        raise ValueError('Use a 3..6-member crew, top_k>=2 and nonnegative random counts')
    rng = np.random.default_rng(seed)
    if m == 3:
        permutations = list(itertools.permutations(range(m)))
    else:
        permutations = [tuple(c['pi']) for c in top_k_matchings(world, target_id, k=top_k)]
        remaining = [p for p in itertools.permutations(range(m)) if p not in permutations]
        if remaining:
            selected = rng.choice(len(remaining), min(random_permutations, len(remaining)), replace=False)
            permutations += [remaining[int(i)] for i in selected]
    weights = [tuple([float(value)]*m) for value in uniform_lambdas]
    weights += [tuple(float(x) for x in row) for row in rng.uniform(0., 1., (random_lambdas, m))]
    candidates = [Candidate(pi, lambdas) for pi in permutations for lambdas in weights]
    if not candidates or len({c.identity for c in candidates}) != len(candidates):
        raise ValueError('Candidate grid must be nonempty and contain no duplicates')
    return candidates


def configuration_features(world, candidate, target_id=0):
    """Observable, variable-size tokens with explicit member/role alignment.

    No target maneuver mode, future trajectory, internal acceleration parameter or
    cost label is an input. Internal simulation state is retained only in the
    separate snapshot artifact used to generate offline physical labels.
    """
    ids = np.asarray(world._crews[target_id], dtype=int)
    if len(ids) != len(candidate.pi):
        raise ValueError('Candidate and current crew differ')
    phase = float(world.target_reference_heading(target_id))
    c, s = math.cos(phase), math.sin(phase)
    rotation = np.array([[c, -s], [s, c]])
    radius, speed = float(world.radius), 10./3.
    relative = (world.state[ids, :2] - world.target_pos[target_id]) @ rotation / radius
    relative_velocity = (world.boat_velocities()[ids] - world.target_vel[target_id]) @ rotation / speed
    heading = world.state[ids, 2] - phase
    reference = (reference_slots(world, target_id)[list(candidate.pi)] - world.state[ids, :2]) @ rotation / radius
    role_angle = -2*np.pi*np.asarray(candidate.pi) / len(ids)
    tokens = np.column_stack((relative, relative_velocity, np.sin(heading), np.cos(heading),
        world.state[ids, 3:] / np.array([speed, speed, 1.]), reference,
        np.sin(role_angle), np.cos(role_angle), candidate.lambdas))
    external = np.asarray([i for i in range(world.n_usv) if i not in ids], dtype=int)
    # External nonholonomic heading/body state and current role matter even
    # when two vessels have identical instantaneous XY velocity. Retain current
    # observable assignment/configuration, never target hidden dynamics.
    external_tokens = np.empty((0, 14))
    if len(external):
        external_reference = np.zeros((len(external), 2))
        external_lambda = np.full(len(external), -1.)  # autonomous, not unknown zero
        for k, uid in enumerate(external):
            tid = int(world.assignments[uid])
            if tid >= 0 and not world.confirmed[tid]:
                crew = world._crews[tid]
                index = int(np.flatnonzero(crew == uid)[0])
                external_reference[k] = (world.references(tid)[index] - world.state[uid, :2]) @ rotation / radius
                fixed = world.coalition_configs[tid].get('lambdas')
                if fixed is not None:
                    external_lambda[k] = fixed[index]
        external_heading = world.state[external, 2] - phase
        external_tokens = np.column_stack((
            (world.state[external, :2]-world.target_pos[target_id]) @ rotation/radius,
            (world.boat_velocities()[external]-world.target_vel[target_id]) @ rotation/speed,
            np.sin(external_heading), np.cos(external_heading),
            world.state[external, 3:] / np.array([speed, speed, 1.]),
            world.assignments[external] < 0, world.release_time[external] >= 0,
            external_reference, external_lambda))
    other_targets = np.asarray([j for j in world.active_target_ids if j != target_id], dtype=int)
    target_tokens = np.empty((0, 8))
    if len(other_targets):
        crew_counts = np.asarray([len(world._crews[j]) for j in other_targets])
        target_tokens = np.column_stack(((world.target_pos[other_targets]-world.target_pos[target_id]) @ rotation/radius,
            (world.target_vel[other_targets]-world.target_vel[target_id]) @ rotation/speed,
            world.hold[other_targets]/world.T_hold, world.gaps[other_targets]/(2*np.pi),
            world.valid_counts[other_targets]/np.maximum(1,crew_counts), crew_counts/6.))
    task = np.r_[world.target_vel[target_id] @ rotation/speed,
                 world.current @ rotation/speed, world.hold[target_id]/world.T_hold,
                 world.gaps[target_id]/(2*np.pi), world.valid_counts[target_id]/len(ids),
                 (world.horizon-world.time)/world.horizon,
                 (world.horizon-world.time)/60.]
    return {'schema': 'thesis-config-observation-v2', 'frame': 'observed-target-motion-front-clockwise',
        'member_ids': ids.tolist(), 'member_tokens': tokens.tolist(), 'external_ids': external.tolist(),
        'external_tokens': external_tokens.tolist(), 'external_target_ids': other_targets.tolist(),
        'external_target_tokens': target_tokens.tolist(), 'task_token': task.tolist(),
        'member_token_columns': ['relative_x/radius','relative_y/radius','relative_vx/speed','relative_vy/speed',
            'sin_heading','cos_heading','surge/speed','sway/speed','yaw_rate','reference_error_x/radius',
            'reference_error_y/radius','sin_role','cos_role','lambda'],
        'external_token_columns': ['relative_x/radius','relative_y/radius','relative_vx/speed','relative_vy/speed',
            'sin_heading','cos_heading','surge/speed','sway/speed','yaw_rate','idle','previously_released',
            'current_reference_error_x/radius','current_reference_error_y/radius','fixed_lambda_or_minus_one'],
        'task_token_columns': ['target_vx/speed','target_vy/speed','current_x/speed','current_y/speed',
            'hold_fraction','gap_fraction','effective_fraction','remaining_fraction','remaining_seconds/60'],
        'speed_scale_mps': speed, 'radius_scale_m': radius}


def _journal_rows(path):
    """Recover only a torn final append; preserve its exact bytes and receipt.

    Complete JSON rows are never discarded. Invalid complete lines remain an
    error. A torn final record is not a committed label and its same predeclared
    candidate is re-executed, without changing any physical task or outcome.
    """
    path=Path(path)
    if not path.exists():return []
    raw=path.read_bytes()
    if raw and not raw.endswith(b'\n'):
        boundary=raw.rfind(b'\n')+1
        tail=raw[boundary:]
        digest=hashlib.sha256(tail).hexdigest()
        preserved=path.parent/('uncommitted-tail-'+digest+'.bin')
        if preserved.exists() and preserved.read_bytes()!=tail:
            raise ValueError('Recovery evidence was changed')
        if not preserved.exists():preserved.write_bytes(tail)
        try:
            json.loads(tail)
            repaired=raw+b'\n'
            action='complete_missing_newline'
        except (json.JSONDecodeError,UnicodeDecodeError):
            repaired=raw[:boundary]
            action='retain_torn_bytes_and_reexecute_same_candidate'
        atomic_json(path.parent/('journal-recovery-'+digest+'.json'),
            {'original_sha256':hashlib.sha256(raw).hexdigest(),
             'repaired_sha256':hashlib.sha256(repaired).hexdigest(),
             'preserved_tail':preserved.name,'tail_sha256':digest,
             'committed_prefix_bytes':boundary,'action':action})
        with path.open('r+b') as stream:
            stream.write(repaired);stream.truncate();stream.flush();os.fsync(stream.fileno())
        raw=repaired
    return [json.loads(line) for line in raw.splitlines()]


def collect_group(world, controller, candidates, output, *, horizon=5., target_id=0,
                  purpose='development', repeat_first=True, resume=False):
    """Run each predeclared candidate from the identical complete snapshot.

    purpose=interface_test admits explicit untrained fixtures but irrevocably
    labels them non-research data. Development/training data require loaded
    fusion weights. A Boids-only run cannot demonstrate lambda informativeness.
    """
    if purpose not in ('training', 'development', 'interface_test'):
        raise ValueError('Unsupported collection purpose')
    if world.config.get('task_protocol') != PROTOCOL or world.scene.get('split') not in ('train','dev'):
        raise ValueError('Configuration collection requires thesis train/dev scenes')
    if purpose == 'training' and world.scene['split'] != 'train':
        raise ValueError('Training labels cannot use the dev split')
    if world.done or world.confirmed[target_id] or not 3 <= len(world._crews[target_id]) <= 6:
        raise ValueError('An active nonterminal coalition is required')
    if not math.isfinite(horizon) or horizon <= 0:
        raise ValueError('A positive finite rollout duration is required')
    candidates = list(candidates)
    if not candidates or len({c.identity for c in candidates}) != len(candidates):
        raise ValueError('Complete unique candidate plan required')
    checkpoint = getattr(controller, 'checkpoint', None)
    baseline = getattr(controller, 'baseline', None)
    if baseline not in ('ARBoids', 'ArrivalCost+Fusion'):
        raise ValueError('This pi/lambda experiment requires a fusion controller')
    if purpose != 'interface_test' and not checkpoint:
        raise ValueError('Research labels require an actual trained checkpoint')
    controller = ensure_fleet_execution_controller(controller)
    state, controller_state = world.save_state(), deepcopy(controller.save_state())
    identity = snapshot_hash(state)
    controller_identity = snapshot_hash(controller_state)
    source = world.scene.get('protocol_provenance', {})
    # Coalition sizes sharing a target seed remain in the same splitting unit.
    group_key = f"source-seed:{world.scene['seed']}"
    plan = [dict(candidate_id=c.identity, **c.to_dict()) for c in candidates]
    definition = {'purpose': purpose, 'research_eligible': purpose != 'interface_test',
        'scene': world.scene, 'executed_config': deepcopy(world.config),
        'source_sha256': source.get('source_sha256'),
        'split': world.scene['split'], 'group_key': group_key, 'target_id': target_id,
        'state_id': identity, 'controller_state_id': controller_identity,
        'checkpoint_sha256': file_sha256(checkpoint) if checkpoint else None,
        'baseline': baseline, 'execution_policy': controller.execution_policy,
        'horizon_s': float(horizon), 'candidate_plan': plan, 'repeat_first': repeat_first,
        'objective_scope': 'main_task_components_and_global_safety_until_H_or_world_terminal',
        'completion_label_scope': 'confirmation_during_this_short_future_not_deadline_probability',
        'external_context': active_external_snapshot(world, target_id=target_id)}
    out = Path(output)
    snapshot_record = {'world': encode_snapshot(state), 'controller': encode_snapshot(controller_state),
                       'world_hash': identity, 'controller_hash': controller_identity}
    if out.exists() and resume:
        from .evidence import resume_run
        manifest = resume_run(out, definition)
        if json.loads((out/'snapshot.json').read_text()) != snapshot_record:
            raise ValueError('Resume requires the identical complete world/controller snapshot')
        if (out/'result.json').is_file():
            previous = json.loads((out/'result.json').read_text())
            if previous['complete']:
                verify_group(out)
                return previous
    else:
        manifest = new_run(out, definition)
        atomic_json(out/'snapshot.json', snapshot_record)
    # The manifest and snapshot exist before the first physical future. A durable
    # candidate journal permits exact continuation, not resampling or replacement.
    journal = out/'candidates.journal.jsonl'
    records_by_id = {}
    if journal.exists():
        for entry in _journal_rows(journal):
            cid = entry['candidate_id']
            if cid in records_by_id or cid not in {c.identity for c in candidates}:
                raise ValueError('Duplicate or unplanned candidate in recovery journal')
            c = next(c for c in candidates if c.identity == cid)
            if (entry['run_fingerprint'] != manifest['fingerprint'] or
                    entry['state_id'] != identity or entry['state_hash_after'] != identity or
                    entry['pi'] != list(c.pi) or entry['lambdas'] != list(c.lambdas)):
                raise ValueError('Candidate journal contradicts the immutable experiment')
            records_by_id[cid] = entry
    first_digest_path = out/'first-future.json'
    first_digest = (json.loads(first_digest_path.read_text())['sha256']
                    if first_digest_path.is_file() else None)
    historical_errors_path = out/'execution-errors.jsonl'
    scorer = RolloutCost(world, controller)
    matrix = arrival_cost_matrix(world, target_id)
    slots = reference_slots(world, target_id)
    members = world._crews[target_id].copy()
    records, errors = [], []
    try:
        for candidate in candidates:
            if candidate.identity in records_by_id:
                records.append(records_by_id[candidate.identity])
                continue
            if snapshot_hash(world.save_state()) != identity or snapshot_hash(controller.save_state()) != controller_identity:
                raise RuntimeError('Caller state changed before a candidate future')
            try:
                measured = scorer.rollout_cost(state, candidate.pi, candidate.lambdas, horizon, target_id=target_id)
                if snapshot_hash(world.save_state()) != identity or snapshot_hash(controller.save_state()) != controller_identity:
                    raise RuntimeError('Counterfactual evaluation failed exact restoration')
                if candidate.identity == candidates[0].identity:
                    first_digest = hashlib.sha256(canonical_json(measured)).hexdigest()
                    atomic_json(first_digest_path, {'candidate_id': candidate.identity, 'sha256': first_digest})
                record = {'schema': 'thesis-config-cost-v1', 'candidate_id': candidate.identity,
                    'state_id': identity, 'group_key': group_key, 'split': world.scene['split'],
                    'run_fingerprint': manifest['fingerprint'], 'source_sha256': manifest['source_sha256'],
                    'research_eligible': purpose != 'interface_test', **candidate.to_dict(),
                    'features': configuration_features(world, candidate, target_id),
                    'geometric_eta_sum': float(matrix[np.arange(len(members)), candidate.pi].sum()),
                    'hypothetical_chord_crossings': crossing_count(world.state[members, :2], slots[list(candidate.pi)]),
                    'J': measured['J'], 'components': measured['components'], 'penalty': measured['penalty'],
                    'reason': measured['reason'], 'collision_free_future': measured['feasible'],
                    'target_confirmed_in_future': measured['target_confirmed'],
                    'future_elapsed_s': measured['elapsed'], 'physics_steps': measured['physics_steps'],
                    'role_mapping': measured['role_mapping'], 'state_hash_after': identity}
                record = json_value(record)
                with journal.open('ab') as stream:
                    stream.write(canonical_json(record)); stream.flush(); os.fsync(stream.fileno())
                records.append(record)
            except Exception as exc:
                failure = {'candidate_id': candidate.identity, 'type': type(exc).__name__, 'message': str(exc)}
                errors.append(failure)
                with historical_errors_path.open('ab') as stream:
                    stream.write(canonical_json(failure)); stream.flush(); os.fsync(stream.fileno())
                # Do not reuse a potentially corrupted post-exception state.
                world.restore_state(deepcopy(state))
                controller.restore_state(deepcopy(controller_state))
        repeated = None
        if repeat_first and not errors:
            c = candidates[0]
            repeated = hashlib.sha256(canonical_json(scorer.rollout_cost(
                state, c.pi, c.lambdas, horizon, target_id=target_id))).hexdigest() == first_digest
            if not repeated:
                errors.append({'type': 'NonRepeatableFuture', 'candidate_id': c.identity})
    finally:
        world.restore_state(state)
        controller.restore_state(controller_state)
    (out/'dataset.jsonl').write_bytes(b''.join(canonical_json(row) for row in records))
    quality = information_report(records) if records else None
    result = {'schema': 'thesis-config-group-result-v1', 'planned': len(plan), 'completed': len(records),
        'complete': len(records)==len(plan) and not errors, 'errors': errors,
        'repeat_identical': repeated, 'restored': snapshot_hash(world.save_state())==identity and
            snapshot_hash(controller.save_state())==controller_identity,
        'research_eligible': purpose != 'interface_test', 'information': quality,
        'dataset_sha256': file_sha256(out/'dataset.jsonl'), 'snapshot_sha256': file_sha256(out/'snapshot.json'),
        'reused_candidates': len(records_by_id), 'journal_sha256': file_sha256(journal) if journal.exists() else None,
        'historical_execution_errors': (len(historical_errors_path.read_bytes().splitlines())
                                       if historical_errors_path.exists() else 0)}
    atomic_json(out/'result.json', result)
    return result


def information_report(records):
    """Report flat groups honestly; never delete them to enforce informativeness."""
    costs = np.asarray([row['J'] for row in records], dtype=float)
    if not np.isfinite(costs).all():
        raise ValueError('Physical costs must be finite')
    by_pi, by_lambda = defaultdict(list), defaultdict(list)
    for row in records:
        by_pi[tuple(row['pi'])].append(row['J'])
        by_lambda[tuple(row['lambdas'])].append(row['J'])
    return {'count': len(records), 'mean_J': float(np.mean(costs)), 'std_J': float(np.std(costs)),
        'min_J': float(np.min(costs)), 'max_J': float(np.max(costs)),
        'flat_within_tolerance': bool(np.ptp(costs) <= 1e-10*max(1., np.max(abs(costs)))),
        'lambda_effect_by_pi': [{'pi': list(k), 'n': len(v), 'range_J': max(v)-min(v)} for k,v in by_pi.items()],
        'pi_effect_by_lambda': [{'lambdas': list(k), 'n': len(v), 'range_J': max(v)-min(v)} for k,v in by_lambda.items()],
        'collision_futures': sum(not row['collision_free_future'] for row in records)}


def ranking_metrics(records, predictions):
    """Within-state selection regret and non-tied pair accuracy, not only RMSE."""
    from scipy.stats import spearmanr
    if len(records) != len(predictions) or not records:
        raise ValueError('One prediction is required per candidate')
    if len({row['state_id'] for row in records}) != 1:
        raise ValueError('Ranking must compare identical initial states')
    truth = np.asarray([row['J'] for row in records], float)
    predicted = np.asarray(predictions, float)
    if not np.isfinite(truth).all() or not np.isfinite(predicted).all():
        raise ValueError('Nonfinite rankings are invalid')
    chosen = min(range(len(records)), key=lambda i: (predicted[i], records[i]['candidate_id']))
    correct = total = 0.
    for i in range(len(truth)):
        for j in range(i+1, len(truth)):
            difference = truth[i]-truth[j]
            if abs(difference) <= 1e-10*max(1.,abs(truth[i]),abs(truth[j])):
                continue
            total += 1
            guess = predicted[i]-predicted[j]
            correct += .5 if guess == 0 else float(guess*difference > 0)
    rank = (float(spearmanr(truth, predicted).statistic)
            if np.ptp(truth)>0 and np.ptp(predicted)>0 else None)
    return {'rmse': float(np.sqrt(np.mean((truth-predicted)**2))), 'spearman': rank,
        'non_tied_pairs': int(total), 'pairwise_accuracy': correct/total if total else None,
        'selected_candidate': records[chosen]['candidate_id'], 'selected_true_cost': float(truth[chosen]),
        'finite_candidate_oracle_cost': float(np.min(truth)), 'selection_regret': float(truth[chosen]-np.min(truth)),
        'selected_collision_free_future': bool(records[chosen]['collision_free_future'])}


def verify_group(path):
    """Reconcile every planned candidate and immutable byte-level artifact."""
    path=Path(path)
    manifest=json.loads((path/'manifest.json').read_text())
    result=json.loads((path/'result.json').read_text())
    unsigned = {k:v for k,v in manifest.items() if k != 'fingerprint'}
    if hashlib.sha256(canonical_json(unsigned)).hexdigest() != manifest['fingerprint']:
        raise ValueError('Manifest fingerprint does not match its declared definition')
    verify_bytes(path/'dataset.jsonl', result['dataset_sha256'])
    verify_bytes(path/'snapshot.json', result['snapshot_sha256'])
    if not result['complete'] or not result['restored'] or result['errors']:
        raise ValueError('Incomplete or invalid candidate experiment')
    snapshot = json.loads((path/'snapshot.json').read_text())
    for field, key in [('world','state_id'), ('controller','controller_state_id')]:
        if hashlib.sha256(canonical_json(snapshot[field])).hexdigest() != manifest['definition'][key]:
            raise ValueError('Snapshot does not match its initial-state contract')
    rows=[json.loads(line) for line in (path/'dataset.jsonl').read_text().splitlines()]
    if result.get('journal_sha256') is not None:
        verify_bytes(path/'candidates.journal.jsonl',result['journal_sha256'])
        journal=[json.loads(line) for line in (path/'candidates.journal.jsonl').read_bytes().splitlines()]
        if (len(journal)!=len(rows) or len({r['candidate_id'] for r in journal})!=len(journal)
                or {r['candidate_id']:r for r in journal}!={r['candidate_id']:r for r in rows}):
            raise ValueError('Committed candidate journal and final data disagree')
    plan={row['candidate_id']: row for row in manifest['definition']['candidate_plan']}
    if len(rows)!=len(plan) or {r['candidate_id'] for r in rows}!=set(plan):
        raise ValueError('Missing, duplicated or substituted candidate rows')
    for row in rows:
        expected=plan[row['candidate_id']]
        candidate = Candidate(tuple(expected['pi']), tuple(expected['lambdas']))
        if candidate.identity != row['candidate_id']:
            raise ValueError('Candidate identity does not match its parameters')
        if row['research_eligible'] != manifest['definition']['research_eligible']:
            raise ValueError('An interface fixture cannot be relabeled as research data')
        if row['physics_steps'] <= 0 or row['future_elapsed_s'] <= 0 or not math.isfinite(row['J']):
            raise ValueError('A finite measured physical future is required')
        if any(row[k]!=expected[k] for k in ('pi','lambdas')):
            raise ValueError('Candidate does not match its predeclared plan')
        if row['state_id']!=manifest['definition']['state_id'] or row['state_hash_after']!=row['state_id']:
            raise ValueError('Candidates do not share the exact restored state')
        if row['run_fingerprint']!=manifest['fingerprint'] or row['source_sha256']!=manifest['source_sha256']:
            raise ValueError('Source or run identity mismatch')
    return rows


def check_group_split(rows):
    """Keep whole source-seed groups together, including paired coalition sizes."""
    ownership={}
    for row in rows:
        key=row['group_key'].split('source-seed:')[-1] if 'source-seed:' in row['group_key'] else row['group_key']
        partition=row.get('partition',row['split'])
        if row['split'] in ('dev','eval') and partition=='train':
            raise ValueError('Development/evaluation labels cannot become training rows')
        if key in ownership and ownership[key]!=partition:
            raise ValueError(f'Source group leaks across partitions: {key}')
        ownership[key]=partition
    return ownership
