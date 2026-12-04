"""Candidate mixed mission collection through the shared event-driven engine.

This module is not deployed to the active training project. Workers receive
learned joint actions from the parent; they neither estimate physical task
durations nor run a learned scheduler. One worker stratum samples the existing
single-target train library and the other samples the existing multi-target
train library. Every transition is produced by the ordinary World.step.
"""
from __future__ import annotations

import copy
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import traceback

import numpy as np


@lru_cache(maxsize=4)
def frozen_multi_library(root):
    from env.scenarios import benchmark_scenes
    root = Path(root).resolve()
    raw = (root / 'manifest.json').read_bytes()
    manifest = json.loads(raw)
    if manifest.get('split') != 'train' or not manifest.get('frozen_at_utc'):
        raise ValueError('Mission learning requires the already frozen train library')
    groups = ('6_3', '9_4')
    grouped = {group: [] for group in groups}
    for entry, source in benchmark_scenes(root, groups=groups):
        if source['split'] != 'train':
            raise ValueError('Mission training cannot consume development/evaluation scenarios')
        group = f"{source['n_usv']}_{source['n_targets']}"
        grouped[group].append((entry, source))
    if any(len(rows) != 100 for rows in grouped.values()):
        raise ValueError('Mission learning requires the original 100 train cases in both multi-target groups')
    return tuple(row for group in groups for row in grouped[group]), hashlib.sha256(raw).hexdigest()


def make_mission_slot(settings, rng, episode_id, step, worker_index):
    from env.world import World
    from scheduling.baselines import Fixed3Parallel, NearestDistance
    from scheduling.engine import mission_boundaries
    from .train import _factory

    stratum = 'single' if int(worker_index) % 2 == 0 else 'multi'
    if stratum == 'single':
        slot = _factory(settings, rng, episode_id, step)
    else:
        if not settings.get('train_library'):
            raise ValueError('Mission learning cannot generate replacement training scenes')
        budget = settings['curriculum_steps'] or settings['steps']
        stage = min(3, 4 * step // budget)
        center = settings['agility_start'] + stage * (settings['agility_end'] - settings['agility_start']) / 3.0
        jitter = 0.0 if stage == 3 else min(settings['agility_jitter'], center * 0.5)
        agility = float(rng.uniform(center - jitter, center + jitter)) if jitter else float(center)
        rows, manifest_sha = frozen_multi_library(str(settings['train_library']))
        entry, source = rows[int(rng.integers(len(rows)))]
        scene = copy.deepcopy(source)
        if any(int(value) != -1 for value in scene['initial_assignments']):
            raise ValueError('A frozen multi-target scene must start with physically unassigned vessels')
        # Only the same declared target-agility training curriculum varies.
        # Source positions, velocities, deadlines and all other config remain.
        world = World(scene, config={'L_agi': agility})
        slot = {'world': world, 'episode_id': episode_id, 'seed': int(scene['seed']),
                'mode': scene['targets'][0]['mode'], 'L_agi': agility,
                'difficulty': scene['design']['difficulty'], 'return': 0.0,
                'steps': 0, 'mixed': True, 'scenario_id': entry['id'],
                'scenario_sha256': entry['sha256'], 'scenario_path': entry['path'],
                'library_manifest_sha256': manifest_sha}
    scheduler_names = tuple(settings.get('mission_training_schedulers', ('Fixed3Parallel', 'NearestDistance')))
    choices = {'Fixed3Parallel': Fixed3Parallel, 'NearestDistance': NearestDistance}
    if not scheduler_names or any(name not in choices for name in scheduler_names):
        raise ValueError('Mission collection permits only the declared ordinary scheduling baselines')
    # The scheduler is an environment/execution choice, not a teacher action
    # label. It never supplies a continuous learned-policy observation/target.
    name = scheduler_names[int(rng.integers(len(scheduler_names)))]
    slot['training_stratum'] = stratum
    slot['training_scheduler'] = name
    slot['target_difficulties'] = [target['difficulty'] for target in slot['world'].target_specs]
    slot['mission'] = mission_boundaries(slot['world'], choices[name]())
    slot['boundary'] = next(slot['mission'])
    if slot['boundary'].done or slot['boundary'].reward is not None:
        raise RuntimeError('A new mission must expose its first action boundary without stepping physics')
    return slot


class _ReceivedAction:
    """A parent-generated action mailbox, not a policy or standby controller."""
    def __init__(self):
        self.action = None

    def action_details(self, world):
        if self.action is None:
            raise RuntimeError('The parent has not supplied a current physical action')
        return {'action': self.action}


def _record(slot, global_step, event='episode'):
    from .train import _episode_record
    from scheduling.execution import EXECUTION_POLICY_VERSION
    record = _episode_record(slot, global_step, event)
    record.update(training_stratum=slot['training_stratum'],
                  training_scheduler=slot['training_scheduler'],
                  target_difficulties=slot['target_difficulties'],
                  execution_policy=EXECUTION_POLICY_VERSION,
                  idle_override_vessel_steps=int(slot.get('idle_override_vessel_steps', 0)))
    boundary = slot['boundary']
    if boundary.done and boundary.result is not None:
        record.update(schedule_calls=boundary.result.schedule_calls,
                      constraint_violations=len(boundary.result.constraint_violations),
                      reinforcement_events=sum(row['kind'] == 'task_reinforced' for row in boundary.result.events))
    return record


def mission_physics_worker(connection, settings, worker_index):
    """Exactly one generator send per commanded World step; no budget censor."""
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    import torch
    torch.set_num_threads(1)
    from scheduling.execution import FleetExecutionController
    from .features import observe
    from .sac import actions_from_joint, pack_observation
    from .train import record_policy_weights

    mode, schema = settings.get('policy_mode', 'fusion'), settings.get('observation_schema')
    slot, packed = None, None
    mailbox = _ReceivedAction()
    executor = FleetExecutionController(mailbox)
    try:
        while True:
            request = connection.recv()
            if request[0] == 'close':
                break
            try:
                if request[0] == 'reset':
                    _, episode_id, step, reset_seed = request
                    if slot is not None:
                        slot['mission'].close()
                    slot = make_mission_slot(settings, np.random.default_rng(reset_seed), episode_id, step, worker_index)
                    packed = pack_observation(observe(slot['world'], mode=mode, schema=schema))
                    response = {'observation': packed, 'n_usv': slot['world'].n_usv,
                                'L_agi': slot['L_agi'], 'mode': slot['mode']}
                elif request[0] == 'step':
                    _, joint, global_step = request
                    if slot is None or slot['boundary'].done:
                        raise RuntimeError('A completed mission must be reset before a new action')
                    world = slot['world']
                    # This is the post-scheduling action-time crew assignment.
                    record_policy_weights(slot, joint[:, 2])
                    action_time_assignments = world.assignments.copy()
                    mailbox.action = actions_from_joint(packed, joint, mode, observation_schema=schema)
                    details = executor.action_details(world)
                    if not np.array_equal(details['action'][action_time_assignments >= 0],
                                          mailbox.action[action_time_assignments >= 0]):
                        raise RuntimeError('The common standby adapter modified an active policy action')
                    boundary = slot['mission'].send(details['action'])
                    slot['boundary'] = boundary
                    if boundary.reward is None or (boundary.done and not boundary.world_done):
                        raise RuntimeError('Mission learning requires a real step/reward and natural physical terminal')
                    rewards = np.asarray(boundary.reward)
                    if rewards.shape != (world.n_usv,):
                        raise RuntimeError('Mission reward dimensions differ from the physical fleet')
                    slot['return'] += float(np.mean(rewards))
                    slot['steps'] += 1
                    slot['idle_override_vessel_steps'] = slot.get('idle_override_vessel_steps', 0) + int(details['idle_override'].sum())
                    successor = pack_observation(observe(world, mode=mode, schema=schema))
                    if not np.isfinite(rewards).all() or not np.isfinite(successor).all():
                        raise FloatingPointError('Mission collection produced nonfinite physical data')
                    next_assignments = world.assignments.copy()
                    active = action_time_assignments >= 0
                    changed = active & (next_assignments != action_time_assignments)
                    if np.any(changed & ~world.confirmed[np.maximum(action_time_assignments, 0)]):
                        raise RuntimeError('An active controller option changed before its task was confirmed')
                    # A completed coalition is a terminal lower-control option,
                    # even when the physical mission immediately dispatches its
                    # released members elsewhere. This never stops World.
                    option_terminal = np.full(world.n_usv, bool(boundary.world_done), dtype=bool) | changed
                    response = {'successor': successor, 'rewards': rewards,
                                'terminal': bool(boundary.world_done),
                                'record': _record(slot, global_step),
                                'n_usv': world.n_usv, 'L_agi': slot['L_agi'], 'mode': slot['mode'],
                                'action_time_assignments': action_time_assignments,
                                'physical_successor_assignments': np.asarray([u['target_id'] for u in boundary.transition_after['usvs']], dtype=int),
                                'successor_assignments': next_assignments,
                                'replay_mask': active, 'policy_terminal': option_terminal,
                                'policy_action': mailbox.action.copy(), 'executed_action': details['action'].copy(),
                                'idle_override': details['idle_override'].copy()}
                    packed = successor
                elif request[0] == 'report':
                    response = None if slot is None or slot['boundary'].done else _record(slot, request[1], 'budget_boundary')
                else:
                    raise ValueError('Unknown mission-worker request')
                connection.send(('ok', response))
            except BaseException:
                connection.send(('error', traceback.format_exc()))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        if slot is not None:
            slot['mission'].close()
        connection.close()
