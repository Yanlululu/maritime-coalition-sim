"""Original conditional decisions, native task timings and POMO group returns.

Only the public Worker's outer call is made explicit. Worker.work originally
passes episode_number into the boolean training argument, so group zero would
accidentally run without collecting experience. No network, action mask,
allocation rule, task reward or simulated task-time model is replaced here.
"""
from __future__ import annotations
from contextlib import contextmanager
import math
import numpy as np
import torch
from core.training import independent_randomness
from .source import load_native


def scalar_metrics(metrics):
    result = {}
    for name, values in metrics.items():
        number = float(np.mean(values))
        result[name] = number if math.isfinite(number) else None
    return result


def sample_environment_parameters():
    p, _, _, _ = load_native()
    ranges = (p.EnvParams.SPECIES_AGENTS_RANGE, p.EnvParams.SPECIES_RANGE, p.EnvParams.TASKS_RANGE)
    return [(n,n) for n in (int(np.random.randint(lo,hi+1)) for lo,hi in ranges)]


def collect_group(network, baseline, group_index, *, device='cpu', env_params=None, seed=None):
    """Sample all ten trajectories on the SAME native instance, then center returns."""
    p, _, _, Worker = load_native()
    network.eval()
    worker = Worker(0, network, baseline, group_index, device=device, save_image=False,
                    seed=seed, env_params=env_params)
    rewards, buffers, episodes = [], [], []
    for repeat in range(p.TrainParams.POMO_SIZE):
        worker.env.init_state()
        reward, buffer, metrics = worker.run_episode(training=True, sample=True,
                                                     max_waiting=p.TrainParams.FORCE_MAX_OPEN_TASK)
        if not math.isfinite(float(reward)):
            raise FloatingPointError('Native rollout returned a nonfinite reward; no replacement sample is drawn')
        counts = {len(values) for values in buffer.values()}
        if len(counts) != 1:
            raise RuntimeError('Native trajectory fields are not aligned')
        buffers.append(buffer)
        rewards.append(float(reward))
        episodes.append({'repeat':repeat, 'reward':float(reward), 'decisions':len(buffer[0]),
                         'all_tasks_finished':all(t['finished'] for t in worker.env.task_dic.values()),
                         'metrics':scalar_metrics(metrics)})
    center = float(np.mean(rewards))
    result = {i:[] for i in range(7)}
    for reward, buffer in zip(rewards,buffers):
        # This is the same POMO advantage as Worker.work, not a critic estimate.
        buffer[6] = [value + (reward-center) for value in buffer[6]]
        for key in result:
            result[key].extend(t.detach().cpu().clone() for t in buffer[key])
    return result, {'group':group_index, 'pomo_repeats':p.TrainParams.POMO_SIZE,
                    'task_count':worker.env.tasks_num, 'agent_count':worker.env.agents_num,
                    'species_count':worker.env.species_num, 'decisions':len(result[0]),
                    'return_center':center, 'episodes':episodes}


class EvaluationBudgetReached(RuntimeError):
    """An untrained greedy policy must not produce an infinite zero-time loop."""


@contextmanager
def evaluation_budget(env, decisions=300):
    """Bound execution only; do not modify any observation, action or task time.

    The author increments current_action_index only while collecting training
    rows. Its greedy evaluation can therefore loop forever at a depot. Apply
    its declared 300-decision limit to evaluation too. A second event-call bound
    covers an all-blocked state with no agent_step calls. check_finished itself
    calls next_decision once, hence two event calls per normal decision round.
    """
    original_step, original_next = env.agent_step, env.next_decision
    state = {'decisions':0, 'event_calls':0, 'limit':decisions}
    def step(*args, **kwargs):
        if state['decisions'] >= decisions:
            raise EvaluationBudgetReached('decision_limit')
        state['decisions'] += 1
        return original_step(*args, **kwargs)
    def next_decision(*args, **kwargs):
        if state['event_calls'] >= 2*decisions:
            raise EvaluationBudgetReached('event_limit')
        state['event_calls'] += 1
        return original_next(*args, **kwargs)
    env.agent_step, env.next_decision = step, next_decision
    try:
        yield state
    finally:
        # The original methods live on the class, not in the checkpoint state.
        del env.agent_step
        del env.next_decision


def evaluate(network, seeds, *, device='cpu', baseline_protocol=False, env_params=None):
    """Native greedy evaluation. Completion is task fraction, not collision safety.

baseline_protocol=True uses the author's padded, 30s bounded baseline_test
for the driver's paired baseline selection. Time-capped episodes are recorded,
not silently treated as fully executed evaluation episodes.
"""
    _, _, _, Worker = load_native()
    prior_mode = network.training
    network.eval()
    episodes = []
    try:
        for seed in seeds:
            if type(seed) is not int or seed < 0:
                raise ValueError('Evaluation seeds must be nonnegative integers')
            with independent_randomness(seed):
                worker = Worker(0,network,network,0,device=device,save_image=False,seed=seed,
                                env_params=env_params)
                if baseline_protocol:
                    reward = worker.baseline_test()
                    env = worker.baseline_env
                    metrics = {}
                    reasons = ('finished' if env.finished else
                               'time_limit' if env.current_time >= worker.max_time else
                               'decision_limit' if sum(len(a['route'])-1 for a in env.agent_dic.values()) >= 300
                               else 'wall_time_or_early_stop')
                else:
                    env = worker.env
                    try:
                        with evaluation_budget(env):
                            reward, _, metrics = worker.run_episode(training=False,sample=False,max_waiting=False)
                        reasons = 'finished' if env.finished else 'time_limit' if env.current_time >= worker.max_time else 'early_stop'
                    except EvaluationBudgetReached as error:
                        reward, _ = env.get_episode_reward(worker.max_time)
                        metrics = {}
                        reasons = str(error)

                completed = sum(bool(t['finished']) for t in env.task_dic.values())
                if not math.isfinite(float(reward)) or not math.isfinite(float(env.current_time)):
                    raise FloatingPointError('Nonfinite native evaluation')
                episodes.append({'scene_seed':seed,'reward':float(reward),'completed_tasks':completed,
                    'tasks':env.tasks_num,'task_completion_fraction':completed/env.tasks_num,
                    'all_tasks_finished':completed==env.tasks_num, 'time':float(env.current_time),
                    'stop_reason':reasons, 'metrics':scalar_metrics(metrics),
                    'routes':{str(k):[int(x) for x in a['route']] for k,a in env.agent_dic.items()}})
    finally:
        network.train(prior_mode)
    if not episodes:
        raise ValueError('At least one evaluation seed required')
    return {'task':'native_heterogeneous_task_allocation_with_given_service_times',
            'protocol':'author_baseline_test' if baseline_protocol else 'author_run_episode_greedy',
            'episodes':episodes, 'count':len(episodes),
            'mean_reward':float(np.mean([e['reward'] for e in episodes])),
            'all_tasks_completed_episodes':sum(e['all_tasks_finished'] for e in episodes),
            'mean_task_completion_fraction':float(np.mean([e['task_completion_fraction'] for e in episodes])),
            'decision_limit_count':sum(e['stop_reason']=='decision_limit' for e in episodes),
            'incomplete_execution_count':sum(e['stop_reason'] in ('wall_time_or_early_stop','early_stop','event_limit') for e in episodes)}
