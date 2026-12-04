"""Bounded CPU validation of a frozen training Actor, with real physics only."""
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor

_controller = None
_settings = None


def _initialize(weights, settings):
    global _controller, _settings
    import torch
    from .sac import LowerPolicy
    from .controller import FusionController
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _settings = dict(settings, device='cpu')
    actor = LowerPolicy(theta_noise=settings['theta_noise'])
    actor.policy_mode = settings.get('policy_mode', 'fusion')
    actor.load_state_dict(weights)
    actor.eval()
    baseline = 'SAC' if settings.get('policy_mode') == 'sac' else 'ARBoids'
    _controller = FusionController(baseline=baseline, actor=actor, training=True)


def _episode(job):
    import numpy as np
    from .train import _factory, _episode_record
    index, step = job
    slot = _factory(_settings, np.random.default_rng(0), index, step, validation=True)
    world = slot['world']
    while not world.done:
        details = _controller.action_details(world)
        slot['theta_sum'] = slot.get('theta_sum', 0.) + float(details['theta'].sum())
        slot['theta_count'] = slot.get('theta_count', 0) + details['theta'].size
        reward = world.step(details['action'])
        slot['return'] += float(np.mean(reward))
        slot['steps'] += 1
    return _episode_record(slot, step, event='validation_episode')


def parallel_records(actor, settings, step):
    weights = {key: value.detach().cpu() for key, value in actor.state_dict().items()}
    keys = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')
    previous = {key: os.environ.get(key) for key in keys}
    try:
        for key in keys:
            os.environ[key] = '1'
        with ProcessPoolExecutor(max_workers=int(settings['validation_workers']),
                                 mp_context=mp.get_context('spawn'), initializer=_initialize,
                                 initargs=(weights, settings)) as pool:
            return list(pool.map(_episode, [(i, step) for i in range(settings['validation_episodes'])]))
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
