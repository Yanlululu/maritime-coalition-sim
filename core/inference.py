"""Actor-only inference for both complete and exported native checkpoints.

No replay, critics or optimizers are allocated during evaluation. Source and
network semantics are checked; device changes are allowed for inference only.
Load checkpoints only from a trusted producer: full checkpoints contain NumPy.
"""
from __future__ import annotations
import copy
from pathlib import Path
import numpy as np
import torch
from .source import LOCK, load_native
from .training import SCHEMA, implementation, independent_randomness


class ActorPolicy:
    def __init__(self, config, weights, *, device='cpu'):
        networks, Env, _ = load_native()
        self.config = copy.deepcopy(config)
        self.device = torch.device(device)
        a = config['agent']
        # Constructing the author's environment consumes RNG. Inference setup
        # must not change the caller's training or evaluation random stream.
        with independent_randomness(0):
            env = Env(a['defender_num'], a['boid_state'], a['form_reward'])
            actor_class = networks.ActorAdap if a['adaptive'] else networks.ActorSAC
            self.actor = actor_class(env.feature1_dim, env.feature2_dim,
                env.action_dim + int(a['adaptive']), config['rl']['hidden_dim'], 1.).to(self.device)
        self.actor.load_state_dict(weights, strict=True)
        self.actor.eval()
        if not all(torch.isfinite(t).all() for t in self.actor.state_dict().values()):
            raise ValueError('Actor checkpoint contains nonfinite tensors')
        self.state_dim = env.state_dim

    def choose_action(self, state, deterministic=False):
        values = np.asarray(state)
        if values.ndim != 2 or values.shape[1] != self.state_dim or not np.isfinite(values).all():
            raise ValueError('Input must be finite vessel-by-native-observation data')
        with torch.inference_mode():
            action, _ = self.actor(torch.as_tensor(values, dtype=torch.float32, device=self.device),
                                   deterministic, False)
        result = action.cpu().numpy()
        if not np.isfinite(result).all():
            raise FloatingPointError('Nonfinite policy action')
        return result


def load_policy(path, *, device='cpu'):
    """Return (policy, config, actual training step) without constructing a learner."""
    saved = torch.load(Path(path), map_location='cpu', weights_only=False)
    if not isinstance(saved, dict):
        raise ValueError('Expected a native checkpoint dictionary')
    if saved.get('schema') == SCHEMA:
        if saved.get('upstream') != LOCK or saved.get('implementation') != implementation():
            raise ValueError('Full checkpoint belongs to different native source or learning semantics')
        weights = saved['learner']['actor']
    elif saved.get('schema') == 'native-arboids-actor-v1':
        if saved.get('source') != LOCK:
            raise ValueError('Exported actor belongs to different author source')
        weights = saved['actor']
    else:
        raise ValueError('Expected a full native training checkpoint or its actor.pt export')
    config = saved['config']
    steps = saved['steps']
    if type(steps) is not int or steps < 0:
        raise ValueError('Invalid actual training-step counter')
    return ActorPolicy(config, weights, device=device), copy.deepcopy(config), steps
