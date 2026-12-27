"""The author's float64, per-vessel ring buffer with complete save/restore."""
from __future__ import annotations
import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, state_dim: int, action_dim: int, capacity: int = 1_000_000):
        if min(state_dim, action_dim, capacity) < 1:
            raise ValueError('Positive replay dimensions and capacity required')
        self.max_size, self.count, self.size = int(capacity), 0, 0
        self.s = np.zeros((capacity, state_dim))
        self.a = np.zeros((capacity, action_dim))
        self.r = np.zeros(capacity)
        self.s_ = np.zeros((capacity, state_dim))
        self.dw = np.zeros(capacity)

    def store(self, s, a, r, successor, terminal):
        if np.shape(s) != self.s.shape[1:] or np.shape(successor) != self.s.shape[1:]:
            raise ValueError('Replay observation shape mismatch')
        if np.shape(a) != self.a.shape[1:] or terminal not in (False, True, 0, 1):
            raise ValueError('Replay action shape or terminal mismatch')
        if not all(np.isfinite(x).all() for x in (s, a, r, successor)):
            raise FloatingPointError('Nonfinite replay transition')
        for array, value in zip((self.s, self.a, self.r, self.s_, self.dw), (s, a, r, successor, terminal)):
            array[self.count] = value
        self.count = (self.count + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size, device=torch.device('cpu')):
        if self.size == 0 or batch_size < 1:
            raise ValueError('Cannot sample an empty replay or nonpositive batch')
        # Upstream sampling is WITH replacement. Do not replace with permutation.
        index = np.random.choice(self.size, size=batch_size)
        values = [torch.tensor(x[index], dtype=torch.float, device=device)
                  for x in (self.s, self.a, self.r, self.s_, self.dw)]
        return values[0], values[1], values[2].unsqueeze(-1), values[3], values[4].unsqueeze(-1)

    def state_dict(self):
        return {'capacity': self.max_size, 'count': self.count, 'size': self.size,
                **{name: getattr(self, name)[:self.size].copy() for name in ('s', 'a', 'r', 's_', 'dw')}}

    def load_state_dict(self, state):
        size, count = int(state['size']), int(state['count'])
        if state['capacity'] != self.max_size or not 0 <= size <= self.max_size:
            raise ValueError('Replay capacity/size mismatch')
        if not 0 <= count < self.max_size or (size < self.max_size and count != size):
            raise ValueError('Invalid replay write pointer')
        for name in ('s', 'a', 'r', 's_', 'dw'):
            array = getattr(self, name)
            value = np.asarray(state[name])
            if value.shape != array[:size].shape or not np.isfinite(value).all():
                raise ValueError(f'Invalid replay array: {name}')
            array[:size] = value
        self.size, self.count = size, count
