"""HeteroMRTA REINFORCE update, not a score-based coalition assignment wrapper.

The objective, Adam, gradient clipping and StepLR match the original driver.
Microbatches accumulate the FULL 2048-sample mean loss before one optimizer step;
they reduce memory use, not the training batch or update frequency.
"""
from __future__ import annotations
import copy
import math
import torch
from torch.distributions import Categorical
from .source import load_native


class Reinforce:
    def __init__(self, *, device='cpu', micro_batch=64):
        parameters, Network, _, _ = load_native()
        cfg = parameters.TrainParams
        if type(micro_batch) is not int or micro_batch < 1:
            raise ValueError('micro_batch must be a positive integer')
        self.device = torch.device(device)
        self.micro_batch = micro_batch
        self.batch_size = cfg.BATCH_SIZE
        self.network = Network(cfg.AGENT_INPUT_DIM, cfg.TASK_INPUT_DIM, cfg.EMBEDDING_DIM).to(self.device)
        self.baseline = Network(cfg.AGENT_INPUT_DIM, cfg.TASK_INPUT_DIM, cfg.EMBEDDING_DIM).to(self.device)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=cfg.LR)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=cfg.DECAY_STEP, gamma=.98)
        self.updates = self.update_cycles = 0
        self.spec = {'agent_dim':cfg.AGENT_INPUT_DIM, 'task_dim':cfg.TASK_INPUT_DIM,
                     'embedding':cfg.EMBEDDING_DIM, 'batch_size':cfg.BATCH_SIZE,
                     'learning_rate':cfg.LR, 'decay_step':cfg.DECAY_STEP, 'gamma':.98,
                     'gradient_clip':100., 'micro_batch':micro_batch}

    def update(self, rows):
        if set(rows) != set(range(7)) or any(len(v) != self.batch_size for v in rows.values()):
            raise ValueError(f'Exactly {self.batch_size} aligned native decision rows are required')
        self.network.train()
        self.optimizer.zero_grad()
        loss_sum = entropy_sum = advantage_sum = 0.
        for start in range(0, self.batch_size, self.micro_batch):
            end = min(self.batch_size, start+self.micro_batch)
            agents = torch.stack(rows[0][start:end]).to(self.device)
            tasks = torch.stack(rows[1][start:end]).to(self.device)
            actions = torch.stack(rows[2][start:end]).flatten().to(self.device)
            masks = torch.stack(rows[3][start:end]).to(self.device)
            indices = torch.stack(rows[5][start:end]).to(self.device)
            advantages = torch.stack(rows[6][start:end]).flatten().to(self.device)
            if not all(torch.isfinite(x).all() for x in (agents, tasks, advantages)):
                raise FloatingPointError('Nonfinite native decision or advantage')
            if masks.bool().all(dim=-1).any():
                raise ValueError('A training decision cannot mask every action')
            if masks.bool().gather(1, actions.long().unsqueeze(1)).any():
                raise ValueError('Collected action is masked by its own decision state')
            probs, _ = self.network(tasks, agents, masks, indices)
            distribution = Categorical(probs)
            # Full-batch mean, not a mean per microbatch. No entropy bonus is
            # added: the upstream driver reports entropy but optimizes REINFORCE.
            contribution = -(distribution.log_prob(actions) * advantages.detach()).sum() / self.batch_size
            if not torch.isfinite(contribution):
                raise FloatingPointError('Nonfinite REINFORCE loss')
            contribution.backward()
            loss_sum += float(contribution.detach())
            entropy_sum += float(distribution.entropy().sum().detach()) / self.batch_size
            advantage_sum += float(advantages.sum()) / self.batch_size
        grad_norm = torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=100., norm_type=2,
                                                   error_if_nonfinite=True)
        self.optimizer.step()
        if not all(torch.isfinite(p).all() for p in self.network.parameters()):
            raise FloatingPointError('Nonfinite trained network')
        self.updates += 1
        return {'update':self.updates, 'training_batch':self.batch_size, 'loss':loss_sum,
                'entropy':entropy_sum, 'gradient_norm':float(grad_norm), 'mean_advantage':advantage_sum,
                'learning_rate':self.optimizer.param_groups[0]['lr']}

    def finish_update_cycle(self):
        self.scheduler.step()
        self.update_cycles += 1

    def state_dict(self):
        return {'spec':copy.deepcopy(self.spec), 'network':self.network.state_dict(),
                'baseline':self.baseline.state_dict(), 'optimizer':self.optimizer.state_dict(),
                'scheduler':self.scheduler.state_dict(), 'updates':self.updates,
                'update_cycles':self.update_cycles}

    def load_state_dict(self, state):
        if state['spec'] != self.spec:
            raise ValueError('Native learning configuration changed on resume')
        self.network.load_state_dict(state['network'], strict=True)
        self.baseline.load_state_dict(state['baseline'], strict=True)
        self.scheduler.load_state_dict(state['scheduler'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.updates, self.update_cycles = int(state['updates']), int(state['update_cycles'])
        if min(self.updates,self.update_cycles) < 0 or self.update_cycles > self.updates:
            raise ValueError('Invalid native learner counters')
