"""Complete SAC update matched numerically to the pinned author's policy/SAC.py.

Changes are checkpointing, diagnostic returns and validation only. Networks,
initialization, Adam eps, loss reductions, entropy convention and update order
are unchanged. The author's deterministic Adapter has no extra entropy term.
"""
from __future__ import annotations
import copy
import numpy as np
import torch
from torch.nn import functional as F
from .source import load_native


class SAC:
    def __init__(self, settings, feature1_dim, feature2_dim, action_dim, *, adaptive=False, device='cpu'):
        networks, _, _ = load_native()
        self.device = torch.device(device)
        self.batch_size = int(settings['batch_size'])
        self.gamma, self.tau = float(settings['GAMMA']), float(settings['TAU'])
        self.adaptive = bool(adaptive)
        width, lr = int(settings['hidden_dim']), float(settings['learning_rate'])
        self.spec = {'feature1_dim': feature1_dim, 'feature2_dim': feature2_dim,
                     'action_dim': action_dim, 'adaptive': self.adaptive, 'settings': copy.deepcopy(settings)}
        # Intentionally retain upstream target_entropy=-3 for ActorAdap, even
        # though its log density contains only its two Gaussian decisions.
        # An alternative -2 convention would be a DIFFERENT experiment.
        self.target_entropy = -action_dim
        self.log_alpha = torch.zeros(1, requires_grad=True)  # same CPU temperature as upstream
        self.alpha = self.log_alpha.exp().to(self.device)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=lr)
        actor = networks.ActorAdap if adaptive else networks.ActorSAC
        self.actor = actor(feature1_dim, feature2_dim, action_dim, width, 1.).to(self.device)
        self.critic = networks.CriticSAC(feature1_dim, feature2_dim, action_dim, width).to(self.device)
        self.critic_target = copy.deepcopy(self.critic)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr, eps=1e-5)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr, eps=1e-5)
        self.updates = 0

    def choose_action(self, state, deterministic=False):
        with torch.no_grad():
            state = torch.tensor(state, dtype=torch.float, device=self.device)
            action, _ = self.actor(state, deterministic, False)
            result = action.cpu().numpy()
        if not np.isfinite(result).all():
            raise FloatingPointError('Nonfinite actor action')
        return result

    def learn(self, replay):
        state, action, reward, successor, terminal = replay.sample(self.batch_size, self.device)
        with torch.no_grad():
            next_action, next_log_pi = self.actor(successor)
            q1, q2 = self.critic_target(successor, next_action)
            target = reward + self.gamma * (1 - terminal) * (torch.min(q1, q2) - self.alpha * next_log_pi)
        current1, current2 = self.critic(state, action)
        critic_loss = F.mse_loss(current1, target) + F.mse_loss(current2, target)
        if not torch.isfinite(critic_loss):
            raise FloatingPointError('Nonfinite critic loss')
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        for parameter in self.critic.parameters():
            parameter.requires_grad = False
        try:
            proposed, log_pi = self.actor(state)
            q1, q2 = self.critic(state, proposed)
            actor_loss = (self.alpha * log_pi - torch.min(q1, q2)).mean()
            if not torch.isfinite(actor_loss):
                raise FloatingPointError('Nonfinite actor loss')
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()
        finally:
            for parameter in self.critic.parameters():
                parameter.requires_grad = True
        log_pi = log_pi.to(torch.device('cpu'))
        alpha_loss = -(self.log_alpha.exp() * (log_pi + self.target_entropy).detach()).mean()
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()
        self.alpha = self.log_alpha.exp().to(self.device)
        for parameter, target_parameter in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_parameter.data.copy_(self.tau * parameter.data + (1. - self.tau) * target_parameter.data)
        self.updates += 1
        return {'update': self.updates, 'critic_loss': critic_loss.item(), 'actor_loss': actor_loss.item(),
                'alpha_loss': alpha_loss.item(), 'alpha': self.alpha.detach().item(),
                'target_q_mean': target.mean().item(), 'q_mean': torch.min(current1,current2).mean().item(),
                'log_probability_mean': log_pi.detach().mean().item()}

    def state_dict(self):
        return {'spec': copy.deepcopy(self.spec), 'updates': self.updates,
                'actor': self.actor.state_dict(), 'critic': self.critic.state_dict(),
                'target': self.critic_target.state_dict(), 'actor_optimizer': self.actor_optimizer.state_dict(),
                'critic_optimizer': self.critic_optimizer.state_dict(),
                'alpha_optimizer': self.alpha_optimizer.state_dict(), 'log_alpha': self.log_alpha.detach().clone()}

    def load_state_dict(self, state):
        if state['spec'] != self.spec:
            raise ValueError('Cannot resume with different network or SAC settings')
        self.actor.load_state_dict(state['actor'], strict=True)
        self.critic.load_state_dict(state['critic'], strict=True)
        self.critic_target.load_state_dict(state['target'], strict=True)
        self.actor_optimizer.load_state_dict(state['actor_optimizer'])
        self.critic_optimizer.load_state_dict(state['critic_optimizer'])
        self.alpha_optimizer.load_state_dict(state['alpha_optimizer'])
        with torch.no_grad():
            self.log_alpha.copy_(state['log_alpha'].cpu())
        self.alpha = self.log_alpha.exp().to(self.device)
        self.updates = int(state['updates'])
