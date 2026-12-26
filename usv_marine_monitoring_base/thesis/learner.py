"""Conventional critic warm-up for the unchanged task-adapted SAC networks.

An initially untrained critic has almost no useful action gradient. Updating a
BC-initialized Decision against it immediately can let entropy updates destabilize the
initial policy before the value function has fitted physical returns. This
learner delays actor/temperature updates for a declared number of genuine critic
updates; it never constrains a learned mixing weight or changes task rewards.
"""
from __future__ import annotations
import torch
from torch.nn import functional as F
from control.sac import SharedSAC


class WarmupSAC(SharedSAC):
    def __init__(self, settings):
        super().__init__(settings)
        self.actor_delay = int(settings.get('critic_updates_before_actor', 0))
        if self.actor_delay < 0:
            raise ValueError('Critic warm-up must be nonnegative')
        self.actor_updates = 0

    def update(self, batch):
        if self.updates >= self.actor_delay:
            result = super().update(batch)
            self.actor_updates += 1
            return {**result, 'actor_updated': True, 'actor_updates': self.actor_updates}
        state, joint, reward, successor, terminal = batch
        joint = self._joint_for_mode(joint)
        with torch.no_grad():
            action, decision_logp, adapter_logp = self.actor.sample_components(successor)
            action = self._joint_for_mode(action)
            q1, q2 = self.target(successor, action)
            alpha = self.log_alpha.detach().exp()
            adapter_alpha = (self.log_adapter_alpha.detach().exp()
                             if self.log_adapter_alpha is not None else 0.)
            target = reward + self.gamma*(1.-terminal)*(torch.minimum(q1,q2)
                      - alpha*decision_logp - adapter_alpha*adapter_logp)
        q1,q2 = self.critic(state,joint)
        loss = F.mse_loss(q1,target)+F.mse_loss(q2,target)
        self.critic_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(),self.grad_clip,error_if_nonfinite=True)
        self.critic_optimizer.step()
        with torch.no_grad():
            for source,target_parameter in zip(self.critic.parameters(),self.target.parameters()):
                target_parameter.lerp_(source,self.tau)
        self.updates += 1
        return {'critic_loss':float(loss.detach()),'actor_updated':False,'actor_updates':self.actor_updates,
                'alpha':float(self.log_alpha.detach().exp()),'phase':'critic_warmup'}

    def training_state(self):
        return {**super().training_state(),'actor_updates':self.actor_updates,
                'critic_updates_before_actor':self.actor_delay}

    def restore(self,state):
        if state.get('critic_updates_before_actor') != self.actor_delay:
            raise ValueError('Cannot change the actor warm-up contract on resume')
        super().restore(state)
        self.actor_updates=int(state['actor_updates'])
        if self.actor_updates != max(0,self.updates-self.actor_delay):
            raise ValueError('Actor and critic update counters disagree')
