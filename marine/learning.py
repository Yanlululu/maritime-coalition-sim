"""Full ARBoids-derived networks and SAC for the marine observation contract.

Upstream branch encoders, Decision, conditional deterministic Adapter, twin Q
and hidden widths are retained. Changes: masked physical entity rows, versioned
marine features and elapsed-time discounts. Native experiments stay unchanged.
"""
from __future__ import annotations
from dataclasses import asdict
import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Normal
from core.source import load_native
from core.sac import SAC
from core.replay import ReplayBuffer
from .observation import spec


def masked_embedding(layer, x, shape):
    rows=x[:,shape.offset:shape.offset+shape.entities*shape.entity].reshape(-1,shape.entities,shape.entity)
    mask=x[:,shape.offset+shape.entities*shape.entity:].unsqueeze(-1)
    value=F.leaky_relu(layer(rows.masked_fill(mask==0,0.)))
    return (value*mask).sum(1)/mask.sum(1).clamp_min(1.)


def entity_layer(width, shape):
    layer=nn.Linear(shape.entity,width//4)
    nn.init.orthogonal_(layer.weight,gain=.1); nn.init.zeros_(layer.bias)
    return layer


class Actor(nn.Module):
    def __init__(self, shape, width, adaptive):
        super().__init__(); native,_,_=load_native()
        cls=native.ActorAdap if adaptive else native.ActorSAC
        self.native=cls(shape.own,shape.context,3 if adaptive else 2,width)
        self.native.t1=entity_layer(width,shape)
        self.shape,self.adaptive=shape,adaptive

    def forward(self,x,deterministic=False,with_logprob=True):
        if x.ndim!=2 or x.shape[1]!=self.shape.dimension: raise ValueError('Marine Actor feature schema mismatch')
        n,s=self.native,self.shape
        h=torch.cat((F.leaky_relu(n.f1(x[:,:s.own])),F.leaky_relu(n.f2(x[:,s.own:s.offset])),
                     masked_embedding(n.t1,x,s)),dim=-1)
        h=F.leaky_relu(n.l2(F.leaky_relu(n.l1(h))))
        mean=n.mean_layer(h); logstd=n.log_std_layer(h).clamp(-20,2)
        distribution=Normal(mean,logstd.exp()); latent=mean if deterministic else distribution.rsample()
        logp=(distribution.log_prob(latent)-2*(np.log(2)-latent-F.softplus(-2*latent))).sum(-1,keepdim=True) if with_logprob else None
        action=torch.tanh(latent)
        if self.adaptive:
            rule=x[:,s.offset-2:s.offset]
            encoding=F.leaky_relu(n.a1(torch.cat((action,rule),-1)))
            weight=.5*(torch.tanh(n.adap_layer(torch.cat((encoding,h),-1)))+1.)
            action=torch.cat((action,weight),-1)
        return action,logp


class Critic(nn.Module):
    def __init__(self,shape,width,action_dim):
        super().__init__(); native,_,_=load_native()
        self.native=native.CriticSAC(shape.own,shape.context,action_dim,width)
        self.native.t1=entity_layer(width,shape); self.native.t2=entity_layer(width,shape)
        self.shape=shape

    def forward(self,x,a):
        n,s=self.native,self.shape
        if x.ndim!=2 or x.shape[1]!=s.dimension: raise ValueError('Marine Critic feature schema mismatch')
        first=torch.cat((F.leaky_relu(n.f1(x[:,:s.own])),F.leaky_relu(n.f2(x[:,s.own:s.offset])),
                         masked_embedding(n.t1,x,s),F.leaky_relu(n.a1(a))),-1)
        second=torch.cat((F.leaky_relu(n.f3(x[:,:s.own])),F.leaky_relu(n.f4(x[:,s.own:s.offset])),
                          masked_embedding(n.t2,x,s),F.leaky_relu(n.a2(a))),-1)
        return n.l3(F.leaky_relu(n.l2(F.leaky_relu(n.l1(first))))),n.l6(F.leaky_relu(n.l5(F.leaky_relu(n.l4(second)))))


class MarineReplay(ReplayBuffer):
    def __init__(self,state_dim,action_dim,capacity):
        super().__init__(state_dim,action_dim,capacity)
        self.duration=np.zeros(capacity)

    def store_timed(self,s,a,r,successor,terminal,duration):
        if not np.isfinite(duration) or duration<0 or (duration==0 and not terminal):
            raise ValueError('Zero elapsed time is valid only for an immediate physical terminal')
        pointer=self.count
        super().store(s,a,r,successor,terminal)
        self.duration[pointer]=duration

    def sample_timed(self,batch,device):
        if self.size<1: raise ValueError('Empty replay')
        ids=np.random.choice(self.size,size=batch)
        values=[torch.as_tensor(x[ids],dtype=torch.float32,device=device) for x in
                (self.s,self.a,self.r,self.s_,self.dw,self.duration)]
        return values[0],values[1],values[2][:,None],values[3],values[4][:,None],values[5][:,None]

    def state_dict(self): return {**super().state_dict(),'duration':self.duration[:self.size].copy()}

    def load_state_dict(self,state):
        super().load_state_dict(state)
        value=np.asarray(state['duration'])
        if value.shape!=(self.size,) or not np.isfinite(value).all() or np.any(value<0) or np.any((value==0)&(self.dw[:self.size]!=1)): raise ValueError('Invalid replay durations')
        self.duration[:self.size]=value


class MarineSAC(SAC):
    def __init__(self,config,mode='fusion',device='cpu'):
        if mode not in ('fusion','sac','residual'): raise ValueError('Unknown learning mode')
        self.device=torch.device(device); self.shape=spec(config,mode); l=config.learning
        self.adaptive=mode=='fusion'; self.mode=mode
        self.batch_size=l.batch_size; self.gamma=l.gamma; self.tau=l.tau
        self.control_dt=config.physics.control_dt
        self.target_entropy=l.target_entropy
        self.spec={'task_schema':config.schema,'mode':mode,'observation':asdict(self.shape),
                   'learning':asdict(l),'control_dt':self.control_dt}
        self.actor=Actor(self.shape,l.hidden_dim,self.adaptive).to(self.device)
        self.critic=Critic(self.shape,l.hidden_dim,3 if self.adaptive else 2).to(self.device)
        self.critic_target=copy.deepcopy(self.critic)
        self.actor_optimizer=torch.optim.Adam(self.actor.parameters(),lr=l.learning_rate,eps=1e-5)
        self.critic_optimizer=torch.optim.Adam(self.critic.parameters(),lr=l.learning_rate,eps=1e-5)
        self.log_alpha=torch.tensor([np.log(l.initial_alpha)],dtype=torch.float32,requires_grad=True)
        self.alpha=self.log_alpha.exp().to(self.device)
        self.alpha_optimizer=torch.optim.Adam([self.log_alpha],lr=l.learning_rate)
        self.updates=0

    def learn(self,replay):
        s,a,r,nxt,terminal,duration=replay.sample_timed(self.batch_size,self.device)
        with torch.no_grad():
            proposed,logp=self.actor(nxt)
            q1,q2=self.critic_target(nxt,proposed)
            discount=self.gamma**(duration/self.control_dt)
            target=r+discount*(1-terminal)*(torch.minimum(q1,q2)-self.alpha*logp)
        q1,q2=self.critic(s,a)
        critic_loss=F.mse_loss(q1,target)+F.mse_loss(q2,target)
        if not torch.isfinite(critic_loss): raise FloatingPointError('Nonfinite marine Q loss')
        self.critic_optimizer.zero_grad(); critic_loss.backward(); self.critic_optimizer.step()
        for p in self.critic.parameters(): p.requires_grad_(False)
        try:
            proposed,logp=self.actor(s); q1,q2=self.critic(s,proposed)
            actor_loss=(self.alpha.detach()*logp-torch.minimum(q1,q2)).mean()
            if not torch.isfinite(actor_loss): raise FloatingPointError('Nonfinite marine policy loss')
            self.actor_optimizer.zero_grad(); actor_loss.backward(); self.actor_optimizer.step()
        finally:
            for p in self.critic.parameters(): p.requires_grad_(True)
        alpha_loss=-(self.log_alpha.exp()*(logp.detach().cpu()+self.target_entropy)).mean()
        self.alpha_optimizer.zero_grad(); alpha_loss.backward(); self.alpha_optimizer.step()
        self.alpha=self.log_alpha.exp().to(self.device)
        with torch.no_grad():
            for p,q in zip(self.critic.parameters(),self.critic_target.parameters()): q.lerp_(p,self.tau)
        if not all(torch.isfinite(p).all() for module in (self.actor,self.critic) for p in module.parameters()):
            raise FloatingPointError('Nonfinite marine model weights')
        self.updates+=1
        return {'updates':self.updates,'critic_loss':float(critic_loss.detach()),'actor_loss':float(actor_loss.detach()),
                'alpha':float(self.alpha.detach()),'alpha_loss':float(alpha_loss.detach())}
