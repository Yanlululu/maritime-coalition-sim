"""Sequential, feasible marine coalition decisions using HeteroMRTA AttentionNet.

This is a task adaptation, not the native heterogeneous-task policy. No externally
given service durations or computed completion-time shortcuts enter execution.
Every choice updates a provisional assignment before the next observation. Partial
new coalitions are kept internal and are never dispatched below minimum size.
"""
from __future__ import annotations
import numpy as np
import torch
from torch.distributions import Categorical
from mrta.source import load_native

AGENT_DIM,TASK_DIM=14,12


def attention_network(embedding=128,device='cpu'):
    _,Network,_,_=load_native()
    return Network(AGENT_DIM,TASK_DIM,embedding).to(device)


def pending_members(world,draft,j):
    return np.r_[world.members(j),[i for i,t in draft.items() if t==j]].astype(int)


def feasible_mask(world,draft,uid,remaining):
    """Mask actions that could leave an incomplete new coalition at turn end."""
    t=world.config.task
    mask=np.ones(world.m+1,dtype=bool)
    for action in range(world.m+1):
        j=action-1
        if j>=0 and (world.completed[j] or len(pending_members(world,draft,j))>=t.max_members): continue
        proposed={**draft,uid:j}
        deficit=0
        for k in range(world.m):
            count=len(pending_members(world,proposed,k))
            if count and count<t.min_members: deficit+=t.min_members-count
        mask[action]=deficit>remaining
    if mask.all(): raise RuntimeError('Inconsistent sequential coalition feasibility')
    return mask


def allocation_features(world,draft):
    cfg=world.config; t=cfg.task
    boats=np.zeros((cfg.scenario.max_vessels,AGENT_DIM),dtype=np.float32)
    tasks=np.zeros((cfg.scenario.max_targets+1,TASK_DIM),dtype=np.float32)
    velocity=world.velocities()
    # First real token is idle: ensure padding is never confused with a zero pose.
    tasks[0,8]=1.; tasks[0,-1]=1.
    for i in range(world.n):
        j=draft.get(i,int(world.assignment[i])); target_delta=np.zeros(2) if j<0 else world.targets[j,:2]-world.state[i,:2]
        boats[i]=[*list(world.state[i,:2]/100),*list(velocity[i]/5),np.sin(world.state[i,2]),np.cos(world.state[i,2]),
                  world.state[i,3]/5,world.state[i,4]/5,world.state[i,5],*list(target_delta/100),
                  float(j>=0),float(i in draft),1.]
    for j in range(world.m):
        _,_,gap=world.metrics(j)
        tasks[j+1]=[*list(world.targets[j,:2]/100),*list(world.target_velocity[j]/5),world.hold[j]/t.hold_seconds,
                    gap/(2*np.pi),len(pending_members(world,draft,j))/t.max_members,
                    float(len(world.members(j))>0),float(world.completed[j]),max(0,1-world.time/t.deadline),
                    t.min_members/t.max_members,1.]
    return boats,tasks


class SequentialAllocator:
    def __init__(self,network,*,device='cpu',stochastic=False,rng=None):
        self.network=network; self.device=torch.device(device); self.stochastic=stochastic
        self.rng=rng if rng is not None else np.random.default_rng(0)
        self.decisions=[]

    def plan(self,world):
        queue=np.flatnonzero(world.assignment<0).tolist()
        if self.stochastic: self.rng.shuffle(queue)
        draft={}; records=[]
        for index,uid in enumerate(queue):
            boats,tasks=allocation_features(world,draft)
            mask=np.ones(world.config.scenario.max_targets+1,dtype=bool)
            mask[:world.m+1]=feasible_mask(world,draft,uid,len(queue)-index-1)
            with torch.no_grad():
                probabilities,_=self.network(torch.as_tensor(tasks,device=self.device)[None],
                    torch.as_tensor(boats,device=self.device)[None],torch.as_tensor(mask,device=self.device)[None,None],
                    torch.tensor([[[uid]]],device=self.device))
                if not torch.isfinite(probabilities).all(): raise FloatingPointError('Nonfinite marine allocation probabilities')
                action=int(Categorical(probabilities).sample().item()) if self.stochastic else int(probabilities.argmax())
            if mask[action]: raise RuntimeError('Attention selected a masked dispatch')
            draft[uid]=action-1
            records.append({'boats':boats,'tasks':tasks,'mask':mask,'uid':uid,'action':action,'time':world.time})
        plan={j:[i for i,k in draft.items() if k==j] for j in range(world.m)}
        plan={j:ids for j,ids in plan.items() if ids}
        self.decisions.extend(records)
        return plan


class GreedyAllocator:
    """Distance and fixed-size reference, not a learned or proposed scheduler."""
    def __init__(self,crew_size=None,reinforcement=False):
        self.crew_size=crew_size; self.reinforcement=reinforcement

    def plan(self,world):
        t=world.config.task; count=self.crew_size or t.min_members
        if not t.min_members<=count<=t.max_members: raise ValueError('Invalid greedy crew size')
        idle=set(np.flatnonzero(world.assignment<0).tolist()); plan={}
        # Recompute closest viable coalition after each complete assignment.
        pending=[j for j in range(world.m) if not world.completed[j] and not len(world.members(j))]
        while len(idle)>=count and pending:
            candidates=[]
            for j in pending:
                crew=sorted(idle,key=lambda i:(np.linalg.norm(world.state[i,:2]-world.targets[j,:2]),i))[:count]
                candidates.append((sum(np.linalg.norm(world.state[i,:2]-world.targets[j,:2]) for i in crew),j,crew))
            _,j,crew=min(candidates)
            plan[j]=crew; idle.difference_update(crew); pending.remove(j)
        if self.reinforcement and idle:
            active=[j for j in range(world.m) if len(world.members(j)) and not world.completed[j]]
            for i in sorted(idle):
                candidates=[j for j in active if len(world.members(j))+len(plan.get(j,[]))<t.max_members]
                if candidates:
                    j=min(candidates,key=lambda k:np.linalg.norm(world.state[i,:2]-world.targets[k,:2]))
                    plan.setdefault(j,[]).append(i)
        return plan
