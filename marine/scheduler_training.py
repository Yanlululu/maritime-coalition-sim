"""On-policy POMO/REINFORCE over REAL marine episodes with a frozen lower policy.

Reuse: HeteroMRTA's full AttentionNet and sequential conditioned decisions.
Adaptation: maritime tokens/masks, complete-coalition dispatch, physical release,
episode returns and on-policy group updates. No assumed task service time.
"""
from __future__ import annotations
import copy
from pathlib import Path
import random
import numpy as np
import torch
from torch.distributions import Categorical
from core.training import rng_state,restore_rng,atomic_save,independent_randomness
from .config import MarineConfig
from .allocation import attention_network,SequentialAllocator
from .world import MarineWorld,generate_scene
from .runner import EpisodeRunner
from .training import source_signature,write_json,digest,runtime,load_policy,rule_identity,execution_signature,stop_at_boundary


def mission_return(world):
    cfg=world.config; a=cfg.allocation
    return (a.reward_completion*float(world.completed.mean())-a.reward_time*world.time/cfg.task.deadline
            -a.reward_collision*float(world.reason=='collision'))


class SchedulerTrainer:
    def __init__(self,config,*,lower=None,seed=41,device='cpu',threads=1):
        config.validate(); self.config=copy.deepcopy(config); self.seed=seed
        self.learning_source=source_signature()
        if threads<1 or seed<0: raise ValueError('Invalid seed/threads')
        self.device=torch.device(device); self.threads=threads
        torch.set_num_threads(threads); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        self.rng=np.random.default_rng(seed)
        self.lower,self.lower_mode=None,'boids'; self.lower_id=rule_identity(config)
        if lower:
            self.lower,lower_config,meta=load_policy(lower,device)
            if lower_config.control_contract()!=config.control_contract(): raise ValueError('Lower policy and allocation task configurations differ')
            if not meta['trained']: raise ValueError('Cannot silently use an untrained lower controller')
            self.lower_mode=meta['mode']; self.lower_id=meta['policy_id']
        self.network=attention_network(config.allocation.embedding_dim,self.device)
        self.optimizer=torch.optim.Adam(self.network.parameters(),lr=config.allocation.learning_rate)
        self.groups=self.updates=0; self.pending=[]; self.history=[]

    def collect_group(self):
        cfg=self.config
        sizes=[s for s in cfg.scenario.sizes if s[1]>1]
        if not sizes: raise ValueError('Scheduling training requires multi-target scenes')
        size=sizes[int(self.rng.integers(len(sizes)))]; seed=int(self.rng.integers(2**31))+cfg.scenario.train_seed
        scene=generate_scene(cfg,seed,size=size,split='train')
        episodes=[]; returns=[]; summaries=[]
        for _ in range(cfg.allocation.pomo):
            w=MarineWorld(cfg,scene)
            allocator=SequentialAllocator(self.network,device=self.device,stochastic=True,rng=self.rng)
            summary,_=EpisodeRunner(w,self.lower,self.lower_mode,allocator).run()
            episodes.append(allocator.decisions); returns.append(mission_return(w)); summaries.append(summary)
        baseline=float(np.mean(returns))
        for records,value in zip(episodes,returns):
            self.pending.append({'records':records,'advantage':value-baseline,'return':value})
        self.groups+=1
        row={'group':self.groups,'scene_seed':seed,'pomo':cfg.allocation.pomo,'returns':returns,
             'decisions':sum(map(len,episodes)),'safe_successes':sum(s['safe_success'] for s in summaries),
             'summaries':summaries}
        self.history.append(row)
        if self.groups%cfg.allocation.groups_per_update==0 or self.groups==cfg.allocation.groups: row['update']=self.update()
        return row

    def update(self):
        if not self.pending: raise ValueError('No on-policy trajectories')
        # Each trajectory contributes the SUM of its decision log-probabilities;
        # normalize over trajectories, not variable trajectory lengths.
        rows=[(record,episode['advantage']) for episode in self.pending for record in episode['records']]
        count=len(self.pending); cfg=self.config.allocation
        self.optimizer.zero_grad(); loss_value=0.
        for start in range(0,len(rows),cfg.micro_batch):
            chunk=rows[start:start+cfg.micro_batch]
            tasks=torch.as_tensor(np.stack([r['tasks'] for r,_ in chunk]),device=self.device)
            boats=torch.as_tensor(np.stack([r['boats'] for r,_ in chunk]),device=self.device)
            masks=torch.as_tensor(np.stack([r['mask'] for r,_ in chunk]),device=self.device)[:,None,:]
            query=torch.tensor([[[r['uid']]] for r,_ in chunk],device=self.device)
            actions=torch.tensor([r['action'] for r,_ in chunk],device=self.device)
            advantages=torch.tensor([v for _,v in chunk],dtype=torch.float32,device=self.device)
            p,_=self.network(tasks,boats,masks,query)
            loss=-(Categorical(p).log_prob(actions)*advantages).sum()/count
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite scheduling loss')
            loss.backward(); loss_value+=float(loss.detach())
        norm=torch.nn.utils.clip_grad_norm_(self.network.parameters(),cfg.gradient_clip,error_if_nonfinite=True)
        self.optimizer.step(); self.updates+=1
        result={'updates':self.updates,'trajectories':count,'decisions':len(rows),'loss':loss_value,
                'gradient_norm':float(norm),'advantage_std':float(np.std([e['advantage'] for e in self.pending]))}
        self.pending=[]
        return result

    def state_dict(self):
        if source_signature()!=self.learning_source:
            raise RuntimeError('Learning source changed during scheduling run')
        return {'schema':'marine-allocation-training-v2','config':self.config.to_dict(),'seed':self.seed,
                'runtime':runtime(self.device,self.threads),'source_signature':source_signature(),'lower_id':self.lower_id,
                'execution_signature':execution_signature(allocation=True),
                'groups':self.groups,'updates':self.updates,'network':self.network.state_dict(),
                'optimizer':self.optimizer.state_dict(),'pending':copy.deepcopy(self.pending),'history':copy.deepcopy(self.history),
                'rng':rng_state(),'local_rng':copy.deepcopy(self.rng.bit_generator.state)}

    def restore(self,state):
        if state.get('schema')!='marine-allocation-training-v2' or state['config']!=self.config.to_dict() or state['lower_id']!=self.lower_id or state['seed']!=self.seed:
            raise ValueError('Scheduling resume configuration or lower controller changed')
        if state['runtime']!=runtime(self.device,self.threads) or state['source_signature']!=source_signature():
            raise ValueError('Scheduling resume numerical environment/source changed')
        self.network.load_state_dict(state['network']); self.optimizer.load_state_dict(state['optimizer'])
        self.groups,self.updates=state['groups'],state['updates']; self.pending=copy.deepcopy(state['pending']); self.history=copy.deepcopy(state['history'])
        self.rng.bit_generator.state=copy.deepcopy(state['local_rng']); restore_rng(state['rng'])

    def save(self,out):
        out=Path(out); out.mkdir(parents=True,exist_ok=True)
        atomic_save(self.state_dict(),out/'latest.pt')
        atomic_save({'schema':'marine-allocation-actor-v2','config':self.config.to_dict(),'groups':self.groups,
                     'updates':self.updates,'lower_id':self.lower_id,'network':self.network.state_dict(),
                     'source_signature':source_signature(),'execution_signature':execution_signature(allocation=True)},out/'actor.pt')


def load_allocator(path,*,config,lower_id,device='cpu'):
    state=torch.load(path,map_location='cpu',weights_only=False)
    if state.get('schema') not in ('marine-allocation-training-v2','marine-allocation-actor-v2'):
        raise ValueError('Not a marine allocation checkpoint')
    if state.get('execution_signature')!=execution_signature(allocation=True):
        raise ValueError('Scheduling checkpoint belongs to changed physical or allocation semantics')
    saved_config=MarineConfig.from_dict(state['config'])
    if saved_config.allocation_contract()!=config.allocation_contract() or state['lower_id']!=lower_id:
        raise ValueError('Allocation policy belongs to a different task or lower controller')
    if state['updates']<1: raise ValueError('Allocation policy has not undergone any training updates')
    net=attention_network(config.allocation.embedding_dim,device); net.load_state_dict(state['network']); net.eval()
    return lambda:SequentialAllocator(net,device=device)


def train_scheduler(config,out,*,lower=None,seed=41,device='cpu',threads=1,stop_at=None,resume=None):
    out=Path(out)
    if out.exists(): raise FileExistsError('Use a new scheduler training segment directory')
    trainer=SchedulerTrainer(config,lower=lower,seed=seed,device=device,threads=threads)
    if resume: trainer.restore(torch.load(resume,map_location='cpu',weights_only=False))
    end=config.allocation.groups if stop_at is None else stop_at
    if not trainer.groups<end<=config.allocation.groups: raise ValueError('Invalid declared group stop point')
    out.mkdir(parents=True)
    write_json(out/'protocol.json',{'config':config.to_dict(),'lower_id':trainer.lower_id,'seed':seed,
               'stop_at':end,'source_signature':source_signature(),'parent_sha256':digest(resume) if resume else None})
    with stop_at_boundary() as interruption, (out/'training.jsonl').open('w') as f:
        while trainer.groups<end and interruption['signal'] is None:
            row=trainer.collect_group(); f.write(__import__('json').dumps(row)+'\n'); f.flush(); trainer.save(out)
    # Do not prematurely update partial groups at a segment boundary: otherwise
    # split runs would change the declared optimizer trajectory.
    report={'groups':trainer.groups,'updates':trainer.updates,'pending_trajectories':len(trainer.pending),
            'declared_budget_groups':config.allocation.groups,'declared_budget_executed':trainer.groups==config.allocation.groups,'lower_id':trainer.lower_id,
            'performance_validated':False,'history':trainer.history,
            'requested_stop_at':end,'segment_complete':trainer.groups==end,
            'interrupted_by_signal':interruption['signal']}
    write_json(out/'training.json',report)
    return report
