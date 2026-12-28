"""Marine SAC training, held-out evaluation and complete in-flight recovery."""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
import random
import signal
from contextlib import contextmanager
import sys
import time
import numpy as np
import torch
from core.training import rng_state,restore_rng,independent_randomness,atomic_save
from .config import MarineConfig
from .world import MarineWorld,generate_scene
from .control import execute_policy,boids_actions
from .observation import observe,spec
from .learning import MarineSAC,MarineReplay,Actor
from .runner import EpisodeRunner,save_episode
from .allocation import GreedyAllocator


def source_signature():
    root=Path(__file__).parent
    names=('config.py','world.py','geometry.py','physics.py','control.py','observation.py','learning.py',
           'allocation.py','runner.py','training.py','scheduler_training.py')
    result={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in names}
    for n in ('core/source.py','core/sac.py','core/replay.py','core/training.py','mrta/source.py'):
        result[n]=hashlib.sha256((root.parent/n).read_bytes()).hexdigest()
    return result


def execution_signature(*, allocation=False):
    """Only inference/physics dependencies, not unrelated training drivers."""
    root=Path(__file__).parent
    names=['config.py','world.py','geometry.py','physics.py','control.py','observation.py','learning.py']
    external=['core/source.py','upstream.json']
    if allocation:
        names.append('allocation.py')
        external.extend(['mrta/source.py','mrta/upstream.json'])
    return {**{name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names},
            **{name:hashlib.sha256((root.parent/name).read_bytes()).hexdigest() for name in external}}


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def write_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(path)


def runtime(device,threads):
    return {'python':sys.version.split()[0],'torch':str(torch.__version__),'numpy':np.__version__,
            'device':str(device),'threads':int(threads)}


def policy_identity(weights,config,mode):
    """Identify the executed policy, not its particular checkpoint container."""
    h=hashlib.sha256(json.dumps({'mode':mode,'contract':config.control_contract()},
                               sort_keys=True,separators=(',',':')).encode())
    for name,tensor in sorted(weights.items()):
        value=tensor.detach().cpu().contiguous()
        h.update(json.dumps([name,str(value.dtype),list(value.shape)],separators=(',',':')).encode())
        h.update(value.view(torch.uint8).numpy().tobytes())
    return 'marine-policy-v2:'+h.hexdigest()


def rule_identity(config):
    data={'controller':'ring-boids-v1','execution':config.execution_contract()}
    return 'marine-rule-v2:'+hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()


@contextmanager
def stop_at_boundary():
    """SIGINT/SIGTERM request a checkpoint after the current atomic work unit.

    Never interrupt halfway through an optimizer update. The caller chooses a
    complete control step or a complete POMO group as its checkpoint boundary.
    A second signal retains the same request; force-kill still cannot be saved.
    """
    request={'signal':None}
    def handler(number, _frame):
        request['signal']=int(number)
    previous={number:signal.getsignal(number) for number in (signal.SIGINT,signal.SIGTERM)}
    try:
        for number in previous: signal.signal(number,handler)
        yield request
    finally:
        for number, handler_before in previous.items(): signal.signal(number,handler_before)


class Policy:
    def __init__(self,actor,device): self.actor,self.device=actor,torch.device(device)
    def choose_action(self,state,deterministic=True):
        with torch.no_grad():
            action,_=self.actor(torch.as_tensor(state,dtype=torch.float32,device=self.device),deterministic,False)
        return action.cpu().numpy()


def load_policy(path,device='cpu'):
    state=torch.load(path,map_location='cpu',weights_only=False)
    if state.get('schema') not in ('marine-control-training-v2','marine-control-actor-v2'):
        raise ValueError('Expected marine weights; native target-defense weights are not interchangeable')
    if state.get('execution_signature')!=execution_signature():
        raise ValueError('This marine checkpoint uses different physics, control or feature semantics')
    cfg=MarineConfig.from_dict(state['config']); mode=state['mode']
    actor=Actor(spec(cfg,mode),cfg.learning.hidden_dim,mode=='fusion').to(device)
    weights=state['agent']['actor'] if 'agent' in state else state['actor']
    identity=policy_identity(weights,cfg,mode)
    if state.get('policy_id')!=identity: raise ValueError('Checkpoint policy identity is inconsistent')
    actor.load_state_dict(weights,strict=True)
    actor.eval()
    return Policy(actor,device),cfg,{'steps':state['steps'],'mode':mode,'checkpoint_sha256':digest(path),
                                    'trained':state['updates']>0,'source_signature':state['source_signature'],'policy_id':identity}


def evaluate(config,*,mode='boids',agent=None,count=12,split='dev',allocator_factory=None,out=None,record=True):
    if count<1 or split not in ('dev','test'): raise ValueError('Explicit nontraining evaluation split required')
    root=config.scenario.dev_seed if split=='dev' else config.scenario.test_seed
    summaries=[]
    for i in range(count):
        size=config.scenario.sizes[i%len(config.scenario.sizes)]
        seed=root+i
        with independent_randomness(seed):
            w=MarineWorld(config,generate_scene(config,seed,size=size,split=split))
            allocator=allocator_factory() if allocator_factory else GreedyAllocator()
            summary,frames=EpisodeRunner(w,agent,mode,allocator).run(record=record and out is not None)
            if out is not None: save_episode(Path(out)/f'episode-{i:05d}',w,summary,frames)
            summaries.append(summary)
    result={'schema':'marine-evaluation-v1','mode':mode,'split':split,'count':count,
            'safe_successes':sum(s['safe_success'] for s in summaries),
            'collision_failures':sum(s['reason']=='collision' for s in summaries),
            'timeouts':sum(s['reason']=='timeout' for s in summaries),
            'completed_tasks':sum(s['completed_tasks'] for s in summaries),
            'task_count':sum(s['targets'] for s in summaries),'episodes':summaries,
            'success_time_mean':float(np.mean([s['time'] for s in summaries if s['safe_success']])) if any(s['safe_success'] for s in summaries) else None}
    if out is not None: write_json(Path(out)/'evaluation.json',result)
    return result


class ControlTrainer:
    def __init__(self,config,*,mode='fusion',seed=41,device='cpu',threads=1):
        config.validate()
        if threads<1 or seed<0: raise ValueError('Invalid seed/thread count')
        self.config=copy.deepcopy(config); self.mode=mode; self.seed=seed
        self.learning_source=source_signature()
        self.device=torch.device(device); self.threads=threads
        torch.set_num_threads(threads)
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        self.rng=np.random.default_rng(seed)
        self.agent=MarineSAC(config,mode,device)
        self.replay=MarineReplay(spec(config,mode).dimension,3 if mode=='fusion' else 2,config.learning.replay_capacity)
        self.steps=self.episodes=self.transitions=0; self.loss=None; self.episode_records=[]
        self.runner=None
        self.new_episode()

    def difficulty(self):
        budget=self.config.learning.curriculum_steps
        return 1. if budget==0 else min(1.,self.steps/budget)

    def new_episode(self):
        d=self.difficulty(); cfg=self.config
        available=[s for s in cfg.scenario.sizes if s[1]==1] if d<.6 else cfg.scenario.sizes
        if not available: available=cfg.scenario.sizes
        size=available[int(self.rng.integers(len(available)))]
        seed=int(self.rng.integers(0,2**31))+cfg.scenario.train_seed
        world=MarineWorld(cfg,generate_scene(cfg,seed,size=size,split='train',difficulty=d))
        self.runner=EpisodeRunner(world,self.agent,self.mode,GreedyAllocator())
        self.runner.dispatch_due()

    def step(self):
        w=self.runner.world
        if w.done: self.new_episode(); w=self.runner.world
        self.runner.dispatch_due()
        previous=w.assignment.copy(); active=np.flatnonzero(previous>=0)
        info=execute_policy(w,self.agent,mode=self.mode,explore=True,rng=self.rng,
                            random_actions=self.steps<self.config.learning.warm_steps)
        reward,terminal,elapsed=w.step(info['action'],max_dt=max(1e-9,self.runner.next_schedule-w.time))
        self.runner.dispatch_due()
        base=boids_actions(w) if self.mode!='sac' else None
        next_state=observe(w,self.mode,base)
        for i in active:
            ended=bool(terminal[i] or w.assignment[i]!=previous[i])
            self.replay.store_timed(info['observation'][i],info['joint'][i],reward[i],next_state[i],ended,elapsed)
        self.transitions+=len(active)
        self.steps+=1
        if self.steps>=self.config.learning.warm_steps and self.replay.size>=self.config.learning.batch_size:
            self.loss=self.agent.learn(self.replay)
        if w.done:
            self.episodes+=1; self.episode_records.append(w.summary())
        return self.loss

    def state_dict(self):
        if source_signature()!=self.learning_source:
            raise RuntimeError('Learning source changed during this run; cannot relabel old executions')
        return {'schema':'marine-control-training-v2','config':self.config.to_dict(),'mode':self.mode,
                'policy_id':policy_identity(self.agent.actor.state_dict(),self.config,self.mode),
                'execution_signature':execution_signature(),
                'seed':self.seed,'runtime':runtime(self.device,self.threads),'source_signature':source_signature(),
                'steps':self.steps,'episodes':self.episodes,'updates':self.agent.updates,'transitions':self.transitions,
                'agent':self.agent.state_dict(),'replay':self.replay.state_dict(),
                'world':self.runner.world.snapshot(),'next_schedule':self.runner.next_schedule,
                'rng':rng_state(),'local_rng':copy.deepcopy(self.rng.bit_generator.state),
                'loss':self.loss,'episode_records':copy.deepcopy(self.episode_records)}

    def restore(self,state):
        if state.get('schema')!='marine-control-training-v2' or state['config']!=self.config.to_dict() or state['mode']!=self.mode or state['seed']!=self.seed:
            raise ValueError('Resume task/algorithm configuration mismatch')
        if state['source_signature']!=source_signature() or state['runtime']!=runtime(self.device,self.threads):
            raise ValueError('Exact resume requires unchanged learning source and numerical environment')
        self.agent.load_state_dict(state['agent']); self.replay.load_state_dict(state['replay'])
        world=MarineWorld(self.config,state['world']['scene']); world.restore(state['world'])
        self.runner=EpisodeRunner(world,self.agent,self.mode,GreedyAllocator()); self.runner.next_schedule=state['next_schedule']
        self.steps=state['steps']; self.episodes=state['episodes']; self.loss=state['loss']; self.transitions=state['transitions']
        self.episode_records=copy.deepcopy(state['episode_records'])
        self.rng.bit_generator.state=copy.deepcopy(state['local_rng']); restore_rng(state['rng'])

    def save(self,out):
        out=Path(out); out.mkdir(parents=True,exist_ok=True)
        state=self.state_dict(); atomic_save(state,out/'latest.pt')
        atomic_save({'schema':'marine-control-actor-v2','config':self.config.to_dict(),'mode':self.mode,
                     'steps':self.steps,'updates':self.agent.updates,'actor':self.agent.actor.state_dict(),
                     'source_signature':source_signature(),'execution_signature':execution_signature(),'policy_id':state['policy_id']},out/'actor.pt')


def train_control(config,out,*,mode='fusion',seed=41,device='cpu',threads=1,stop_at=None,resume=None):
    out=Path(out)
    if out.exists(): raise FileExistsError('Use a new training segment directory')
    end=config.learning.total_steps if stop_at is None else stop_at
    if not 0<end<=config.learning.total_steps: raise ValueError('Stop point outside declared full budget')
    trainer=ControlTrainer(config,mode=mode,seed=seed,device=device,threads=threads)
    parent=None
    if resume:
        trainer.restore(torch.load(resume,map_location='cpu',weights_only=False)); parent=digest(resume)
    if end<=trainer.steps: raise ValueError('Stop point must exceed resumed step')
    initial=trainer.steps; started=time.monotonic(); out.mkdir(parents=True)
    write_json(out/'protocol.json',{'config':config.to_dict(),'mode':mode,'seed':seed,'stop_at':end,
               'parent_checkpoint_sha256':parent,'source_signature':source_signature(),'selection':'fixed segment endpoint'})
    with stop_at_boundary() as interruption, (out/'learning.jsonl').open('w') as log:
        while trainer.steps<end and interruption['signal'] is None:
            loss=trainer.step()
            if trainer.steps%100==0:
                log.write(json.dumps({'step':trainer.steps,'episodes':trainer.episodes,'difficulty':trainer.difficulty(),'loss':loss})+'\n'); log.flush()
            if trainer.steps%config.learning.evaluate_every==0:
                result=evaluate(config,mode=mode,agent=trainer.agent,count=config.learning.evaluation_scenes,
                                out=out/f'dev-{trainer.steps:08d}',record=False)
                print(json.dumps({'step':trainer.steps,'dev_success':result['safe_successes'],'dev_count':result['count']}),flush=True)
            if trainer.steps%config.learning.checkpoint_every==0: trainer.save(out)
    trainer.save(out)
    report={'mode':mode,'steps':trainer.steps,'new_steps':trainer.steps-initial,'updates':trainer.agent.updates,
            'episodes':trainer.episodes,'transitions':trainer.transitions,'replay_size':trainer.replay.size,'latest_loss':trainer.loss,
            'declared_budget_steps':config.learning.total_steps,'declared_budget_executed':trainer.steps==config.learning.total_steps,'seconds':time.monotonic()-started,
            'performance_validated':False,'parent_checkpoint_sha256':parent,
            'requested_stop_at':end,'segment_complete':trainer.steps==end,
            'interrupted_by_signal':interruption['signal']}
    write_json(out/'training.json',report); write_json(out/'episodes.json',trainer.episode_records)
    return report
