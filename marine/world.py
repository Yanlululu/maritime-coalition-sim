"""Authoritative marine physics, sustained coverage and real resource release.

Schedulers can assign idle members, never write completion times. State snapshots
include all physical state and the environment's private RNG. Configurations and
schedules do not advance time. Targets are external kinematic objects with bounded
turn rates, not boats driven by the defenders' policy or by hidden future labels.
"""
from __future__ import annotations
import copy
import math
import numpy as np
from .config import MarineConfig
from .physics import ground_velocity, integrate, to_thrust, wrap
from .geometry import advance_hold, coverage, swept_distance_sq


def generate_scene(cfg: MarineConfig, seed: int, *, size=(3,1), split='train', difficulty=1.):
    cfg.validate()
    n,m=map(int,size)
    if not cfg.task.min_members<=n<=cfg.scenario.max_vessels or not 1<=m<=cfg.scenario.max_targets:
        raise ValueError('Scene exceeds declared observation capacity')
    if split not in ('train','dev','test') or not 0<=difficulty<=1 or seed<0:
        raise ValueError('Invalid split, seed or curriculum difficulty')
    # Split identity is in the seed itself, not just in directory names.
    stream=np.random.SeedSequence([seed,{'train':1,'dev':2,'test':3}[split]])
    rng=np.random.default_rng(stream)
    t,s=cfg.task,cfg.scenario
    targets=np.zeros((m,4))  # world x,y,heading,speed
    if m>1:
        phase=rng.uniform(-np.pi,np.pi)
        ang=phase+np.arange(m)*2*np.pi/m
        targets[:,:2]=rng.uniform(45,65,(m,1))*np.column_stack((np.cos(ang),np.sin(ang)))
    targets[:,2]=rng.uniform(-np.pi,np.pi,m)
    targets[:,3]=rng.uniform(*s.target_speed,m)*(.2+.8*difficulty)
    turns=rng.uniform(*s.target_turn,m)*difficulty*rng.choice([-1,1],m)
    modes=[s.modes[int(rng.integers(len(s.modes)))] for _ in range(m)]
    state=np.zeros((n,6))
    if m==1:
        # Full-ring easier starts gradually broaden into nonuniform / one-sided starts.
        phase=rng.uniform(-np.pi,np.pi)
        if difficulty>.6 and seed%3==0:
            angles=phase+np.linspace(-.9,.9,n)
        else:
            angles=phase+np.arange(n)*2*np.pi/n+rng.uniform(-.25,.25,n)*difficulty
        radius=t.reference_radius+(rng.uniform(*s.approach_distance,n)-t.reference_radius)*difficulty
        state[:,:2]=targets[0,:2]+radius[:,None]*np.column_stack((np.cos(angles),np.sin(angles)))
    else:
        columns=int(np.ceil(np.sqrt(n)))
        grid=np.column_stack((np.arange(n)%columns,np.arange(n)//columns)).astype(float)
        grid-=grid.mean(axis=0)
        state[:,:2]=grid*12.
    nearest=np.argmin(np.linalg.norm(state[:,None,:2]-targets[None,:,:2],axis=-1),axis=1)
    toward=targets[nearest,:2]-state[:,:2]
    state[:,2]=np.arctan2(toward[:,1],toward[:,0])+rng.uniform(-np.pi,np.pi,n)*difficulty
    state[:,2]=wrap(state[:,2])
    state[:,3]=rng.uniform(0,.4,n)
    ang=rng.uniform(-np.pi,np.pi)
    current=rng.uniform(0,s.current_speed)*np.array([np.cos(ang),np.sin(ang)])
    assignments=np.full(n,-1,dtype=int)
    if m==1 and n<=t.max_members: assignments[:]=0
    return {'schema':'marine-scene-v1','seed':int(seed),'split':split,'difficulty':float(difficulty),
            'state':state.tolist(),'targets':targets.tolist(),'turn_rates':turns.tolist(),'modes':modes,
            'phases':rng.uniform(-np.pi,np.pi,m).tolist(),'current':current.tolist(),
            'assignments':assignments.tolist(),'id':f'{split}-{n}-{m}-{seed}'}


class MarineWorld:
    def __init__(self, config: MarineConfig, scene: dict):
        self.config=copy.deepcopy(config); self.config.validate()
        if scene.get('schema')!='marine-scene-v1': raise ValueError('Unknown scene schema')
        self.scene=copy.deepcopy(scene)
        self.state=np.asarray(scene['state'],dtype=float).copy()
        self.targets=np.asarray(scene['targets'],dtype=float).copy()
        self.current=np.asarray(scene['current'],dtype=float).copy()
        self.n,self.m=len(self.state),len(self.targets)
        if self.state.shape!=(self.n,6) or self.targets.shape!=(self.m,4) or self.current.shape!=(2,):
            raise ValueError('Bad physical state dimensions')
        if not all(np.isfinite(x).all() for x in (self.state,self.targets,self.current)) or np.any(self.targets[:,3]<0):
            raise ValueError('Invalid physical state')
        if not self.config.task.min_members<=self.n<=self.config.scenario.max_vessels or not 1<=self.m<=self.config.scenario.max_targets:
            raise ValueError('World exceeds configured capacity')
        self.assignment=np.full(self.n,-1,dtype=int)
        self.completed=np.zeros(self.m,dtype=bool)
        self.hold=np.zeros(self.m)
        self.resets=np.zeros(self.m,dtype=int)
        self.started=np.full(self.m,np.nan)
        self.completion=np.full(self.m,np.nan)
        self.release=np.zeros(self.n)
        self.roles=np.full(self.n,-1,dtype=int)
        self.fixed_lambda=np.full(self.n,np.nan)
        self.anchors=self.state[:,:2].copy()
        self.events=[]
        self.time=0.; self.steps=0; self.physics_steps=0
        self.done=False; self.reason='running'; self.last_collision=None
        self.last_completed=[]
        self.rng=np.random.default_rng(int(scene['seed']))
        self.last_action=np.zeros((self.n,2)); self.last_thrust=np.zeros((self.n,2))
        self.min_separation=float('inf')
        if any(len(scene[k])!=self.m for k in ('turn_rates','modes','phases')):
            raise ValueError('Target motion specification mismatch')
        if set(scene['modes'])-{'linear','circle','sine'}: raise ValueError('Unsupported target motion')
        assignment=np.asarray(scene['assignments'])
        if assignment.shape!=(self.n,) or assignment.dtype.kind not in 'iu' or np.any((assignment<-1)|(assignment>=self.m)):
            raise ValueError('Invalid initial assignments')
        initial={j:np.flatnonzero(assignment==j).tolist() for j in range(self.m) if np.any(assignment==j)}
        self.assign(initial)
        if self._collision(self.state[:,:2],self.targets[:,:2]) is not None:
            raise ValueError('Initially colliding scenes are not valid initial conditions')

    def members(self,j):
        return np.flatnonzero(self.assignment==j)

    @property
    def target_velocity(self):
        return self.targets[:,3,None]*np.column_stack((np.cos(self.targets[:,2]),np.sin(self.targets[:,2])))

    def velocities(self): return ground_velocity(self.state,self.current)

    def metrics(self,j):
        ids=self.members(j); t=self.config.task
        valid,effective,gap=coverage(self.state[ids,:2]-self.targets[j,:2],t.inner_radius,t.outer_radius,
                                     math.radians(t.max_gap_degrees),t.min_members)
        return valid,ids[effective],gap

    def reference_positions(self,j):
        ids=self.members(j)
        if not len(ids): return np.empty((0,2))
        phase=self.targets[j,2] if self.config.task.reference_frame=='velocity' else 0.
        angles=phase+2*np.pi*self.roles[ids]/len(ids)
        return self.targets[j,:2]+self.config.task.reference_radius*np.column_stack((np.cos(angles),np.sin(angles)))

    def assign(self, plan: dict[int,list[int]]):
        """Atomic new-coalition / reinforcement dispatch; never withdraw members."""
        if self.done: raise ValueError('Cannot dispatch after termination')
        t=self.config.task
        used=set(); clean={}
        for j, raw in plan.items():
            if not isinstance(j,(int,np.integer)) or not 0<=j<self.m or self.completed[j]:
                raise ValueError('Dispatch target must be unfinished')
            if any(not isinstance(i,(int,np.integer)) for i in raw): raise ValueError('Member IDs must be integers')
            ids=[int(i) for i in raw]
            if not ids or len(ids)!=len(set(ids)) or any(not 0<=i<self.n for i in ids):
                raise ValueError('Invalid dispatch members')
            if any(i in used or self.assignment[i]>=0 for i in ids):
                raise ValueError('Members cannot be assigned twice or withdrawn')
            total=len(self.members(j))+len(ids)
            if not t.min_members<=total<=t.max_members: raise ValueError('Invalid complete coalition size')
            used.update(ids); clean[int(j)]=ids
        for j,ids in clean.items():
            kind='reinforcement' if len(self.members(j)) else 'dispatch'
            if kind=='dispatch': self.started[j]=self.time
            self.assignment[ids]=j
            crew=self.members(j)
            # A deterministic cyclic role initialization, not an online optimizer.
            phase=self.targets[j,2] if t.reference_frame=='velocity' else 0.
            rel=self.state[crew,:2]-self.targets[j,:2]
            bearing=(np.arctan2(rel[:,1],rel[:,0])-phase)%(2*np.pi)
            order=np.argsort(bearing,kind='stable')
            self.roles[crew[order]]=np.arange(len(crew))
            self.fixed_lambda[crew]=np.nan
            self.events.append({'kind':kind,'time':self.time,'target':j,'members':ids,
                                'physical_state':self.state[ids].tolist()})

    def set_configuration(self,j,permutation,lambdas=None):
        ids=self.members(j)
        if self.completed[j] or sorted(permutation)!=list(range(len(ids))) or not len(ids):
            raise ValueError('Configuration must be a permutation for an active coalition')
        if lambdas is not None:
            values=np.asarray(lambdas,dtype=float)
            if values.shape!=(len(ids),) or not np.isfinite(values).all() or np.any((values<0)|(values>1)):
                raise ValueError('One finite [0,1] weight per member required')
        self.roles[ids]=permutation
        self.fixed_lambda[ids]=np.nan if lambdas is None else values

    def _target_step(self,h):
        for j in range(self.m):
            if self.completed[j]: continue
            mode=self.scene['modes'][j]; rate=float(self.scene['turn_rates'][j])
            if mode=='linear': rate=0.
            elif mode=='sine': rate*=np.cos(.15*(self.time+.5*h)+self.scene['phases'][j])
            mid=self.targets[j,2]+.5*h*rate
            self.targets[j,:2]+=h*self.targets[j,3]*np.array([np.cos(mid),np.sin(mid)])
            self.targets[j,2]=wrap(self.targets[j,2]+h*rate)

    def _collision(self,old_boats,old_targets):
        ii,jj=np.triu_indices(self.n,1)
        distances=np.sqrt(swept_distance_sq(old_boats[ii]-old_boats[jj],self.state[ii,:2]-self.state[jj,:2]))
        self.min_separation=min(self.min_separation,float(distances.min(initial=np.inf)))
        hits=[]
        for k in np.flatnonzero(distances<self.config.task.safe_distance):
            i,j=int(ii[k]),int(jj[k])
            category=('idle' if min(self.assignment[i],self.assignment[j])<0 else
                      'intra_coalition' if self.assignment[i]==self.assignment[j] else 'inter_coalition')
            hits.append({'kind':category,'vessels':[i,j],'distance':float(distances[k])})
        for j in np.flatnonzero(~self.completed):
            d=np.sqrt(swept_distance_sq(old_boats-old_targets[j],self.state[:,:2]-self.targets[j,:2]))
            for i in np.flatnonzero(d<self.config.task.target_clearance):
                hits.append({'kind':'target','vessels':[int(i)],'target':int(j),'distance':float(d[i])})
        return {'time':self.time,'pairs':hits} if hits else None

    def potential(self):
        result=np.zeros(self.n); t=self.config.task
        for j in np.flatnonzero(~self.completed):
            ids=self.members(j)
            if not len(ids): continue
            radial=np.linalg.norm(self.state[ids,:2]-self.targets[j,:2],axis=1)
            _,effective,gap=self.metrics(j)
            # Same geometric objective for all control methods; no teacher loss.
            result[ids]=(-np.abs(radial-t.reference_radius)/t.reference_radius
                         -max(0.,gap-math.radians(t.max_gap_degrees))/np.pi
                         +len(effective)/len(ids)+self.hold[j]/t.hold_seconds)
        return result

    def step(self, actions, *, max_dt=None):
        if self.done: raise RuntimeError('Cannot step a terminal world')
        raw=np.asarray(actions,dtype=float)
        if raw.shape!=(self.n,2) or not np.isfinite(raw).all(): raise ValueError('Expected finite twin-thruster actions')
        if np.any(np.abs(raw)>1.+1e-8): raise ValueError('Policy actions must be normalized to [-1,1]')
        dt=self.config.physics.control_dt
        if max_dt is not None:
            if not np.isfinite(max_dt) or max_dt<=0: raise ValueError('max_dt must be positive')
            dt=min(dt,float(max_dt))
        start=self.time; stop=min(self.config.task.deadline,start+dt)
        original=self.assignment.copy(); before=self.potential()
        self.last_completed=[]; self.last_action=raw.copy()
        self.last_thrust=to_thrust(raw,self.config.physics)
        while self.time<stop-1e-10:
            h=min(self.config.physics.integration_dt,stop-self.time)
            old_boats=self.state[:,:2].copy(); old_targets=self.targets[:,:2].copy()
            self._target_step(h)
            self.state=integrate(self.state,self.last_thrust,self.current,h,self.config.physics)
            self.time+=h; self.physics_steps+=1
            hit=self._collision(old_boats,old_targets)
            if hit:
                self.last_collision=hit; self.reason='collision'; self.hold[~self.completed]=0.
                self.events.append({'kind':'collision',**hit}); break
            for j in np.flatnonzero(~self.completed):
                ids=self.members(j)
                if not len(ids): continue
                t=self.config.task
                self.hold[j],finished,resets=advance_hold(
                    self.hold[j],old_boats[ids]-old_targets[j],self.state[ids,:2]-self.targets[j,:2],h,
                    t.inner_radius,t.outer_radius,math.radians(t.max_gap_degrees),t.hold_seconds,
                    min_members=t.min_members)
                self.resets[j]+=resets
                if finished:
                    self.completed[j]=True; self.completion[j]=self.time; self.last_completed.append(int(j))
            if self.last_completed: break  # the caller may dispatch at this real event
        reward=3.*(self.potential()-before)-.02*(self.time-start)*(original>=0)
        for j in self.last_completed:
            ids=self.members(j); reward[ids]+=15.
            self.events.append({'kind':'complete','time':self.time,'target':j,'members':ids.tolist(),
                                'physical_state':self.state[ids].tolist()})
            self.assignment[ids]=-1; self.roles[ids]=-1; self.fixed_lambda[ids]=np.nan
            self.release[ids]=self.time; self.anchors[ids]=self.state[ids,:2]
        if self.reason=='collision': reward-=30.
        elif self.completed.all(): self.reason='success'
        elif self.time>=self.config.task.deadline-1e-9:
            self.reason='timeout'; reward[original>=0]-=8.
        self.done=self.reason!='running'; self.steps+=1
        terminal=(self.assignment!=original)|(self.done)
        return reward.astype(np.float32),terminal.astype(bool),self.time-start

    def snapshot(self): return copy.deepcopy(self.__dict__)

    def restore(self,state):
        if state.get('config').to_dict()!=self.config.to_dict(): raise ValueError('Snapshot protocol mismatch')
        self.__dict__.clear(); self.__dict__.update(copy.deepcopy(state))

    def summary(self):
        return {'scene':self.scene['id'],'seed':self.scene['seed'],'split':self.scene['split'],
                'vessels':self.n,'targets':self.m,'reason':self.reason,'time':self.time,
                'safe_success':self.reason=='success','completed_tasks':int(self.completed.sum()),
                'completion_times':[float(x) if np.isfinite(x) else None for x in self.completion],
                'min_vessel_separation':self.min_separation,'hold_resets':self.resets.tolist(),
                'collision':self.last_collision,'physics_steps':self.physics_steps,'control_steps':self.steps,
                'dispatch_count':sum(e['kind']=='dispatch' for e in self.events),
                'reinforcement_count':sum(e['kind']=='reinforcement' for e in self.events)}
