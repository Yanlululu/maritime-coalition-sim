"""Observable, masked variable-size inputs. No target mode or future trajectory.

Both policy types see identical geometric task information. Pure SAC has no
Boids actions/forces. The deterministic fusion Adapter also sees the two rule
actuator commands. Entities include all other hulls and other unfinished targets.
"""
from dataclasses import dataclass
import numpy as np
from .physics import rotate, wrap


@dataclass(frozen=True)
class ObservationSpec:
    entities: int
    fusion: bool
    own: int = 18
    entity: int = 6
    schema: str = 'marine-observation-v1'

    @property
    def context(self): return 6 if self.fusion else 4
    @property
    def offset(self): return self.own+self.context
    @property
    def dimension(self): return self.offset+self.entities*(self.entity+1)


def spec(config,mode):
    return ObservationSpec(config.scenario.max_vessels+config.scenario.max_targets-1,mode in ('fusion','residual','boids'))


def observe(world,mode,base=None):
    shape=spec(world.config,mode); t=world.config.task
    if shape.fusion and base is None: raise ValueError('Fusion observation needs actual rule actions')
    x=np.zeros((world.n,shape.dimension),dtype=np.float32)
    velocity=world.velocities()
    for i in range(world.n):
        yaw=world.state[i,2]; j=int(world.assignment[i]); u,v,r=world.state[i,3:]
        own=np.zeros(shape.own); ctx=np.zeros(shape.context)
        own[4:7]=[u/5,v/5,r]; own[16:18]=rotate(world.current,-yaw)/5
        own[15]=max(0,1-world.time/t.deadline)
        if j>=0:
            ids=world.members(j); idx=int(np.flatnonzero(ids==i)[0]); rel=world.targets[j,:2]-world.state[i,:2]
            tv=world.target_velocity[j]
            _,eff,gap=world.metrics(j)
            own[:2]=rotate(rel,-yaw)/100
            own[2:4]=rotate(tv-velocity[i],-yaw)/5
            own[7:9]=rotate(tv,-yaw)/5
            own[9:11]=rotate(world.reference_positions(j)[idx]-world.state[i,:2],-yaw)/100
            own[11]=(np.linalg.norm(rel)-t.reference_radius)/t.reference_radius
            delta=wrap(world.targets[j,2]-yaw); own[12:14]=[np.sin(delta),np.cos(delta)]
            own[14]=world.hold[j]/t.hold_seconds
            ctx[:4]=[len(ids)/t.max_members,len(eff)/t.max_members,gap/(2*np.pi),float(i in eff)]
        if shape.fusion: ctx[-2:]=base[i]
        x[i,:shape.own]=own; x[i,shape.own:shape.offset]=ctx
        rows=[]
        for k in range(world.n):
            if k==i: continue
            rows.append([*list(rotate(world.state[k,:2]-world.state[i,:2],-yaw)/100),
                         *list(rotate(velocity[k]-velocity[i],-yaw)/5),float(j>=0 and world.assignment[k]==j),0.])
        for k in np.flatnonzero(~world.completed):
            if k==j: continue
            rows.append([*list(rotate(world.targets[k,:2]-world.state[i,:2],-yaw)/100),
                         *list(rotate(world.target_velocity[k]-velocity[i],-yaw)/5),0.,1.])
        # Idle boats also see every target; capacity adds an unused own-target slot.
        if len(rows)>shape.entities:
            # For an idle hull no target is assigned: capacity requires one extra.
            raise ValueError('Observation entity capacity insufficient')
        if rows:
            x[i,shape.offset:shape.offset+len(rows)*shape.entity]=np.asarray(rows).reshape(-1)
            x[i,shape.offset+shape.entities*shape.entity:shape.offset+shape.entities*shape.entity+len(rows)]=1
    if not np.isfinite(x).all(): raise FloatingPointError('Nonfinite marine observation')
    return x
