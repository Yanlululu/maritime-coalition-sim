"""One physical runner shared by evaluation, scheduler learning and demonstrations."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from .control import execute_policy
from .allocation import GreedyAllocator


class EpisodeRunner:
    def __init__(self,world,agent=None,mode='boids',allocator=None):
        self.world,self.agent,self.mode=world,agent,mode
        self.allocator=allocator or GreedyAllocator()
        self.next_schedule=world.time

    def dispatch_due(self):
        w=self.world
        if not w.done and (w.last_completed or w.time+1e-9>=self.next_schedule):
            plan=self.allocator.plan(w)
            if plan: w.assign(plan)
            self.next_schedule=w.time+w.config.task.scheduling_period
            w.last_completed=[]

    def run(self,*,record=False):
        w=self.world; frames=[]
        def frame(details=None, *, start=None, requested=0., reward=None):
            frames.append({'time':w.time,'state':w.state.copy(),'targets':w.targets.copy(),
                           'assignment':w.assignment.copy(),'hold':w.hold.copy(),'completed':w.completed.copy(),
                           'actions':w.last_action.copy(),'thrust':w.last_thrust.copy(),
                           'weights':np.zeros(w.n) if details is None else details['weight'].copy(),
                           'policy_controlled':np.zeros(w.n,dtype=bool) if details is None else ~details['idle_override'],
                           'interval_start':w.time if start is None else start,'requested_duration':requested,
                           'reward':np.zeros(w.n) if reward is None else reward.copy()})
        if record: frame()
        while not w.done:
            self.dispatch_due()
            details=execute_policy(w,self.agent,mode=self.mode)
            # Regular scheduling must happen at the requested physical time.
            start=w.time; requested=min(w.config.physics.control_dt,max(1e-9,self.next_schedule-w.time))
            reward,_,_=w.step(details['action'],max_dt=requested)
            if record: frame(details,start=start,requested=requested,reward=reward)
        return w.summary(),frames


def save_episode(out,world,summary,frames):
    out=Path(out); out.mkdir(parents=True,exist_ok=False)
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    (out/'events.jsonl').write_text(''.join(json.dumps(e,allow_nan=False)+'\n' for e in world.events))
    (out/'scene.json').write_text(json.dumps(world.scene,indent=2,allow_nan=False)+'\n')
    (out/'config.json').write_text(json.dumps(world.config.to_dict(),indent=2,allow_nan=False)+'\n')
    if frames:
        np.savez_compressed(out/'trajectory.npz',**{k:np.asarray([f[k] for f in frames]) for k in frames[0]})
