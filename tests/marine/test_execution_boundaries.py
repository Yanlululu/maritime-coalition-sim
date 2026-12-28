"""Regression checks for real event order, executed-action replay and policy reuse."""
import copy
import json
import os
import signal
import numpy as np
import pytest
import torch
from marine.config import MarineConfig
from marine.world import MarineWorld, generate_scene
from marine.geometry import contact_fractions, advance_hold_event
from marine.physics import to_action
from marine.learning import MarineReplay
from marine.runner import EpisodeRunner, save_episode
from marine.replay import replay_episode
from marine.training import ControlTrainer, load_policy, train_control
from marine.scheduler_training import SchedulerTrainer


def two_event_world(hold=7.99):
    cfg=MarineConfig()
    scene=generate_scene(cfg,23,size=(6,2))
    x=np.zeros((6,6));a=np.arange(3)*2*np.pi/3
    x[:3,:2]=16*np.column_stack((np.cos(a),np.sin(a)))
    x[3,:2]=[90,0]; x[3,3]=2.
    x[4,:2]=[95.06,0]; x[5,:2]=[110,30]
    scene.update(state=x.tolist(),targets=[[0,0,0,0],[130,0,0,0]],current=[0,0],
                 modes=['linear']*2,turn_rates=[0,0],assignments=[0,0,0,-1,-1,-1])
    world=MarineWorld(cfg,scene); world.hold[0]=hold
    return world


def small_learning_config():
    cfg=MarineConfig()
    cfg.learning.warm_steps=4;cfg.learning.batch_size=8;cfg.learning.total_steps=50
    cfg.learning.replay_capacity=128;cfg.learning.curriculum_steps=40
    return cfg


def test_completion_precedes_later_collision_in_the_same_trial_step():
    w=two_event_world()
    reward, terminal, elapsed=w.step(to_action(np.zeros((6,2)),w.config.physics))
    assert w.reason=='running' and w.completed.tolist()==[True,False]
    assert w.time==pytest.approx(.01) and elapsed==pytest.approx(.01)
    assert terminal.tolist()==[True,True,True,False,False,False]
    assert np.all(w.assignment==-1) and w.events[-1]['kind']=='complete'
    state=w.state.copy(); w.assign({1:[0,1,2]})
    assert np.array_equal(w.state,state) and w.time==pytest.approx(.01)
    w.step(to_action(np.zeros((6,2)),w.config.physics))
    assert w.reason=='collision' and .01<w.time<.05
    assert w.completed.tolist()==[True,False]


def test_earlier_collision_does_not_confirm_a_later_hold():
    w=two_event_world(hold=7.96)
    w.step(to_action(np.zeros((6,2)),w.config.physics))
    assert w.reason=='collision' and 0<w.time<.04
    assert not w.completed.any() and (w.hold==0).all()
    assert not any(e['kind']=='complete' for e in w.events)


def test_contact_localization_distinguishes_entry_tangency_and_boundary_stop():
    start=np.array([[10,0],[5,0],[5,0],[-10,5],[10,0],[4,0]],dtype=float)
    end=np.array([[-10,0],[4,0],[6,0],[10,5],[5,0],[6,0]],dtype=float)
    answer=contact_fractions(start,end,5.)
    assert np.allclose(answer[[0,1,5]],[.25,0,0])
    assert np.isinf(answer[[2,3,4]]).all()
    a=np.arange(3)*2*np.pi/3;xy=16*np.column_stack((np.cos(a),np.sin(a)))
    timer,finished,resets,offset=advance_hold_event(7.99,xy,xy,.05,13,19,np.deg2rad(160),8.)
    assert finished and timer==8 and resets==0 and offset==pytest.approx(.01)


def test_zero_time_collision_has_terminal_not_bootstrapped_replay():
    w=two_event_world(hold=0)
    w.state[4,:2]=[95,0]  # exact boundary with an inward relative velocity
    _,terminal,elapsed=w.step(to_action(np.zeros((6,2)),w.config.physics))
    assert w.done and elapsed==0 and terminal.all()
    replay=MarineReplay(2,2,8)
    replay.store_timed([0,0],[0,0],-30,[0,0],True,0.)
    recovered=MarineReplay(2,2,8);recovered.load_state_dict(replay.state_dict())
    assert recovered.duration[0]==0
    with pytest.raises(ValueError):replay.store_timed([0,0],[0,0],0,[0,0],False,0.)


def test_control_trace_reproduces_real_states_events_and_detects_tampering(tmp_path):
    cfg=MarineConfig();cfg.task.deadline=12.;cfg.task.hold_seconds=2.
    cfg.task.scheduling_period=1.;cfg.task.idle_mode='coast'
    w=MarineWorld(cfg,generate_scene(cfg,27,size=(6,2),split='dev'))
    summary,frames=EpisodeRunner(w).run(record=True)
    out=tmp_path/'episode';save_episode(out,w,summary,frames)
    report=replay_episode(out)
    assert report['passed'] and report['exact_state_arrays'] and not report['policy_weights_needed']
    with np.load(out/'trajectory.npz') as data:arrays={name:data[name] for name in data.files}
    arrays['state'][-1,0,0]+=.1
    np.savez_compressed(out/'trajectory.npz',**arrays)
    with pytest.raises(AssertionError,match='state'):replay_episode(out)


def test_equivalent_weight_containers_and_independent_upper_budget(tmp_path):
    cfg=small_learning_config();trainer=ControlTrainer(cfg,seed=81)
    for _ in range(5):trainer.step()
    trainer.save(tmp_path/'lower')
    _,_,compact=load_policy(tmp_path/'lower/actor.pt')
    _,_,full=load_policy(tmp_path/'lower/latest.pt')
    assert compact['policy_id']==full['policy_id']
    assert compact['checkpoint_sha256']!=full['checkpoint_sha256']
    upper=copy.deepcopy(cfg);upper.allocation.groups=8;upper.allocation.micro_batch=8
    trainer2=SchedulerTrainer(upper,lower=tmp_path/'lower/latest.pt',seed=83)
    assert trainer2.lower_id==compact['policy_id']
    upper.task.hold_seconds+=1
    with pytest.raises(ValueError,match='configurations'):
        SchedulerTrainer(upper,lower=tmp_path/'lower/actor.pt',seed=83)


def test_interrupt_checkpoint_is_at_a_completed_optimizer_boundary(tmp_path,monkeypatch):
    cfg=small_learning_config();original=ControlTrainer.step
    def step(self):
        result=original(self)
        if self.steps==5:os.kill(os.getpid(),signal.SIGINT)
        return result
    monkeypatch.setattr(ControlTrainer,'step',step)
    report=train_control(cfg,tmp_path/'segment',seed=91,stop_at=12)
    assert report['steps']==5 and report['updates']==2
    assert report['interrupted_by_signal']==signal.SIGINT and not report['segment_complete']
    checkpoint=torch.load(tmp_path/'segment/latest.pt',weights_only=False)
    restored=ControlTrainer(cfg,seed=91);restored.restore(checkpoint);restored.step()
    assert restored.steps==6 and restored.agent.updates==3


def test_invalid_physical_specifications_rejected_before_training():
    cfg=MarineConfig()
    with pytest.raises(ValueError):generate_scene(cfg,True)
    with pytest.raises(ValueError):generate_scene(cfg,1,size=(3.5,1))
    data=cfg.to_dict();data['learning']['batch_size']=3.5
    with pytest.raises(ValueError):MarineConfig.from_dict(data)
    scene=generate_scene(cfg,4);scene['turn_rates'][0]=float('nan')
    with pytest.raises(ValueError,match='finite'):MarineWorld(cfg,scene)
    w=two_event_world()
    with pytest.raises(ValueError):w.set_configuration(-1,[0,1,2])
