"""Direct physical, learning and real-event allocation checks, not performance gates."""
import copy
import numpy as np
import pytest
import torch
from marine.config import MarineConfig
from marine.world import MarineWorld,generate_scene
from marine.physics import to_action,derivative
from marine.control import execute_policy
from marine.observation import observe,spec
from marine.allocation import feasible_mask,SequentialAllocator,attention_network,GreedyAllocator
from marine.runner import EpisodeRunner
from marine.training import ControlTrainer
from marine.scheduler_training import SchedulerTrainer

torch.set_num_threads(1)


def config():
    d=MarineConfig().to_dict()
    d['learning'].update(warm_steps=8,batch_size=16,total_steps=100,replay_capacity=256,curriculum_steps=50)
    d['allocation'].update(pomo=2,groups_per_update=2,groups=4)
    return MarineConfig.from_dict(d)


def ring(m=3,targets=1):
    cfg=config();scene=generate_scene(cfg,7,size=(m,targets),difficulty=0.)
    theta=np.arange(m)*2*np.pi/m
    scene['state']=np.column_stack((16*np.cos(theta),16*np.sin(theta),np.zeros((m,4)))).tolist()
    scene['targets']=[[50*j,0,0,0] for j in range(targets)]
    scene['current']=[0,0];scene['turn_rates']=[0.]*targets;scene['modes']=['linear']*targets
    scene['assignments']=[0]*m
    return MarineWorld(cfg,scene)


def test_physics_conserves_coriolis_power_and_respects_input_bounds():
    cfg=config().physics
    x=np.array([[0.,0.,.3,1.,.3,.2]])
    y=derivative(x,np.array([[1000.,-500.]]),np.zeros(2),cfg)
    assert y.shape==(1,6) and np.isfinite(y).all() and y[0,4]!=0
    a=to_action(np.array([[10000.,-5000.]]),cfg)
    assert a.tolist()==[[1.,-1.]]
    mass=np.asarray(cfg.mass);u,v,r=x[0,3:]
    c=np.array([-mass[1]*v*r,mass[0]*u*r,(mass[1]-mass[0])*u*v])
    assert abs(c@x[0,3:])<1e-12


def test_hold_completion_is_physical_and_preserves_release_pose():
    w=ring(); action=to_action(np.zeros((w.n,2)),w.config.physics)
    initial=w.state.copy()
    for _ in range(41):
        if w.done: break
        w.step(action)
    assert w.reason=='success' and w.time==pytest.approx(8.)
    assert np.array_equal(initial,w.state) and (w.assignment==-1).all()
    assert (w.release==w.time).all() and w.events[-1]['kind']=='complete'


def test_hold_reset_and_snapshot_replay():
    w=ring();w.hold[:]=4.; w.state[0,:2]=[25,0]
    state=w.snapshot();zero=to_action(np.zeros((3,2)),w.config.physics)
    a=w.step(zero);final=w.snapshot()
    assert w.hold[0]==0 and w.resets[0]>0
    w.restore(state);b=w.step(zero)
    assert np.array_equal(a[0],b[0]) and np.array_equal(w.state,final['state'])


def test_collision_between_safe_endpoints_is_recorded():
    w=ring();old=w.state[:,:2].copy()
    old[:2]=[[-10,0],[10,0]];w.state[:2,:2]=[[10,0],[-10,0]]
    w.targets[:,:2]=[100,100]
    hit=w._collision(old,w.targets[:,:2])
    assert hit and hit['pairs'][0]['kind']=='intra_coalition'


def test_dispatch_validation_atomicity_and_reinforcement():
    w=ring(3,2)
    before=w.snapshot()
    with pytest.raises(ValueError):w.assign({1:[0,1,2]})
    assert np.array_equal(before['state'],w.state) and np.array_equal(before['assignment'],w.assignment)
    cfg=config();scene=generate_scene(cfg,19,size=(6,1),difficulty=0.)
    scene['assignments']=[0,0,0,-1,-1,-1]
    w=MarineWorld(cfg,scene);state=w.state.copy();w.assign({0:[3]})
    assert np.array_equal(w.state,state) and len(w.members(0))==4 and w.time==0.


def test_deadline_is_one_authoritative_physical_stop():
    w=ring(3,2);w.config.task.deadline=.13
    w.step(to_action(np.zeros((3,2)),w.config.physics))
    assert w.time==pytest.approx(.13) and w.reason=='timeout' and not w.completed.any()


def test_late_reinforcement_does_not_delay_existing_valid_ring():
    cfg=config();scene=generate_scene(cfg,22,size=(4,1),difficulty=0.)
    theta=np.arange(3)*2*np.pi/3
    state=np.zeros((4,6));state[:3,:2]=16*np.column_stack((np.cos(theta),np.sin(theta)));state[3,:2]=[100,100]
    scene.update(state=state.tolist(),targets=[[0,0,0,0]],current=[0,0],turn_rates=[0],modes=['linear'],assignments=[0]*4)
    w=MarineWorld(cfg,scene);w.hold[0]=7.95;w.step(to_action(np.zeros((4,2)),cfg.physics))
    assert w.reason=='success' and (w.assignment==-1).all()


def test_pure_sac_observation_never_calls_rule(monkeypatch):
    from marine import control
    w=ring()
    monkeypatch.setattr(control,'boids_actions',lambda _:(_ for _ in ()).throw(AssertionError('rule leak')))
    class Fake:
        def choose_action(self,s,deterministic=False): return np.zeros((len(s),2))
    result=execute_policy(w,Fake(),mode='sac')
    assert result['boids'] is None and result['observation'].shape==(3,spec(w.config,'sac').dimension)


def test_mixed_size_masks_and_padding_do_not_change_network_output():
    from marine.learning import MarineSAC
    w=ring();agent=MarineSAC(w.config,'fusion');x=execute_policy(w,mode='boids')['observation']
    x=torch.tensor(x);shape=spec(w.config,'fusion');mut=x.clone()
    rows=mut[:,shape.offset:shape.offset+shape.entities*shape.entity].reshape(-1,shape.entities,shape.entity)
    mask=mut[:,shape.offset+shape.entities*shape.entity:]
    rows[mask==0]=10000.
    with torch.no_grad():
        a,_=agent.actor(x,True);b,_=agent.actor(mut,True)
    assert torch.equal(a,b)


def test_full_control_update_and_exact_inflight_resume():
    cfg=config();a=ControlTrainer(cfg,seed=71)
    for _ in range(10):a.step()
    assert a.agent.updates>0
    saved=copy.deepcopy(a.state_dict())
    a.step();expected=copy.deepcopy(a.state_dict())
    b=ControlTrainer(cfg,seed=71);b.restore(saved);b.step();actual=b.state_dict()
    assert np.array_equal(expected['world']['state'],actual['world']['state'])
    for k,p in expected['agent']['actor'].items(): assert torch.equal(p,actual['agent']['actor'][k])
    assert expected['steps']==actual['steps'] and expected['replay']['size']==actual['replay']['size']


def test_sequence_masks_preserve_complete_coalitions():
    cfg=config();w=MarineWorld(cfg,generate_scene(cfg,21,size=(6,3)))
    draft={0:0,1:0}
    mask=feasible_mask(w,draft,2,0)
    assert mask.tolist()==[True,False,True,True]
    allocator=SequentialAllocator(attention_network(),stochastic=True,rng=np.random.default_rng(8))
    for _ in range(10):
        clone=MarineWorld(cfg,w.scene);plan=allocator.plan(clone);clone.assign(plan)
        assert all(len(clone.members(j)) in (0,3,4,5,6) for j in range(clone.m))


def test_attention_uses_new_assignment_before_next_decision():
    from marine.allocation import allocation_features
    w=MarineWorld(config(),generate_scene(config(),21,size=(6,3)))
    a,t=allocation_features(w,{})
    b,s=allocation_features(w,{0:0})
    assert not np.array_equal(a,b) and s[1,6]>t[1,6] and w.assignment[0]==-1


def test_unchanged_native_task_weights_rejected(tmp_path):
    from marine.training import load_policy
    path=tmp_path/'wrong.pt';torch.save({'schema':'native-arboids-actor-v1'},path)
    with pytest.raises(ValueError):load_policy(path)


def test_real_releases_allow_new_tasks_without_pose_reset():
    w=ring(3,2);w.hold[0]=7.95
    w.step(to_action(np.zeros((3,2)),w.config.physics));state=w.state.copy();time=w.time
    plan=GreedyAllocator().plan(w);assert plan=={1:[0,1,2]} or sorted(plan[1])==[0,1,2]
    w.assign(plan)
    assert np.array_equal(state,w.state) and time==w.time and w.completed.tolist()==[True,False]


def test_residual_zero_thrust_is_not_half_the_rule_action():
    from marine.control import boids_actions
    w=ring()
    class ZeroResidual:
        def choose_action(self,s,deterministic=False):
            return to_action(np.zeros((len(s),2)),w.config.physics)
    expected=boids_actions(w)
    actual=execute_policy(w,ZeroResidual(),mode='residual')['action']
    assert np.allclose(expected,actual)


def test_completion_terminates_only_the_released_control_options():
    cfg=config();scene=generate_scene(cfg,21,size=(6,2))
    theta=np.arange(3)*2*np.pi/3;xy=16*np.column_stack((np.cos(theta),np.sin(theta)))
    state=np.zeros((6,6));state[:3,:2]=xy;state[3:,:2]=xy+[100,0]
    scene.update(state=state.tolist(),targets=[[0,0,0,0],[100,0,0,0]],turn_rates=[0,0],modes=['linear','linear'],current=[0,0],assignments=[0]*3+[1]*3)
    w=MarineWorld(cfg,scene);w.hold[0]=7.95
    _,terminal,elapsed=w.step(to_action(np.zeros((6,2)),cfg.physics))
    assert not w.done and terminal.tolist()==[True]*3+[False]*3 and elapsed==pytest.approx(.05)
    assert w.completed.tolist()==[True,False] and np.array_equal(w.state,state)


def test_scheduler_resume_keeps_partial_on_policy_groups_and_rng():
    cfg=config();cfg.task.deadline=2.;cfg.task.hold_seconds=1.;cfg.task.scheduling_period=1.
    cfg.scenario.sizes=[[6,2]]
    a=SchedulerTrainer(cfg,seed=81)
    a.collect_group();saved=copy.deepcopy(a.state_dict())
    assert len(a.pending)==cfg.allocation.pomo and a.updates==0
    a.collect_group();expected=copy.deepcopy(a.state_dict())
    b=SchedulerTrainer(cfg,seed=81);b.restore(saved);b.collect_group();actual=b.state_dict()
    assert expected['history']==actual['history']
    assert expected['groups']==actual['groups']==2 and actual['updates']==1
    for k,v in expected['network'].items():assert torch.equal(v,actual['network'][k])
