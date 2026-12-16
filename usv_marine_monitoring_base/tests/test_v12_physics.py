"""High-signal physical, observation-boundary and snapshot contracts."""
import ast
import copy
from pathlib import Path
import numpy as np
import pytest
from env.dynamics import derivative, advance_hulls, to_thrust, to_action
from env.geometry import coverage, advance_hold, swept_distance_sq
from env.scenarios import generate_scene, validate_scene
from env.targets import advance_targets, validate_target_parameters
from env.world import World
from env.safety import SafetyFilter


def static_ring(m=3):
    scene=generate_scene(m,1,1000, difficulty='low')
    scene['current']=[0.,0.]
    scene['target_pos']=[[0.,0.]]
    scene['target_velocity']=[[0.,0.]]
    scene['targets'][0].update(max_speed=0., cruise_speed=0., max_turn_rate=0.)
    state=np.zeros((m,6)); angle=np.arange(m)*2*np.pi/m
    state[:,:2]=16*np.column_stack((np.cos(angle),np.sin(angle)))
    scene['usv_state']=state.tolist()
    return World(scene)


def test_fossen_retains_underactuation_coriolis_and_thruster_limits():
    state=np.array([[0.,0.,.2,1.,.3,.2]])
    rates=derivative(state,np.array([[1e8,-1e8]]))
    assert np.array_equal(rates,derivative(state,np.array([[1000.,-500.]])))
    assert rates[0,4] != 0 and rates[0,5] != 0
    same=state.copy(); advance_hulls(same,np.zeros((1,2)),np.zeros(2),.05)
    assert not np.array_equal(same[:,:2],state[:,:2])
    assert np.allclose(to_thrust(to_action(np.array([[-500.,1000.]]))),[[-500.,1000.]])


def test_physics_step_stability_and_separate_time_scales():
    world=World(generate_scene(3,1,1001))
    world.step(np.full((3,2),-1/3))
    assert world.time == pytest.approx(.2) and world.physics_steps == 4
    assert world.dt_config == 1 and world.config['scheduling_period'] == 12
    with pytest.raises(ValueError): World(world.scene,{'dt_control':.01})
    # Earlier fractional deadlines in a multi-target episode must clip the
    # same authoritative integrator; .03 s of needed hold cannot fit in .02 s.
    scene=copy.deepcopy(static_ring().scene)
    scene['n_targets']=2; scene['initial_assignments']=[0,0,0]
    scene['target_pos'].append([1000.,1000.])
    scene['target_velocity'].append([0.,0.]); scene['target_heading'].append(0.)
    scene['targets'][0]['deadline']=.02
    scene['targets'].append({**scene['targets'][0],'id':1,'deadline':1.})
    bounded=World(scene,{'horizon':1.}); bounded.hold[0]=7.97
    bounded.step(np.full((3,2),-1/3))
    assert bounded.time == .02 and bounded.reason == 'timeout'
    assert not bounded.confirmed[0] and bounded.hold[0] == pytest.approx(7.99)
    # Completion exactly at the deadline remains valid; its task leaves the
    # active set, while the other task retains its own later deadline.
    on_time=World(scene,{'horizon':1.}); on_time.hold[0]=7.98
    on_time.step(np.full((3,2),-1/3))
    assert on_time.time == .02 and on_time.confirmed[0]
    assert on_time.reason == 'running' and on_time.active_target_ids.tolist()==[1]


def test_continuous_hold_accumulates_only_valid_geometry():
    world=static_ring(); rel=world.state[:,:2]
    hold,complete,_=advance_hold(0.,rel,rel,.2,13.,19.,np.deg2rad(160),8.)
    assert hold == pytest.approx(.2) and not complete
    hold,complete,_=advance_hold(7.9,rel,rel,.1,13.,19.,np.deg2rad(160),8.)
    assert complete and hold >= 8.-1e-10


def test_hold_resets_on_insufficient_members():
    rel=static_ring().state[:2,:2]
    hold,complete,_=advance_hold(4.,rel,rel,.2,13.,19.,np.deg2rad(160),8.)
    assert hold == 0 and not complete


def test_hold_resets_on_one_sided_max_gap():
    angles=np.array([0.,.2,.4]); rel=16*np.column_stack((np.cos(angles),np.sin(angles)))
    hold,complete,_=advance_hold(4.,rel,rel,.2,13.,19.,np.deg2rad(160),8.)
    assert hold == 0 and not complete


def test_continuous_ring_crossing_cannot_skip_hold_reset():
    old=static_ring().state[:,:2].copy(); new=old.copy()
    new[0]=[-16.,0.]
    hold,complete,resets=advance_hold(7.9,old,new,.2,13.,19.,np.deg2rad(160),8.)
    assert not complete and hold == 0 and resets > 0


def test_collision_resets_every_active_hold_and_exclusive_reason():
    world=static_ring(); world.hold[:]=4
    world.state[1,:2]=world.state[0,:2]+[4.,0.]
    world.step(np.full((3,2),-1/3))
    assert world.reason == 'intra_collision' and world.hold[0] == 0
    assert world.last_collision['simultaneous_count'] >= 1


def test_swept_collision_sees_crossing_between_safe_endpoints():
    assert swept_distance_sq(np.array([[10.,0.]]),np.array([[-10.,0.]]))[0] == 0


def test_confirmed_target_exits_obstacles_and_task_set_immediately():
    world=World(generate_scene(6,2,1002))
    world.confirmed[0]=True
    world.state[0,:2]=world.target_pos[0]
    assert world._collision(world.state[:,:2],world.target_pos) is None
    assert world.active_target_ids.tolist() == [1]
    state=world.global_state()
    assert state['active_target_ids']==[1] and state['targets'][0]['confirmed']


def test_completion_releases_all_members_at_same_physical_state_time():
    world=static_ring(); world.hold[0]=7.95
    before=world.state.copy()
    world.step(np.full((3,2),-1/3))
    assert world.confirmed[0] and not len(world.active_target_ids)
    assert np.array_equal(world.state,before) and np.all(world.assignments==-1)
    assert all(s=='IDLE' for s in world.status)
    assert np.all(world.release_time==world.time)
    events=[r for r in world.lifecycle if r['status'] in ('RELEASED','IDLE')]
    assert len(events)==6 and all(r['time']==world.time for r in events)


def test_snapshot_replays_identical_arrays_rewards_clocks_and_rng():
    world=World(generate_scene(3,1,1003)); snapshot=world.save_state()
    actions=np.random.default_rng(5).uniform(-.4,.4,(7,3,2))
    def run():
        rewards=[world.step(action).copy() for action in actions]
        return (world.state.copy(),world.target_pos.copy(),world.hold.copy(),
                np.array(rewards),world.time,world.rng.random(3))
    first=run(); world.restore_state(snapshot); second=run()
    assert all(np.array_equal(a,b) for a,b in zip(first,second))


def test_reactive_safety_code_has_no_target_dynamics_or_search():
    import env.safety as safety
    text=Path(safety.__file__).read_text(); tree=ast.parse(text)
    imports=[node.module for node in ast.walk(tree) if isinstance(node,ast.ImportFrom)]
    assert imports==['dynamics']
    forbidden={'target_specs','advance_targets','advance_hulls','predict_actions','_screen'}
    names={n.attr for n in ast.walk(tree) if isinstance(n,ast.Attribute)}
    names|={n.id for n in ast.walk(tree) if isinstance(n,ast.Name)}
    assert not (forbidden & names)
    with pytest.raises(ValueError): SafetyFilter({'safety_prediction_horizon':.50001})
    with pytest.raises(ValueError): SafetyFilter({'safety_prediction_horizon_max':4.5})


def test_safety_is_independent_of_hidden_target_parameters():
    world=World(generate_scene(3,1,1004)); world.state[0,:2]=world.target_pos[0]+[5.1,0.]
    world.state[0,2:]=[np.pi,1.5,0.,0.]
    raw=np.ones((3,2)); first=world.safety_filter.apply(world,raw)
    world.target_specs=None; world.initial_target_heading=None
    second=SafetyFilter(world.config).apply(world,raw)
    assert np.array_equal(first,second) and np.isfinite(second).all()
    assert np.max(np.abs(second))<=1 and world.safety_filter.last_prediction_horizon<=.5
    assert world.safety_filter.last_candidate_count==0


def test_safety_does_not_solve_distant_future_encounters():
    world=World(generate_scene(3,1,1005)); world.state[:,:2]=[[30,0],[-30,0],[0,30]]
    world.target_pos[0]=[0,0]; world.target_vel[0]=[0,0]
    world.state[:,2:]=[[np.pi,2,0,0],[0,2,0,0],[-np.pi/2,2,0,0]]
    raw=np.ones((3,2))
    assert np.array_equal(world.safety_filter.apply(world,raw),raw)
    assert world.safety_filter.interventions==0


def test_target_maneuver_and_agility_change_executed_motion():
    first=World(generate_scene(3,1,1013,difficulty='high')); second=first.clone()
    second.target_specs[0]['agility']*=1.2
    for _ in range(20):
        advance_targets(first,.05); advance_targets(second,.05)
        first.time+=.05; second.time+=.05
    assert not np.array_equal(first.target_pos,second.target_pos)
    bad=copy.deepcopy(first.target_specs[0]); bad['unused_parameter']=1
    with pytest.raises(ValueError): validate_target_parameters(bad)


def test_role_zero_is_forward_clockwise_and_rotation_equivariant():
    world=static_ring(4); world.target_vel[0]=[0.,1.]
    slots=world.reference_slots()
    assert np.allclose(slots,[[0,16],[16,0],[0,-16],[-16,0]],atol=1e-10)
    world.set_coalition_config([2,0,3,1],[.1,.2,.3,.4])
    mapping=world.role_mapping()
    assert mapping['role_to_member_index']==[1,3,0,2]
    assert mapping['role_to_member_id']==[1,3,0,2]
    world=static_ring(); world.target_vel[0]=[1.,0.]
    angles=np.array([.05,2.1,-2.1])
    world.state[:,:2]=16*np.column_stack((np.cos(angles),np.sin(angles)))
    world._initialize_config(0)
    assert world.coalition_configs[0]['pi'][0]==0


def test_common_reward_has_no_hidden_slot_teacher():
    world=static_ring(); before=world._potential()
    world.set_coalition_config([2,0,1],[.2,.4,.6])
    assert np.array_equal(before,world._potential())


def test_paired_target_difficulty_deadlines_and_sealed_holdout():
    from env.scenarios import FINAL_HOLDOUT_SEED_START
    small=generate_scene(3,1,1042,difficulty='high')
    large=generate_scene(5,1,1042,difficulty='high')
    assert small['targets']==large['targets']
    target=small['targets'][0]
    assert 55<=target['deadline']<=85
    assert .65<=target['max_speed']*target['agility']/(10/3)<=.80
    with pytest.raises(ValueError): generate_scene(3,1,FINAL_HOLDOUT_SEED_START,split='eval')


def test_sensitivity_freezing_is_immutable_and_records_parameters(tmp_path):
    from data.scenarios import generate_sensitivity_scenes,final_holdout_configuration
    result=generate_sensitivity_scenes(tmp_path,ratios=((12,4),(9,5)),count=1,
                                      agility_factors=(1.1,),urgency_factors=(1.2,))
    assert len(result['scenes'])==2 and not final_holdout_configuration()['generation_allowed']
    first=tmp_path/result['scenes'][0]['path']; raw=first.read_bytes()
    generate_sensitivity_scenes(tmp_path,ratios=((12,4),(9,5)),count=1,
                               agility_factors=(1.1,),urgency_factors=(1.2,))
    assert first.read_bytes()==raw
    first.write_bytes(b'changed')
    with pytest.raises(FileExistsError):
        generate_sensitivity_scenes(tmp_path,ratios=((12,4),(9,5)),count=1,
                                   agility_factors=(1.1,),urgency_factors=(1.2,))
