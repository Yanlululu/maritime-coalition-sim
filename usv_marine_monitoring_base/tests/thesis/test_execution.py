"""Actual dispatch/release integration, not hand-assigned completed labels."""
import copy
import json
import numpy as np
import pytest
from env.world import World
from env.scenarios import generate_scene
from scheduling.base import ScheduleDecision
from thesis.protocol import adapt_scene
from thesis.scheduling import DistanceDispatcher,CandidateScheduler
from thesis.timing import RemainingEstimator,RemainingEstimate,UnavailableEstimate
from thesis.diagnostics import trace_episode


class Fixed(RemainingEstimator):
    def estimate(self,state,target_id,members):
        return RemainingEstimate(.9,10.)


def test_candidate_scheduler_promotes_only_released_full_crew():
    world=World(adapt_scene(generate_scene(6,2,29100121,split='dev'),batch_deadline_s=90.))
    def factory(state):
        return [ScheduleDecision(pending_order=[0,1],pending_coalitions={0:[0,1,2],1:[0,1,2]})]
    scheduler=CandidateScheduler(Fixed(),factory)
    decision=scheduler.schedule(world.global_state())
    assert decision.new_coalitions==[{'target_id':0,'members':[0,1,2]}]
    assert decision.pending_order==[1]
    before=world.state.copy();world.apply_decision(decision)
    assert np.array_equal(before,world.state) and world.time==0
    assert world.assignments.tolist()==[0,0,0,-1,-1,-1]
    assert scheduler.last_audit['strict_best']==0


def test_missing_time_does_not_silently_call_legacy_estimator():
    class Missing(RemainingEstimator):
        def estimate(self,state,target_id,members):return RemainingEstimate(.1,None)
    world=World(adapt_scene(generate_scene(3,1,29100121,split='dev'),batch_deadline_s=90.))
    scheduler=CandidateScheduler(Missing(),lambda state:[ScheduleDecision()])
    with pytest.raises(UnavailableEstimate):scheduler.schedule(world.global_state())


def two_static_targets():
    source=adapt_scene(generate_scene(3,2,29100121,split='dev'),batch_deadline_s=30.)
    source['protocol_provenance']['test_fixture_only']=True
    source['current']=[0.,0.]
    # Co-located stationary *task fixtures*, not a generated benchmark or vessel.
    # This isolates real release/dispatch from approach and controller performance.
    source['target_pos']=[[0.,0.],[0.,0.]];source['target_velocity']=[[0.,0.],[0.,0.]]
    for t in source['targets']:t.update(max_speed=0.,cruise_speed=0.,max_turn_rate=0.)
    states=np.zeros((3,6));a=np.arange(3)*2*np.pi/3
    states[:,:2]=16*np.column_stack([np.cos(a),np.sin(a)])
    source['usv_state']=states.tolist();source['initial_assignments']=[-1]*3
    return World(source)


class Stationary:
    baseline='stationary-interface-fixture'
    def act(self,world):return np.full((world.n_usv,2),-1/3)
    def action_details(self,world):return {'action':self.act(world),'theta':np.zeros((world.n_usv,1))}


def test_two_real_hold_confirmations_reuse_members_without_teleport(tmp_path):
    world=two_static_targets();original=world.state.copy()
    result=trace_episode(world,Stationary(),DistanceDispatcher(3),tmp_path/'mission')
    assert result['safe_success'] and result['confirmed_targets']==[0,1]
    assert result['completion_times']==pytest.approx({0:8.,1:16.})
    assert result['successful_completion_time_s']==pytest.approx(16.)
    assert np.array_equal(original,world.state)
    assert not result['constraint_violations']
    starts=[e for e in world.dispatch_log if e['kind']=='new']
    assert len(starts)==2 and starts[1]['time']==pytest.approx(8.)
    assert np.allclose(starts[0]['physical_state'],starts[1]['physical_state'])
    data=np.load(tmp_path/'mission'/'trajectory.npz',allow_pickle=False)
    assert data['hold'].shape[1]==2
    assert json.loads(str(data['terminal_collision_json'])) is None
    assert np.all(world.assignments==-1)


def test_engineering_truncation_is_not_a_timeout_label(tmp_path):
    result=trace_episode(two_static_targets(),Stationary(),DistanceDispatcher(3),tmp_path/'cut',max_steps=2)
    assert result['right_censored'] and not result['terminal_observed'] and not result['safe_success']
    assert result['successful_completion_time_s'] is None
    assert result['reason']!='timeout'


def test_integrator_hold_reset_outranks_zero_sampled_hold():
    from thesis.diagnostics import classify_progress
    world=two_static_targets()
    world.started_at[0]=0.
    world.hold_resets[0]=1
    # The hold was interrupted within a physical substep, so no control-frame
    # sample captures its positive value. This must not be labelled "never valid".
    frames=[{'hold':np.zeros(2),'effective':np.array([2,0])}]
    progress=classify_progress(world,frames)
    assert progress[0]['stage']=='holding_interrupted'
    assert progress[0]['max_observed_hold_s']==0.
    assert progress[1]['stage']=='never_dispatched'
