"""Only contracts needed for physical configuration learning and online search."""
import copy
import numpy as np
import pytest
import torch
from control.controller import FusionController
from data.records import snapshot_hash
from env.world import World
from env.scenarios import generate_scene
from scheduling.base import ScheduleDecision
from thesis.protocol import adapt_scene
from thesis.configurations import Candidate,configuration_features
from thesis.cost_model import pack_features,CostNetwork
from thesis.search import (MixedCEM,SearchSettings,to_roles,to_members,regularize_covariance,
    observable_screen)


def world(m=3,external=False):
    w=World(adapt_scene(generate_scene(m+3 if external else m,2 if external else 1,29100477,split='dev'),batch_deadline_s=90.))
    if external:
        w.apply_decision(ScheduleDecision(new_coalitions=[{'target_id':0,'members':list(range(m))},
            {'target_id':1,'members':list(range(m,m+3))}]))
    return w


def test_role_alignment_is_inverse_and_covariance_is_valid():
    pi=(2,0,1);x=np.asarray([[.1,.2,.3],[.4,.5,.6]])
    assert np.array_equal(to_roles(x,pi),x[:,[1,2,0]])
    assert np.array_equal(to_members(to_roles(x,pi),pi),x)
    covariance=regularize_covariance([[1.,2.],[2.,1.]],.04)
    assert np.allclose(covariance,covariance.T)
    assert np.linalg.eigvalsh(covariance).min()>=.04**2-1e-12


def test_candidate_network_masks_padding_and_has_set_equivariance():
    torch.set_num_threads(1);torch.manual_seed(41)
    w=world(external=True);f=configuration_features(w,Candidate((2,0,1),(.2,.4,.6)))
    g=copy.deepcopy(f);g['member_tokens']=g['member_tokens'][::-1];g['external_tokens']=g['external_tokens'][::-1]
    h=configuration_features(world(6),Candidate(tuple(range(6)),tuple([.5]*6)))
    for architecture in ('transformer','pooled_mlp'):
        model=CostNetwork(architecture=architecture).eval()
        with torch.inference_mode():
            z,_=model(pack_features([f,g,h]));alone,_=model(pack_features([f]))
        assert torch.allclose(z[:1],z[1:2],atol=1e-6)
        assert torch.allclose(z[:1],alone,atol=1e-6)
    changed=copy.deepcopy(f);changed['task_token'][-1]=np.nan
    with pytest.raises(ValueError):pack_features([changed])


def test_external_state_contains_observed_nonholonomic_motion_and_deadline():
    w=world(external=True);c=Candidate((0,1,2),(.5,.5,.5));a=configuration_features(w,c)
    w.state[3,2]+=.3;b=configuration_features(w,c)
    assert a['external_tokens']!=b['external_tokens']
    assert len(a['task_token'])==9 and len(a['external_target_tokens'][0])==8


def test_cem_repeats_after_restore_respects_bounds_and_never_advances_physics():
    w=world();before=snapshot_hash(w.save_state())
    class Known:
        def predict(self,w,candidates,*,target_id=0):
            return [sum((to_roles(c.lambdas,c.pi)-[.1,.5,.9])**2)+.1*(c.pi!=(2,0,1)) for c in candidates]
    for mode in ('independent','correlated_roles','correlated_members'):
        optimizer=MixedCEM(SearchSettings(population=24,iterations=3,mode=mode),seed=41)
        state=optimizer.save_state();a=optimizer.search(w,Known());optimizer.restore_state(state);b=optimizer.search(w,Known())
        assert a['candidate']==b['candidate'] and a['predicted_cost']==b['predicted_cost']
        assert a['unique_candidates']<=72 and a['predicted_cost']<=.32+1e-9
        assert all(0<=x<=1 for x in a['candidate'].lambdas)
        assert np.linalg.eigvalsh(a['shared_covariance']).min()>0
    assert snapshot_hash(w.save_state())==before


def test_online_screen_uses_only_observed_target_motion_and_restores_caller():
    torch.set_num_threads(1);w=world();controller=FusionController(training=True,seed=41)
    c=Candidate((0,1,2),(.2,.3,.4));before=snapshot_hash(w.save_state());cs=snapshot_hash(controller.save_state())
    first=observable_screen(w,controller,c,horizon=.4)
    assert first['physics_steps']>0 and not first['hidden_target_model_used']
    assert snapshot_hash(w.save_state())==before and snapshot_hash(controller.save_state())==cs
    for spec in w.target_specs:
        spec.update(mode='apf',max_speed=100.,max_turn_rate=100.,agility=20.,cruise_heading=2.)
    second=observable_screen(w,controller,c,horizon=.4)
    assert first==second
    with pytest.raises(ValueError):observable_screen(w,controller,c,horizon=2.)


def test_surrogate_contract_includes_rule_and_standby_execution_settings():
    from thesis.cost_model import execution_settings,_physics_digest
    a={'horizon':90.,'batch_deadline':90.,'boids_heading_gain':1.35,'safety_projection_margin':.1}
    b={**a,'horizon':120.,'batch_deadline':120.}
    assert execution_settings(a)==execution_settings(b)
    assert execution_settings(a)!=execution_settings({**a,'boids_heading_gain':1.5})
    files={'env/world.py':'a','control/sac.py':'b','scheduling/execution.py':'c','thesis/train_control.py':'d'}
    assert _physics_digest(files)!=_physics_digest({**files,'scheduling/execution.py':'changed'})
    assert _physics_digest(files)==_physics_digest({**files,'thesis/train_control.py':'new trainer'})
