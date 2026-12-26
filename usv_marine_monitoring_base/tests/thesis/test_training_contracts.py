"""Minimal genuine updates and deployment contracts for the task controller."""
from copy import deepcopy
from pathlib import Path
import numpy as np
import pytest
import torch
from control.train import DEFAULTS
from control.sac import SharedSAC, CHECKPOINT_FORMAT, load_actor, read_checkpoint
from control.observations import observation_spec
from thesis.profiles import apply_profile
from thesis.protocol import adapt_scene
from env.scenarios import generate_scene


def test_deterministic_adapter_actual_update_and_exact_actor_reload(tmp_path):
    torch.set_num_threads(1);torch.manual_seed(41)
    cfg={**deepcopy(DEFAULTS),'policy_mode':'fusion','adapter_distribution':'legacy-deterministic-v1'}
    learner=SharedSAC(cfg);dim=learner.actor.observation_dim
    obs=torch.zeros(16,dim);obs[:,-5:]=1.
    with torch.no_grad(): joint,_=learner.actor(obs)
    batch=(obs,joint,torch.ones(16,1),obs,torch.zeros(16,1))
    before={k:v.detach().clone() for k,v in learner.actor.state_dict().items()}
    result=learner.update(batch)
    assert np.isfinite(result['actor_loss']) and learner.updates==1
    assert result['adapter_alpha']==0 and any(not torch.equal(v,before[k]) for k,v in learner.actor.state_dict().items())
    path=tmp_path/'actor.pt'
    torch.save({'format':CHECKPOINT_FORMAT,'config':cfg,'training':learner.training_state(),
        'observation_contract':learner.actor.spec.metadata(),'inference_only':True},path)
    restored=load_actor(path)
    assert np.array_equal(learner.actor.behavior(obs.numpy(),False),restored.behavior(obs.numpy(),False))
    bad=read_checkpoint(path);bad['training']['actor_config']['adapter_distribution']='conditional-squashed-gaussian-v2'
    torch.save(bad,tmp_path/'bad.pt')
    with pytest.raises(ValueError):read_checkpoint(tmp_path/'bad.pt')


def test_training_profiles_do_not_silently_mutate_the_source_scene():
    scene=adapt_scene(generate_scene(3,1,28100133,split='train'),batch_deadline_s=90.,purpose='training')
    original=deepcopy(scene);result=apply_profile(scene,'task-guidance-v3')
    assert scene==original and 'control_profile' not in scene['config']
    assert result['config']['boids_max_speed']==3.2
    with pytest.raises(ValueError):apply_profile(result,'task-guidance-v3')


def test_critic_warmup_preserves_bc_actor_then_performs_real_policy_update():
    from thesis.learner import WarmupSAC
    torch.set_num_threads(1);torch.manual_seed(9)
    cfg={**deepcopy(DEFAULTS),'policy_mode':'fusion','adapter_distribution':'legacy-deterministic-v1',
         'critic_updates_before_actor':2}
    learner=WarmupSAC(cfg);dim=learner.actor.observation_dim
    observation=torch.zeros(8,dim);observation[:,-5:]=1.
    with torch.no_grad():action,_=learner.actor(observation)
    batch=(observation,action,torch.ones(8,1),observation,torch.zeros(8,1))
    original={k:v.clone() for k,v in learner.actor.state_dict().items()}
    first=learner.update(batch);second=learner.update(batch)
    assert not first['actor_updated'] and not second['actor_updated']
    assert all(torch.equal(original[k],v) for k,v in learner.actor.state_dict().items())
    third=learner.update(batch)
    assert third['actor_updated'] and learner.actor_updates==1 and learner.updates==3
    assert any(not torch.equal(original[k],v) for k,v in learner.actor.state_dict().items())
    restored=WarmupSAC(cfg);restored.restore(learner.training_state())
    assert restored.actor_updates==1 and restored.updates==3
