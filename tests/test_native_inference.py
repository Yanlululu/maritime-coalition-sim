"""Actual trained-weight export and inference, with no learner allocation."""
from copy import deepcopy
import numpy as np
import pytest
import torch
from core.source import LOCK
from core.training import Trainer, atomic_save, evaluate
from core.inference import load_policy
from test_learning import fixture_config, assert_tree_equal


def test_full_and_exported_actor_have_identical_actions_and_evaluation(tmp_path, monkeypatch):
    cfg=fixture_config();t=Trainer(cfg,seed=41,replay_capacity=128)
    for _ in range(6):t.advance()
    before=deepcopy(t.state_dict())
    atomic_save(t.state_dict(),tmp_path/'final.pt')
    atomic_save({'schema':'native-arboids-actor-v1','config':cfg,'source':LOCK,
                 'steps':t.steps,'actor':t.agent.actor.state_dict()},tmp_path/'actor.pt')
    # Evaluation must not instantiate SAC or allocate an experience replay.
    monkeypatch.setattr('core.training.Trainer',lambda *a,**k:pytest.fail('allocated trainer during inference'))
    full,c1,s1=load_policy(tmp_path/'final.pt')
    actor,c2,s2=load_policy(tmp_path/'actor.pt')
    assert s1==s2==6 and c1==c2==cfg
    assert np.array_equal(full.choose_action(t.observation,True),actor.choose_action(t.observation,True))
    assert evaluate(full,cfg,[91000123])==evaluate(actor,cfg,[91000123])
    assert_tree_equal(before,t.state_dict())


def test_export_rejects_unknown_source_and_nonfinite_weights(tmp_path):
    t=Trainer(fixture_config(),seed=41,replay_capacity=128)
    state={'schema':'native-arboids-actor-v1','config':t.config,'source':{},'steps':0,'actor':t.agent.actor.state_dict()}
    atomic_save(state,tmp_path/'bad.pt')
    with pytest.raises(ValueError,match='source'):load_policy(tmp_path/'bad.pt')
    state['source']=LOCK
    next(iter(state['actor'].values())).fill_(float('nan'))
    atomic_save(state,tmp_path/'bad.pt')
    with pytest.raises(ValueError,match='nonfinite'):load_policy(tmp_path/'bad.pt')
