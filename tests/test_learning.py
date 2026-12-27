"""Only the basic algorithm, physical transition and continuation contracts."""
from copy import deepcopy
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pytest
import torch

from core.source import ROOT, load_native
from core.sac import SAC
from core.replay import ReplayBuffer
from core.training import Trainer, read_config, rng_state, restore_rng, evaluate, atomic_save, load_checkpoint


def fixture_config(method='arboids'):
    cfg=read_config(ROOT/f'configs/{method}.yaml')
    # Explicit unit fixture; published configs on disk are never changed.
    cfg['rl']['batch_size']=16
    cfg['training'].update(warm_steps=4,total_steps=100,eval_interval=50)
    return cfg


def assert_tree_equal(a,b):
    if torch.is_tensor(a):assert torch.equal(a,b)
    elif isinstance(a,np.ndarray):assert np.array_equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:assert_tree_equal(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):assert_tree_equal(x,y)
    else:assert a==b


def test_full_published_defaults_not_previous_development_recipe():
    cfg=read_config(ROOT/'configs/arboids.yaml')
    assert cfg==read_config(ROOT/'refs/ARBoids/train/configs/train.yaml')
    assert cfg['rl']['hidden_dim']==512 and cfg['rl']['batch_size']==4096
    assert cfg['training']['warm_steps']==50000 and cfg['training']['total_steps']==1000000
    assert cfg['agent']['curriculum']
    pure=read_config(ROOT/'configs/sac.yaml')
    assert not pure['agent']['adaptive'] and not pure['agent']['boid_state'] and not pure['agent']['residual']
    assert pure['rl']==cfg['rl'] and pure['curriculum']==cfg['curriculum']


@pytest.mark.parametrize('adaptive',[False,True])
def test_actual_4096_sample_sac_updates_equal_unmodified_author(adaptive):
    load_native()
    from policy.SAC import SAC as AuthorSAC
    cfg=read_config(ROOT/'configs/arboids.yaml')
    settings=cfg['rl'];action_dim=3 if adaptive else 2;feature2=8 if adaptive else 0
    torch.set_num_threads(1)
    torch.manual_seed(312)
    author=AuthorSAC(SimpleNamespace(rl=SimpleNamespace(**settings)),6,feature2,action_dim,adaptive=adaptive)
    torch.manual_seed(312)
    ours=SAC(settings,6,feature2,action_dim,adaptive=adaptive)
    assert_tree_equal(author.actor.state_dict(),ours.actor.state_dict())
    assert_tree_equal(author.critic.state_dict(),ours.critic.state_dict())
    replay=ReplayBuffer(6+feature2+4,action_dim,128)
    rng=np.random.default_rng(17)
    for i in range(128):
        action=rng.uniform(-1,1,action_dim)
        if adaptive:action[-1]=(action[-1]+1)/2
        replay.store(rng.normal(size=6+feature2+4),action,float(rng.normal()),
                     rng.normal(size=6+feature2+4),i%7==0)
    for step in range(3):
        np.random.seed(771+step);torch.manual_seed(991+step)
        author.learn(replay)
        np.random.seed(771+step);torch.manual_seed(991+step)
        metrics=ours.learn(replay)
        for x,y in ((author.actor,ours.actor),(author.critic,ours.critic),(author.critic_target,ours.critic_target)):
            assert_tree_equal(x.state_dict(),y.state_dict())
        for name in ('actor_optimizer','critic_optimizer','alpha_optimizer'):
            assert_tree_equal(getattr(author,name).state_dict(),getattr(ours,name).state_dict())
        assert_tree_equal(author.log_alpha,ours.log_alpha)
        assert np.isfinite(list(metrics.values())).all()


@pytest.mark.parametrize('method',['arboids','sac','residual'])
def test_real_environment_training_order_matches_author(method):
    _,Env,_=load_native()
    from policy.SAC import SAC as AuthorSAC
    from policy.SAC import ReplayBuffer as AuthorReplay
    cfg=fixture_config(method);a=cfg['agent'];seed=23
    torch.set_num_threads(1);torch.manual_seed(seed);np.random.seed(seed)
    env=Env(a['defender_num'],a['boid_state'],a['form_reward'])
    dim=2+int(a['adaptive'])
    native=AuthorSAC(SimpleNamespace(rl=SimpleNamespace(**cfg['rl'])),6,env.feature2_dim,dim,adaptive=a['adaptive'])
    buffer=AuthorReplay(env.state_dim,dim)
    controller='AdaRes' if a['adaptive'] else 'Res' if a['residual'] else 'RL'
    state,_=env.reset(2.,True);done=False
    for step in range(12):
        if done:
            agility=int(4*step/cfg['training']['total_steps'])*.25+2.
            state,_=env.reset(agility,True)
        if step<4:
            action=np.random.uniform(-1,1,(3,dim))
            if a['adaptive']:action[:,-1]=.5*action[:,-1]+.5
        else:
            action=native.choose_action(state).reshape(3,dim)
            if a['adaptive']:action[:,-1]=np.clip(action[:,-1]+np.random.uniform(-.1,.1),0,1)
        next_state,reward,done,_=env.step(action,controller)
        for i in range(3):buffer.store(state[i],action[i],reward[i],next_state[i],bool(done))
        state=next_state
        if step+1>=4:native.learn(buffer)
    t=Trainer(cfg,seed=seed)
    for _ in range(12):t.advance()
    assert t.agent.updates==9 and t.transitions==36
    for name in ('s','a','r','s_','dw'):
        assert np.array_equal(getattr(t.replay,name)[:36],getattr(buffer,name)[:36])
    assert np.array_equal(t.observation,state)
    assert_tree_equal(t.agent.actor.state_dict(),native.actor.state_dict())
    assert_tree_equal(t.agent.critic.state_dict(),native.critic.state_dict())
    assert t.env.Current_T==env.Current_T


def test_checkpoint_resumes_actual_inflight_physics_optimizer_and_randomness(tmp_path):
    cfg=fixture_config();t=Trainer(cfg,seed=33)
    for _ in range(7):t.advance()
    assert not t.done
    atomic_save(t.state_dict(),tmp_path/'resume.pt')
    parent=load_checkpoint(tmp_path/'resume.pt')
    for _ in range(8):t.advance()
    expected=deepcopy(t.state_dict())
    resumed=Trainer(cfg,seed=33);resumed.load_state_dict(parent)
    for _ in range(8):resumed.advance()
    assert_tree_equal(expected,resumed.state_dict())


def test_evaluation_is_paired_and_does_not_change_training():
    cfg=fixture_config();t=Trainer(cfg,seed=41)
    for _ in range(6):t.advance()
    before=deepcopy(t.state_dict())
    first=evaluate(t.agent,cfg,[92000001,92000002])
    second=evaluate(t.agent,cfg,[92000001,92000002])
    assert first==second
    assert first['count']==2 and sum(first['outcome_counts'].values())==2
    assert_tree_equal(before,t.state_dict())


def test_replay_wraparound_restore_keeps_next_sample_identical():
    r=ReplayBuffer(4,2,7)
    for i in range(17):r.store(np.full(4,i),np.zeros(2),i,np.full(4,i+1),i%2==0)
    s=r.state_dict();restored=ReplayBuffer(4,2,7);restored.load_state_dict(s)
    np.random.seed(12);a=r.sample(20)
    np.random.seed(12);b=restored.sample(20)
    assert_tree_equal(a,b)
    assert r.size==7 and r.count==3


def test_resume_rejects_changed_training_settings():
    cfg=fixture_config();t=Trainer(cfg,seed=41)
    t.advance();saved=deepcopy(t.state_dict())
    changed=deepcopy(cfg);changed['training']['total_steps']=200
    other=Trainer(changed,seed=41)
    with pytest.raises(ValueError,match='preserve'):other.load_state_dict(saved)
