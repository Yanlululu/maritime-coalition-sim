"""Direct native trajectory/gradient parity and complete training continuation."""
from copy import deepcopy
import numpy as np
import pytest
import torch
from core.training import independent_randomness, atomic_save
from mrta.source import load_native
from mrta.rollout import collect_group, evaluate
from mrta.learning import Reinforce
from mrta.training import Trainer, load_checkpoint
from test_learning import assert_tree_equal


def test_native_group_preserves_full_worker_trajectories_and_pomo_advantages():
    p,Network,_,Worker=load_native();torch.set_num_threads(1)
    with independent_randomness(31):net=Network(11,15,128)
    params=[(3,3),(3,3),(15,15)]
    with independent_randomness(67):
        native=Worker(0,net,net,1,device='cpu',seed=91,env_params=params)
        native.work(1)
    with independent_randomness(67):
        rows,result=collect_group(net,net,0,device='cpu',seed=91,env_params=params)
    # group zero is intentionally no longer passed as training=False.
    assert len(rows[0])>0 and result['pomo_repeats']==10
    for field in range(7):assert_tree_equal(rows[field],native.experience[field])


def test_reinforce_update_equals_author_equations(monkeypatch):
    p,Network,_,_=load_native();torch.set_num_threads(1)
    monkeypatch.setattr(p.TrainParams,'BATCH_SIZE',32)
    with independent_randomness(41):learner=Reinforce(micro_batch=32)
    reference=deepcopy(learner.network)
    optimizer=torch.optim.Adam(reference.parameters(),lr=p.TrainParams.LR)
    scheduler=torch.optim.lr_scheduler.StepLR(optimizer,step_size=p.TrainParams.DECAY_STEP,gamma=.98)
    with independent_randomness(81):
        data,_=collect_group(learner.network,learner.baseline,0,seed=101,env_params=[(3,3),(3,3),(15,15)])
    # Select across repeated trajectories to include differing POMO advantages.
    indices=np.linspace(0,len(data[0])-1,32,dtype=int)
    rows={k:[v[i] for i in indices] for k,v in data.items()}
    probs,_=reference(torch.stack(rows[1]),torch.stack(rows[0]),torch.stack(rows[3]),torch.stack(rows[5]))
    distribution=torch.distributions.Categorical(probs)
    loss=-(distribution.log_prob(torch.stack(rows[2]).flatten())*torch.stack(rows[6]).flatten().detach()).mean()
    optimizer.zero_grad();loss.backward()
    torch.nn.utils.clip_grad_norm_(reference.parameters(),100,2);optimizer.step()
    metrics=learner.update(rows)
    assert metrics['loss']==pytest.approx(float(loss.detach()),abs=1e-6)
    assert_tree_equal(learner.network.state_dict(),reference.state_dict())
    assert_tree_equal(learner.optimizer.state_dict(),optimizer.state_dict())


def test_microbatch_keeps_full_batch_objective_and_gradients(monkeypatch):
    p,_,_,_=load_native();monkeypatch.setattr(p.TrainParams,'BATCH_SIZE',32)
    with independent_randomness(21):full=Reinforce(micro_batch=32)
    chunked=deepcopy(full);chunked.micro_batch=7
    with independent_randomness(16):
        data,_=collect_group(full.network,full.baseline,0,seed=100,env_params=[(3,3),(3,3),(15,15)])
    indices=np.linspace(0,len(data[0])-1,32,dtype=int)
    rows={k:[v[i] for i in indices] for k,v in data.items()}
    a=full.update(rows);b=chunked.update(rows)
    assert a['loss']==pytest.approx(b['loss'],rel=2e-5,abs=2e-6)
    for p,q in zip(full.network.parameters(),chunked.network.parameters()):
        torch.testing.assert_close(p.grad,q.grad,rtol=5e-4,atol=3e-5)


def test_training_resume_preserves_pending_data_optimizer_rng_and_next_native_group(tmp_path,monkeypatch):
    p,_,_,_=load_native();monkeypatch.setattr(p.TrainParams,'BATCH_SIZE',256)
    monkeypatch.setattr(p.TrainParams,'POMO_SIZE',2)
    with independent_randomness(0):
        trainer=Trainer(seed=41,micro_batch=32,evaluation_period=100)
        trainer.advance()
        atomic_save(trainer.state_dict(),tmp_path/'resume.pt')
        saved=load_checkpoint(tmp_path/'resume.pt')
        trainer.advance()
        expected=deepcopy(trainer.state_dict())
        restored=Trainer(seed=41,micro_batch=32,evaluation_period=100)
        restored.load_state_dict(saved)
        restored.advance()
        assert_tree_equal(expected,restored.state_dict())


def test_greedy_evaluation_uses_native_routes_and_restores_rng():
    from core.training import rng_state
    p,Network,_,Worker=load_native()
    with independent_randomness(72):net=Network(11,15,128)
    before=deepcopy(rng_state())
    result=evaluate(net,[1701],env_params=[(3,3),(3,3),(15,15)])
    assert_tree_equal(before,rng_state())
    with independent_randomness(1701):
        worker=Worker(0,net,net,0,device='cpu',seed=1701,env_params=[(3,3),(3,3),(15,15)])
        reward,_,metrics=worker.run_episode(False,False,False)
    assert result['episodes'][0]['reward']==reward
    assert result['episodes'][0]['routes']=={str(k):[int(x) for x in a['route']] for k,a in worker.env.agent_dic.items()}


def test_paired_baseline_comparison_does_not_accept_identical_policy():
    trainer=Trainer(seed=9,evaluation_count=2)
    trainer.learner.baseline.load_state_dict(deepcopy(trainer.learner.network.state_dict()))
    trainer.evaluation_seeds=[1901,1902]
    result=trainer.compare_baseline()
    assert result['baseline_updated'] is False
    assert result['paired_two_sided_pvalue']==1.
    assert result['baseline_rewards']==[e['reward'] for e in result['current']['episodes']]
    assert result['current']['incomplete_execution_count']==0


def test_native_mrta_actor_export_can_be_evaluated_without_training_buffers(tmp_path):
    from mrta.source import LOCK
    from mrta.inference import load_policy
    from mrta.training import native_config
    trainer=Trainer(seed=8)
    state=trainer.state_dict();atomic_save(state,tmp_path/'full.pt')
    atomic_save({'schema':'native-heteromrta-actor-v1','upstream':LOCK,
                 'native_config':native_config(),'groups':0,'updates':0,
                 'model':trainer.learner.network.state_dict(),'best_model':trainer.learner.baseline.state_dict()},tmp_path/'actor.pt')
    full,meta1=load_policy(tmp_path/'full.pt')
    actor,meta2=load_policy(tmp_path/'actor.pt')
    assert_tree_equal(full.state_dict(),actor.state_dict())
    first=evaluate(full,[1501]);second=evaluate(actor,[1501])
    assert first==second
    assert first['episodes'][0]['time']==0.
    assert first['episodes'][0]['stop_reason']=='decision_limit'
    assert first['decision_limit_count']==1
    assert first['incomplete_execution_count']==0
    assert first['all_tasks_completed_episodes']==0
