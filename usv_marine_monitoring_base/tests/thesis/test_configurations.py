import copy
import json
import numpy as np
import pytest
import torch
from control.controller import FusionController
from data.records import snapshot_hash
from env.scenarios import generate_scene
from env.world import World
from scheduling.base import ScheduleDecision
from thesis.protocol import adapt_scene
from thesis.configurations import (Candidate,candidate_grid,configuration_features,collect_group,
    verify_group,ranking_metrics,check_group_split)


def fixture_world(m=3,external=False):
    s=adapt_scene(generate_scene(m+3 if external else m,2 if external else 1,29100123,split='dev'),batch_deadline_s=90.)
    w=World(s)
    if external:
        w.apply_decision(ScheduleDecision(new_coalitions=[{'target_id':0,'members':list(range(m))},
          {'target_id':1,'members':list(range(m,m+3))}]))
    return w


@pytest.mark.parametrize('args', [((0,1,1),(.2,.2,.2)),((0,1,2),(.2,.2)),((0,1,2),(.2,np.nan,.2)),
    ((True,0,2),(.2,.2,.2)),((0,1,2),(-.1,.2,.2))])
def test_invalid_candidate_cannot_enter_plan(args):
    with pytest.raises(ValueError):Candidate(*args)


def test_complete_three_member_permutations_and_role_aligned_observations():
    w=fixture_world()
    candidates=candidate_grid(w,uniform_lambdas=(0.,1.),random_lambdas=0)
    assert len(candidates)==12 and len({c.pi for c in candidates})==6
    c=Candidate((2,0,1),(.1,.2,.3))
    obs=configuration_features(w,c)
    assert np.asarray(obs['member_tokens']).shape==(3,14)
    assert np.allclose(np.asarray(obs['member_tokens'])[:,-1],[.1,.2,.3])
    assert 'mode' not in json.dumps(obs) and 'target_specs' not in json.dumps(obs)
    baseline=copy.deepcopy(obs)
    for t in w.target_specs:t['max_turn_rate']*=100
    assert configuration_features(w,c)==baseline


def test_external_members_and_targets_are_present_without_future_information():
    w=fixture_world(external=True)
    obs=configuration_features(w,Candidate((0,1,2),(.3,.4,.5)))
    assert obs['external_ids']==[3,4,5] and obs['external_target_ids']==[1]
    assert np.asarray(obs['external_tokens']).shape==(3,14)
    assert np.asarray(obs['external_target_tokens']).shape==(1,8)


def test_real_interface_futures_repeat_restore_and_keep_complete_plan(tmp_path):
    torch.set_num_threads(1)
    w=fixture_world();c=FusionController(training=True,seed=41)
    state=snapshot_hash(w.save_state());control=snapshot_hash(c.save_state())
    candidates=candidate_grid(w,uniform_lambdas=(.25,.75),random_lambdas=0)
    result=collect_group(w,c,candidates,tmp_path/'run',horizon=.4,purpose='interface_test')
    assert result['complete'] and result['repeat_identical'] and result['restored']
    assert result['completed']==12 and not result['research_eligible']
    assert snapshot_hash(w.save_state())==state and snapshot_hash(c.save_state())==control
    records=verify_group(tmp_path/'run')
    assert len(records)==12 and all(r['physics_steps']>0 for r in records)
    with pytest.raises(FileExistsError):
        collect_group(w,c,candidates,tmp_path/'run',horizon=.4,purpose='interface_test')
    # A truncated state group cannot be repaired by relabeling its row count.
    path=tmp_path/'run'/'dataset.jsonl'
    path.write_text('\n'.join(path.read_text().splitlines()[1:])+'\n')
    with pytest.raises(ValueError):verify_group(tmp_path/'run')


def test_failed_candidate_is_retained_and_state_restored(tmp_path,monkeypatch):
    import thesis.configurations as module
    w=fixture_world();c=FusionController(training=True,seed=41)
    before=snapshot_hash(w.save_state());orig=module.RolloutCost.rollout_cost
    def fail(self,*args,**kwargs):
        self.world.state[:,:2]+=100
        raise RuntimeError('injected physical failure')
    monkeypatch.setattr(module.RolloutCost,'rollout_cost',fail)
    result=collect_group(w,c,[Candidate((0,1,2),(.5,.5,.5))],tmp_path/'bad',horizon=.2,purpose='interface_test')
    assert not result['complete'] and len(result['errors'])==1
    assert snapshot_hash(w.save_state())==before
    with pytest.raises(ValueError):verify_group(tmp_path/'bad')


def test_untrained_or_boids_data_cannot_be_declared_as_research(tmp_path):
    w=fixture_world();grid=[Candidate((0,1,2),(.5,.5,.5))]
    for controller in [FusionController(training=True),FusionController(baseline='Boids')]:
        with pytest.raises(ValueError):collect_group(w,controller,grid,tmp_path/'forbidden')


def test_group_leakage_and_within_state_ranking_regret():
    rows=[{'group_key':'dev:source-seed:1','split':'dev','partition':'train'},
          {'group_key':'dev:source-seed:1','split':'dev','partition':'test'}]
    with pytest.raises(ValueError):check_group_split(rows)
    records=[{'J':value,'state_id':'same','candidate_id':str(i),'collision_free_future':True}
             for i,value in enumerate([1.,3.,2.])]
    perfect=ranking_metrics(records,[1.,3.,2.]);bad=ranking_metrics(records,[3.,1.,2.])
    assert perfect['selection_regret']==0 and perfect['pairwise_accuracy']==1
    assert bad['selection_regret']==2 and bad['pairwise_accuracy']==0
    tied=ranking_metrics(records,[1.,1.,1.])
    assert tied['spearman'] is None and tied['pairwise_accuracy']==.5


def test_interrupted_collection_resumes_only_unwritten_candidates(tmp_path,monkeypatch):
    import thesis.configurations as module
    torch.set_num_threads(1)
    w=fixture_world();controller=FusionController(training=True,seed=41)
    candidates=candidate_grid(w,uniform_lambdas=(.25,),random_lambdas=0)
    original=module.RolloutCost.rollout_cost
    calls=[]
    def interrupt(self,*args,**kwargs):
        calls.append(1)
        if len(calls)==3:raise KeyboardInterrupt('simulated interruption after durable futures')
        return original(self,*args,**kwargs)
    before=snapshot_hash(w.save_state())
    monkeypatch.setattr(module.RolloutCost,'rollout_cost',interrupt)
    with pytest.raises(KeyboardInterrupt):
        collect_group(w,controller,candidates,tmp_path/'resume',horizon=.2,purpose='interface_test')
    assert snapshot_hash(w.save_state())==before
    assert len((tmp_path/'resume/candidates.journal.jsonl').read_text().splitlines())==2
    calls.clear()
    def count(self,*args,**kwargs):
        calls.append(1);return original(self,*args,**kwargs)
    monkeypatch.setattr(module.RolloutCost,'rollout_cost',count)
    result=collect_group(w,controller,candidates,tmp_path/'resume',horizon=.2,purpose='interface_test',resume=True)
    assert result['complete'] and result['repeat_identical'] and result['reused_candidates']==2
    assert len(calls)==len(candidates)-2+1  # one declared first-future repeat
    assert len(verify_group(tmp_path/'resume'))==len(candidates)
    calls.clear()
    collect_group(w,controller,candidates,tmp_path/'resume',horizon=.2,purpose='interface_test',resume=True)
    assert not calls
    with pytest.raises(ValueError):
        collect_group(w,controller,candidates,tmp_path/'resume',horizon=.4,purpose='interface_test',resume=True)


def test_torn_candidate_append_keeps_evidence_and_never_deletes_complete_rows(tmp_path):
    import json
    from thesis.configurations import _journal_rows
    path=tmp_path/'candidates.journal.jsonl'
    first=b'{"candidate_id":"complete","J":3.0}\n'
    tail=b'{"candidate_id":"unfinished","J":'
    path.write_bytes(first+tail)
    assert _journal_rows(path)==[{'candidate_id':'complete','J':3.0}]
    assert path.read_bytes()==first
    assert next(tmp_path.glob('uncommitted-tail-*.bin')).read_bytes()==tail
    receipt=json.loads(next(tmp_path.glob('journal-recovery-*.json')).read_text())
    assert receipt['action']=='retain_torn_bytes_and_reexecute_same_candidate'
    path.write_bytes(first+b'{"candidate_id":"second","J":4.0}')
    assert len(_journal_rows(path))==2 and path.read_bytes().endswith(b'\n')
    path.write_bytes(b'not-json\n')
    with pytest.raises(json.JSONDecodeError):_journal_rows(path)
