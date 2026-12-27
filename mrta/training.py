"""Finite, resumable native HeteroMRTA driver with the full REINFORCE process.

The original Ray asynchronous launcher remains in refs/HeteroMRTA. This runner
is SERIAL: identical neural architecture, conditional worker, POMO advantage,
minibatch loss, Adam and learning-rate rule, but not the original asynchronous
sampling order. Its execution order and finite group budget are recorded.
"""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from scipy.stats import ttest_rel
from core.training import rng_state, restore_rng, atomic_save, json_dump
from .source import ROOT, LOCK, load_native
from .learning import Reinforce
from .rollout import collect_group, sample_environment_parameters, evaluate

SCHEMA = 'native-heteromrta-training-v1'


def implementation():
    names = ('mrta/source.py','mrta/learning.py','mrta/rollout.py','mrta/training.py',
             'core/training.py')
    return {n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in names}


def native_config():
    p, _, _, _ = load_native()
    return {name:{key:copy.deepcopy(value) for key,value in vars(cls).items() if key.isupper()}
            for name,cls in (('environment',p.EnvParams),('training',p.TrainParams))}


def load_checkpoint(path):
    """Complete native checkpoints contain RNG and buffers; trust the producer."""
    state = torch.load(path,map_location='cpu',weights_only=False)
    if state.get('schema') != SCHEMA or state.get('upstream') != LOCK:
        raise ValueError('Not a complete native HeteroMRTA checkpoint')
    if state.get('implementation') != implementation():
        raise ValueError('Algorithm source changed; exact continuation is not permitted')
    return state


class Trainer:
    def __init__(self, *, seed=41, device='cpu', threads=1, micro_batch=64,
                 evaluation_period=1024, evaluation_count=None):
        if type(seed) is not int or seed < 0 or min(threads,evaluation_period) < 1:
            raise ValueError('Invalid seed, thread count or evaluation period')
        p, _, _, _ = load_native()
        count = p.TrainParams.EVALUATION_SAMPLES if evaluation_count is None else evaluation_count
        if type(count) is not int or count < 2:
            raise ValueError('Paired baseline evaluation requires at least two scenes')
        torch.set_num_threads(threads)
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
        self.seed,self.threads,self.device = seed,threads,torch.device(device)
        self.learner = Reinforce(device=device,micro_batch=micro_batch)
        self.config = {'native':native_config(), 'execution':'serial-native-sequential-decisions',
                       'evaluation_period':evaluation_period, 'evaluation_count':count,
                       'pomo_call':'explicit training=True, including group zero',
                       'remainder_policy':'discard remainder after full-batch drain, as in author driver'}
        self.groups = self.decisions = self.discarded_decisions = 0
        self.pending = {i:[] for i in range(7)}
        self.evaluation_seeds = self._new_evaluation_seeds(count)
        self.baseline_rewards = None
        self.best_performance = None
        self.last_group = self.last_evaluation = None

    @staticmethod
    def _new_evaluation_seeds(count):
        return np.random.randint(0,100000000,size=count).tolist()

    def advance(self):
        parameters = sample_environment_parameters()
        rows, result = collect_group(self.learner.network,self.learner.baseline,self.groups,
                                     device=self.device,env_params=parameters)
        self.groups += 1
        self.decisions += len(rows[0])
        for key in self.pending:self.pending[key].extend(rows[key])
        updates = []
        batch = self.learner.batch_size
        while len(self.pending[0]) >= batch:
            selected = {key:values[:batch] for key,values in self.pending.items()}
            metrics = self.learner.update(selected)
            updates.append(metrics)
            for key in self.pending:del self.pending[key][:batch]
        if updates:
            # Preserve this explicit peculiarity of the published driver.
            self.discarded_decisions += len(self.pending[0])
            self.pending = {i:[] for i in range(7)}
            self.learner.finish_update_cycle()
        result.update(completed_groups=self.groups, optimizer_updates=updates,
                      pending_decisions=len(self.pending[0]), discarded_decisions=self.discarded_decisions)
        self.last_group = result
        if self.groups % self.config['evaluation_period'] == 0:
            self.last_evaluation = self.compare_baseline()
        else:
            self.last_evaluation = None
        return result

    def compare_baseline(self):
        """Author's paired significance rule; never used as a claimed safety gate."""
        if self.baseline_rewards is None:
            baseline = evaluate(self.learner.baseline,self.evaluation_seeds,
                                device=self.device,baseline_protocol=True)
            if baseline['incomplete_execution_count']:
                raise RuntimeError('Author baseline evaluation hit its execution cap; selection not performed')
            self.baseline_rewards = [e['reward'] for e in baseline['episodes']]
        current = evaluate(self.learner.network,self.evaluation_seeds,
                           device=self.device,baseline_protocol=True)
        if current['incomplete_execution_count']:
            raise RuntimeError('Current-policy evaluation hit its execution cap; selection not performed')
        rewards = np.array([e['reward'] for e in current['episodes']])
        base = np.array(self.baseline_rewards)
        improved = float(rewards.mean()) > float(base.mean())
        if np.array_equal(rewards,base):
            probability = 1.
        else:
            probability = float(ttest_rel(rewards,base).pvalue)
            if not np.isfinite(probability):probability = 1.
        accepted = improved and probability < .05
        result = {'group':self.groups,'seeds':list(self.evaluation_seeds),
                  'baseline_rewards':list(self.baseline_rewards),'current':current,
                  'paired_two_sided_pvalue':probability,'baseline_updated':accepted}
        if accepted:
            self.learner.baseline.load_state_dict(copy.deepcopy(self.learner.network.state_dict()))
            self.best_performance = float(rewards.mean())
            self.evaluation_seeds = self._new_evaluation_seeds(self.config['evaluation_count'])
            self.baseline_rewards = None
        return result

    def state_dict(self):
        return {'schema':SCHEMA,'upstream':LOCK,'implementation':implementation(),
                'config':copy.deepcopy(self.config),'seed':self.seed,'threads':self.threads,
                'runtime':{'torch':str(torch.__version__),'numpy':np.__version__,'device':str(self.device)},
                'learner':self.learner.state_dict(),'groups':self.groups,'decisions':self.decisions,
                'discarded_decisions':self.discarded_decisions,'pending':copy.deepcopy(self.pending),
                'evaluation_seeds':list(self.evaluation_seeds),'baseline_rewards':copy.deepcopy(self.baseline_rewards),
                'best_performance':self.best_performance,'rng':rng_state(),
                'last_group':copy.deepcopy(self.last_group),'last_evaluation':copy.deepcopy(self.last_evaluation)}

    def load_state_dict(self,state):
        if state.get('schema')!=SCHEMA or state.get('upstream')!=LOCK or state.get('implementation')!=implementation():
            raise ValueError('Source/checkpoint mismatch')
        runtime={'torch':str(torch.__version__),'numpy':np.__version__,'device':str(self.device)}
        if state['runtime']!=runtime or state['config']!=self.config or state['seed']!=self.seed or state['threads']!=self.threads:
            raise ValueError('Exact resume requires the same settings and numerical runtime')
        self.learner.load_state_dict(state['learner'])
        self.pending=copy.deepcopy(state['pending'])
        if set(self.pending)!=set(range(7)) or len({len(x) for x in self.pending.values()})!=1:
            raise ValueError('Misaligned pending experience')
        self.groups,self.decisions,self.discarded_decisions=state['groups'],state['decisions'],state['discarded_decisions']
        accounted=self.learner.updates*self.learner.batch_size+len(self.pending[0])+self.discarded_decisions
        if self.decisions!=accounted or len(self.pending[0])>=self.learner.batch_size:
            raise ValueError('Collected/updated/discarded decision counts disagree')
        self.evaluation_seeds=list(state['evaluation_seeds'])
        self.baseline_rewards=copy.deepcopy(state['baseline_rewards'])
        self.best_performance=state['best_performance']
        self.last_group,self.last_evaluation=copy.deepcopy(state['last_group']),copy.deepcopy(state['last_evaluation'])
        restore_rng(state['rng'])


def run_training(output, *, groups, seed=41,device='cpu',threads=1,micro_batch=64,
                 resume=None,checkpoint_every=512,stop_at=None):
    if type(groups) is not int or groups < 1 or checkpoint_every < 1:
        raise ValueError('Positive group budget and checkpoint interval required')
    stop=groups if stop_at is None else stop_at
    if not 0<stop<=groups:raise ValueError('stop-at is outside the declared native group budget')
    out=Path(output)
    if out.exists():raise FileExistsError('Use a new output directory for every training segment')
    parent=load_checkpoint(resume) if resume else None
    if parent is not None:
        if parent.get('group_budget')!=groups or parent['groups']>=stop:
            raise ValueError('Preserve the original group budget and advance beyond the parent')
    trainer=Trainer(seed=seed,device=device,threads=threads,micro_batch=micro_batch)
    if parent is not None:trainer.load_state_dict(parent)
    first=trainer.groups;started=time.perf_counter();out.mkdir(parents=True)
    json_dump({'upstream':LOCK,'implementation':implementation(),'config':trainer.config,'seed':seed,
        'groups':groups,'stop_at':stop,'threads':threads,'device':str(device),'micro_batch':micro_batch,
        'parent_sha256':hashlib.sha256(Path(resume).read_bytes()).hexdigest() if resume else None,
        'original_ray_driver_reproduced':False,'thesis_task_adapted':False},out/'config.json')
    def save(name):
        state=trainer.state_dict();state['group_budget']=groups;atomic_save(state,out/name)
    with (out/'groups.jsonl').open('w') as log:
        while trainer.groups<stop:
            result=trainer.advance()
            log.write(json.dumps(result,allow_nan=False)+'\n');log.flush()
            print(json.dumps({'groups':trainer.groups,'decisions':trainer.decisions,
                              'updates':trainer.learner.updates,'pending':len(trainer.pending[0])}),flush=True)
            if trainer.last_evaluation is not None:
                json_dump(trainer.last_evaluation,out/f'evaluation-{trainer.groups:08d}.json')
            if trainer.groups%checkpoint_every==0:save('latest.pt')
    save('final.pt')
    atomic_save({'schema':'native-heteromrta-actor-v1','upstream':LOCK,
                 'native_config':native_config(),'groups':trainer.groups,'updates':trainer.learner.updates,
                 'model':trainer.learner.network.state_dict(),'best_model':trainer.learner.baseline.state_dict()},out/'actor.pt')
    summary={'groups':trainer.groups,'new_groups':trainer.groups-first,'sampled_episodes':trainer.groups*10,
        'decisions':trainer.decisions,'optimizer_updates':trainer.learner.updates,
        'discarded_decisions':trainer.discarded_decisions,'pending_decisions':len(trainer.pending[0]),
        'declared_group_budget_complete':trainer.groups==groups,'convergence_established':False,
        'seconds':time.perf_counter()-started,'execution':'serial-native-sequential-decisions'}
    json_dump(summary,out/'summary.json')
    return summary
