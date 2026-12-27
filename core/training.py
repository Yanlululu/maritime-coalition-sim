"""Native single-target training, with complete in-episode checkpoint recovery."""
from __future__ import annotations
from contextlib import contextmanager
import copy
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
import yaml

from .source import ROOT, LOCK, load_native
from .sac import SAC
from .replay import ReplayBuffer

SCHEMA = 'native-arboids-training-v1'
OUTCOMES = {1: 'attacker_success', 2: 'defender_collision', 3: 'capture', 4: 'time_defended'}


def read_config(path):
    config = yaml.safe_load(Path(path).read_text())
    required = {
        'rl': {'hidden_dim','batch_size','learning_rate','GAMMA','TAU'},
        'training': {'model_name','warm_steps','total_steps','eval_interval'},
        'agent': {'defender_num','curriculum','residual','adaptive','boid_state','form_reward'},
        'curriculum': {'init_agility','eva_agility','ind_agility'},
    }
    if not isinstance(config, dict) or set(config) != set(required):
        raise ValueError('Configuration must have exactly the four original sections')
    for key, fields in required.items():
        if not isinstance(config[key], dict) or set(config[key]) != fields:
            raise ValueError(f'Unexpected or missing configuration fields: {key}')
    for key in ('curriculum','residual','adaptive','boid_state','form_reward'):
        if type(config['agent'][key]) is not bool:
            raise ValueError(f'Expected a boolean for agent.{key}')
    for section, key in (('rl','hidden_dim'),('rl','batch_size'),('training','total_steps'),
                         ('training','eval_interval'),('agent','defender_num')):
        value = config[section][key]
        if type(value) is not int or value < 1:
            raise ValueError(f'Expected a positive integer: {section}.{key}')
    if config['rl']['hidden_dim'] % 4 or config['agent']['defender_num'] < 2:
        raise ValueError('Network width must be divisible by 4; neighbor pooling needs at least two vessels')
    warm = config['training']['warm_steps']
    if type(warm) is not int or not 0 <= warm < config['training']['total_steps']:
        raise ValueError('Warm-up must be nonnegative and smaller than the full training budget')
    for key in ('learning_rate','GAMMA','TAU'):
        if not np.isfinite(config['rl'][key]) or config['rl'][key] <= 0:
            raise ValueError(f'Invalid rl.{key}')
    if config['rl']['GAMMA'] > 1 or config['rl']['TAU'] > 1:
        raise ValueError('Gamma and tau cannot exceed one')
    for key, value in config['curriculum'].items():
        if not np.isfinite(value) or value < 0:
            raise ValueError(f'Invalid curriculum.{key}')
    if min(config['curriculum']['init_agility'], config['curriculum']['eva_agility']) <= .25:
        raise ValueError('Agility must remain positive under the original +/-0.25 curriculum noise')
    a = config['agent']
    if a['adaptive'] and (not a['residual'] or not a['boid_state']):
        raise ValueError('ARBoids requires residual fusion and the author Boids features')
    if not a['residual'] and a['boid_state']:
        raise ValueError('Pure SAC must not receive the Boids features')
    return config


def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda']:
        if not torch.cuda.is_available() or len(state['cuda']) != torch.cuda.device_count():
            raise ValueError('Exact CUDA RNG recovery requires the original visible device count')
        torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda']])


@contextmanager
def independent_randomness(seed):
    previous = rng_state()
    try:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        yield
    finally:
        restore_rng(previous)


def implementation():
    return {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
            for name in ('core/source.py','core/replay.py','core/sac.py','core/training.py')}


def atomic_save(value, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.tmp')
    torch.save(value, tmp)
    tmp.replace(path)


def json_dump(value, path):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def load_checkpoint(path):
    # Checkpoints include NumPy/RNG state. Load only checkpoints you trust.
    state = torch.load(path, map_location='cpu', weights_only=False)
    if state.get('schema') != SCHEMA or state.get('upstream') != LOCK:
        raise ValueError('Not a checkpoint from this native source baseline')
    if state.get('implementation') != implementation():
        raise ValueError('Learning/runner source changed: do not silently resume an altered algorithm')
    return state


def evaluate(agent, config, seeds, *, method=None):
    """Paired fixed-seed native episodes; does not consume training randomness."""
    _, Env, _ = load_native()
    a = config['agent']
    controller = method or ('AdaRes' if a['adaptive'] else 'Res' if a['residual'] else 'RL')
    if controller not in {'AdaRes','Res','RL','Boids'}:
        raise ValueError('Unknown native controller')
    if controller != 'Boids' and agent is None:
        raise ValueError('A learned controller needs an agent')
    records = []
    for seed in seeds:
        with independent_randomness(int(seed)):
            env = Env(a['defender_num'], a['boid_state'], a['form_reward'])
            state, _ = env.reset(config['curriculum']['eva_agility'], noisy_agility=False)
            done, steps = 0, 0
            rewards, mixtures = [], []
            while not done:
                action = (np.zeros((env.defender_num, 2)) if controller == 'Boids'
                          else agent.choose_action(state, deterministic=True))
                state, reward, done, _ = env.step(action, controller)
                if not np.isfinite(state).all() or not np.isfinite(reward).all():
                    raise FloatingPointError('Nonfinite native evaluation')
                rewards.append(float(np.mean(reward)))
                if controller == 'AdaRes': mixtures.extend(action[:,2].tolist())
                steps += 1
                if steps > int(round(env.Total_T/env.Action_T))+1:
                    raise RuntimeError('Native environment failed to terminate at its own horizon')
            records.append({'scene_seed':int(seed), 'terminal_code':int(done), 'outcome':OUTCOMES[int(done)],
                            'defense_success':bool(done>2), 'physical_time_s':float(env.Current_T),
                            'control_steps':steps, 'return_mean_vessel':float(sum(rewards)),
                            'upstream_reward_mean':float(np.mean(env.Rewards)),
                            'lambda_mean':float(np.mean(mixtures)) if mixtures else None,
                            'lambda_std':float(np.std(mixtures)) if mixtures else None})
    if not records:
        raise ValueError('At least one evaluation seed required')
    return {'task':'native_target_defense_not_sustained_encirclement','controller':controller,
            'episodes':records, 'count':len(records),
            'safe_defense_successes':sum(r['defense_success'] for r in records),
            'outcome_counts':{name:sum(r['outcome']==name for r in records) for name in OUTCOMES.values()},
            'success_rate':sum(r['defense_success'] for r in records)/len(records),
            'upstream_mean_reward':float(np.mean([r['upstream_reward_mean'] for r in records]))}


class Trainer:
    def __init__(self, config, *, seed=41, device='cpu', threads=1, replay_capacity=1_000_000):
        if threads < 1 or seed < 0:
            raise ValueError('Positive threads and nonnegative seed required')
        self.config = copy.deepcopy(config)
        self.seed, self.threads = int(seed), int(threads)
        torch.set_num_threads(threads)
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
        _, Env, _ = load_native()
        a = config['agent']
        self.env = Env(a['defender_num'],a['boid_state'],a['form_reward'])
        self.controller = 'AdaRes' if a['adaptive'] else 'Res' if a['residual'] else 'RL'
        self.action_dim = self.env.action_dim + int(a['adaptive'])
        self.agent = SAC(config['rl'],self.env.feature1_dim,self.env.feature2_dim,self.action_dim,
                         adaptive=a['adaptive'],device=device)
        self.replay = ReplayBuffer(self.env.state_dim,self.action_dim,replay_capacity)
        self.steps = self.episodes = self.transitions = 0
        self.done = True
        self.observation = None
        self.episode_return = 0.
        self.episode_steps = 0
        self.agility = None
        self.latest_loss = None

    def advance(self):
        if self.steps >= self.config['training']['total_steps']:
            raise ValueError('Declared training budget exhausted')
        if self.done:
            curriculum = self.config['curriculum']
            self.agility = (int(4*self.steps/self.config['training']['total_steps'])*curriculum['ind_agility']
                            + curriculum['init_agility'] if self.config['agent']['curriculum']
                            else curriculum['eva_agility'])
            self.observation, _ = self.env.reset(self.agility,noisy_agility=self.config['agent']['curriculum'])
            self.done, self.episode_return, self.episode_steps = False, 0., 0
        before = self.observation
        if self.steps < self.config['training']['warm_steps']:
            action = np.random.uniform(-1.,1.,(self.env.defender_num,self.action_dim))
            if self.config['agent']['adaptive']:action[:,-1] = .5*action[:,-1]+.5
        else:
            action = self.agent.choose_action(before)
            if self.config['agent']['adaptive']:
                action[:,-1] = np.clip(action[:,-1]+np.random.uniform(-.1,.1),0.,1.)
        successor, reward, done, _ = self.env.step(action,self.controller)
        for i in range(self.env.defender_num):
            self.replay.store(before[i],action[i],reward[i],successor[i],bool(done))
        self.observation = successor
        self.done = bool(done)
        self.steps += 1
        self.transitions += self.env.defender_num
        self.episode_steps += 1
        self.episode_return += float(np.mean(reward))
        # Upstream increments the environment counter BEFORE checking warm_steps:
        # its FIRST update is at step 50000, following the last random action.
        if self.steps >= self.config['training']['warm_steps']:
            self.latest_loss = self.agent.learn(self.replay)
        episode = None
        if done:
            self.episodes += 1
            episode = {'episode':self.episodes,'step':self.steps,'outcome':OUTCOMES[int(done)],
                       'terminal_code':int(done),'physical_time_s':float(self.env.Current_T),
                       'episode_steps':self.episode_steps,'return_mean_vessel':self.episode_return,
                       'curriculum_setpoint':self.agility,'actual_target_agility':float(self.env.attacker.agility)}
        return episode

    def state_dict(self):
        # Deep copy one graph so any NumPy aliases inside the native environment
        # survive. Capture the IN-FLIGHT episode, not just the learner/replay.
        physical = dict(self.env.__dict__)
        physical['attacker'] = dict(self.env.attacker.__dict__)
        physical['defender_list'] = [dict(boat.__dict__) for boat in self.env.defender_list]
        return {'schema':SCHEMA,'upstream':LOCK,'implementation':implementation(),
                'config':copy.deepcopy(self.config),'seed':self.seed,'threads':self.threads,
                'runtime':{'torch':str(torch.__version__),'numpy':np.__version__,'device':str(self.agent.device)},
                'steps':self.steps,'episodes':self.episodes,'transitions':self.transitions,
                'learner':self.agent.state_dict(),'replay':self.replay.state_dict(),
                'episode':copy.deepcopy({'physical':physical,'observation':self.observation,'done':self.done,
                            'return':self.episode_return,'steps':self.episode_steps,'agility':self.agility}),
                'rng':rng_state(), 'latest_loss':self.latest_loss}

    def load_state_dict(self, state):
        if state['schema'] != SCHEMA or state['upstream'] != LOCK or state['implementation'] != implementation():
            raise ValueError('Checkpoint/source mismatch')
        if state['config'] != self.config or state['seed'] != self.seed or state['threads'] != self.threads:
            raise ValueError('Resume must preserve config, seed and thread count')
        current = {'torch':str(torch.__version__),'numpy':np.__version__,'device':str(self.agent.device)}
        if state['runtime'] != current:
            raise ValueError('Exact resume requires the same numerical runtime and device')
        self.agent.load_state_dict(state['learner']); self.replay.load_state_dict(state['replay'])
        self.steps, self.episodes, self.transitions = state['steps'],state['episodes'],state['transitions']
        expected_updates = max(0,self.steps-max(1,self.config['training']['warm_steps'])+1)
        if self.agent.updates != expected_updates or self.transitions != self.steps*self.env.defender_num:
            raise ValueError('Learner/environment/transition counters disagree')
        self.latest_loss = state['latest_loss']
        episode = copy.deepcopy(state['episode']); physical = episode['physical']
        attacker, boats = physical.pop('attacker'), physical.pop('defender_list')
        if len(boats) != self.env.defender_num:
            raise ValueError('Physical checkpoint fleet size mismatch')
        self.env.attacker.__dict__.clear(); self.env.attacker.__dict__.update(attacker)
        for boat, saved in zip(self.env.defender_list,boats):
            boat.__dict__.clear(); boat.__dict__.update(saved)
        self.env.__dict__.update(physical)
        self.observation, self.done = episode['observation'],episode['done']
        self.episode_return,self.episode_steps,self.agility = episode['return'],episode['steps'],episode['agility']
        restore_rng(state['rng'])


def run_training(config, output, *, seed=41, device='cpu', threads=1, stop_at=None, resume=None,
                 evaluate_every=None, evaluation_count=50, evaluation_seed=81000000,
                 checkpoint_every=5000):
    if min(evaluation_count,checkpoint_every) < 1:
        raise ValueError('Positive evaluation count and checkpoint period required')
    stop = config['training']['total_steps'] if stop_at is None else int(stop_at)
    if not 0 < stop <= config['training']['total_steps']:
        raise ValueError('stop-at must be inside the original declared budget; it does not shorten the curriculum')
    period = config['training']['eval_interval'] if evaluate_every is None else int(evaluate_every)
    if period < 1:
        raise ValueError('Positive evaluation interval required')
    out=Path(output)
    if out.exists():
        raise FileExistsError('Use a new output directory, including for a resumed segment')
    parent = load_checkpoint(resume) if resume is not None else None
    if parent is not None and parent['steps'] >= stop:
        raise ValueError('Resume stop-at must be later than the parent step')
    trainer=Trainer(config,seed=seed,device=device,threads=threads)
    if parent is not None:trainer.load_state_dict(parent)
    started=trainer.steps; wall=time.perf_counter(); out.mkdir(parents=True)
    declaration={'config':config,'seed':seed,'stop_at':stop,'full_budget':config['training']['total_steps'],
                 'parent':str(resume) if resume else None,
                 'parent_sha256':hashlib.sha256(Path(resume).read_bytes()).hexdigest() if resume else None,
                 'evaluation_seeds':list(range(evaluation_seed,evaluation_seed+evaluation_count)),
                 'evaluation_period':period,'checkpoint_period':checkpoint_every,
                 'evaluation_rng_isolated':True,'behavior_cloning_updates':0,
                 'selection':'final declared step, not best evaluation score',
                 'task':'native_target_defense_not_sustained_encirclement','upstream':LOCK,
                 'implementation':implementation()}
    json_dump(declaration,out/'config.json')
    with (out/'episodes.jsonl').open('w') as episode_log, (out/'learning.jsonl').open('w') as loss_log:
        while trainer.steps < stop:
            episode=trainer.advance()
            if episode is not None:
                episode_log.write(json.dumps(episode,allow_nan=False)+'\n'); episode_log.flush()
            if trainer.steps % 1000 == 0 or trainer.steps == stop:
                item={'step':trainer.steps,'transitions':trainer.transitions,'updates':trainer.agent.updates,
                      'elapsed_s':time.perf_counter()-wall,'loss':trainer.latest_loss}
                loss_log.write(json.dumps(item,allow_nan=False)+'\n');loss_log.flush()
                print(json.dumps(item,allow_nan=False),flush=True)
            if trainer.steps >= config['training']['warm_steps'] and trainer.steps % period == 0:
                result=evaluate(trainer.agent,config,declaration['evaluation_seeds'])
                result['step']=trainer.steps
                json_dump(result,out/f'evaluation-{trainer.steps:08d}.json')
            if trainer.steps % checkpoint_every == 0:
                atomic_save(trainer.state_dict(),out/'latest.pt')
    atomic_save(trainer.state_dict(),out/'final.pt')
    atomic_save({'schema':'native-arboids-actor-v1','config':config,'source':LOCK,
                 'steps':trainer.steps,'actor':trainer.agent.actor.state_dict()},out/'actor.pt')
    summary={'steps':trainer.steps,'new_steps':trainer.steps-started,'transitions':trainer.transitions,
             'sac_updates':trainer.agent.updates,'behavior_cloning_updates':0,'episodes':trainer.episodes,
             'budget_complete':trainer.steps==config['training']['total_steps'],
             'convergence_established':False,'training_seconds':time.perf_counter()-wall,
             'latest_loss':trainer.latest_loss}
    json_dump(summary,out/'summary.json')
    return summary
