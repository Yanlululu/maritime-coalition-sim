"""Task-adapted ARBoids/SAC training on the common-deadline physical protocol.

The original deterministic conditional Adapter and the previous stochastic
extension are separate explicit choices. Optional fusion BC is counted apart
from real SAC data/updates. Pure SAC rejects all BC. Only real active-vessel
transitions enter replay, and release ends the old lower-control option without
ending the physical mission. This is not a claim of original-paper replication.
"""
from __future__ import annotations
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from control.controller import FusionController
from control.features import observe
from control.sac import CHECKPOINT_FORMAT, SharedSAC, actions_from_joint, pack_observation, read_checkpoint
from control.train import DEFAULTS, Replay
from data.records import atomic_json, canonical_json, file_sha256
from env.scenarios import benchmark_scenes
from env.world import World
from scheduling.engine import mission_boundaries
from scheduling.execution import FleetExecutionController
from .evidence import new_run, source_receipt
from .profiles import apply_profile, profile_digest, PROFILES
from .protocol import adapt_scene, PROTOCOL
from .scheduling import DistanceDispatcher
from .controllers import HungarianBoidsController
from .learner import WarmupSAC


class Mailbox:
    def __init__(self):
        self.action = None
    def action_details(self, world):
        return {'action': self.action}


class TrainingWorld:
    def __init__(self, scene):
        self.world = World(scene)
        self.driver = mission_boundaries(self.world, DistanceDispatcher())
        self.boundary = next(self.driver)
        self.mailbox = Mailbox()
        self.executor = FleetExecutionController(self.mailbox)
        self.steps = 0
        self.return_sum = 0.

    def advance(self, action):
        self.mailbox.action = action
        details = self.executor.action_details(self.world)
        before = self.world.assignments.copy()
        if not np.array_equal(details['action'][before >= 0], np.asarray(action)[before >= 0]):
            raise AssertionError('Standby execution modified an active policy action')
        self.boundary = self.driver.send(details['action'])
        self.steps += 1
        self.return_sum += float(np.mean(self.boundary.reward))
        terminal = np.full(self.world.n_usv, self.boundary.world_done, dtype=bool)
        terminal |= (before >= 0) & (self.world.assignments != before)
        return self.boundary.reward, before >= 0, terminal

    def record(self, phase, step):
        return {'phase': phase, 'global_step': step, 'scene_id': self.world.scene['id'],
            'scene_seed': self.world.scene['seed'], 'n_usv': self.world.n_usv,
            'n_targets': self.world.n_targets, 'elapsed_s': float(self.world.time),
            'physical_steps': self.world.physics_steps, 'control_steps': self.steps,
            'reason': self.world.reason, 'terminal': self.world.done,
            'return': self.return_sum, 'confirmed': int(self.world.confirmed.sum()),
            'completed_target_ids': np.flatnonzero(self.world.confirmed).tolist(),
            'collision': self.world.last_collision,
            'safety_interventions': self.world.safety_filter.interventions,
            'safety_infeasible_predictions': self.world.safety_filter.infeasible_predictions}

    def close(self):
        self.driver.close()


def make_sources(library, profile, multi_deadline):
    library = Path(library)
    manifest = json.loads((library/'manifest.json').read_text())
    if manifest['split'] != 'train':
        raise ValueError('Learning reads only frozen train sources')
    groups = {}
    for entry, source in benchmark_scenes(library):
        key = f"{source['n_usv']}_{source['n_targets']}"
        scene = adapt_scene(source, purpose='training', batch_deadline_s=(
            source['config']['horizon'] if source['n_targets'] == 1 else multi_deadline))
        groups.setdefault(key, []).append(apply_profile(scene, profile))
    if set(groups) != {'3_1','4_1','5_1','6_1','6_3','9_4'}:
        raise ValueError('All declared training groups are required')
    return groups


def train(output, library, *, seed=41, profile='task-guidance-v3', steps=20000,
          bc_steps=6000, bc_updates=2000, mode='fusion', worlds=4,
          adapter='legacy-deterministic-v1', update_every=4, batch_size=128,
          threads=1, checkpoint_every=10000, multi_deadline=240., resume=None, recipe='stabilized-v2'):
    if min(steps,worlds,update_every,batch_size,threads,checkpoint_every) < 1 or worlds > 8:
        raise ValueError('Positive bounded training configuration required')
    if min(bc_steps,bc_updates) < 0 or bool(bc_steps) != bool(bc_updates):
        raise ValueError('BC collection and optimization must both be enabled or disabled')
    if mode not in ('fusion','sac') or mode == 'sac' and (bc_steps or bc_updates):
        raise ValueError('Pure SAC requires zero teacher/BC steps')
    if adapter not in ('legacy-deterministic-v1','conditional-squashed-gaussian-v2'):
        raise ValueError('Declare the Adapter distribution')
    if recipe not in ('legacy-v1','stabilized-v2'):
        raise ValueError('Unknown training recipe')
    stabilized = recipe == 'stabilized-v2'
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    groups = make_sources(library, profile, multi_deadline)
    keys = sorted(groups)
    out = Path(output)
    settings = {**deepcopy(DEFAULTS), 'policy_mode':mode, 'device':'cpu', 'seed':seed,
        'learning_rate':1e-4, 'actor_learning_rate':5e-5,
        'initial_alpha':(1e-4 if mode=='fusion' else .1) if stabilized else .01,
        'theta_init':.5 if stabilized else .2, 'theta_noise':'uniform',
        'initial_log_std':(-2. if mode=='fusion' else -.5) if stabilized else -2.,
        'warmup':2048 if stabilized else 0,
        'critic_updates_before_actor':512 if stabilized else 0,
        'random_action_steps':2048 if stabilized and mode=='sac' else 0,
        'mixture_exploration_probability':.25 if stabilized and mode=='fusion' else 0.,
        'training_recipe':recipe, 'curriculum_steps':0, 'agility_start':1., 'agility_end':1., 'agility_jitter':0.,
        'adapter_distribution':adapter, 'capacity':100000, 'batch_size':batch_size,
        'imitation_steps':bc_steps, 'imitation_updates':bc_updates,
        'task_protocol':PROTOCOL, 'world_config':deepcopy(PROFILES[profile]),
        'control_profile':profile, 'control_profile_sha256':profile_digest(profile),
        'experiment_role':'thesis-development', 'steps':steps, 'update_every':update_every,
        'worlds':worlds, 'threads':threads, 'multi_deadline_s':multi_deadline,
        'training_group_rule':'uniform six groups; random source within group',
        'role_training':'odd source seeds use periodic independent ETA matching, even seeds retain initial matching',
        'training_selection':'last declared RL step; no evaluation ranking selection'}
    parent = read_checkpoint(resume) if resume is not None else None
    parent_sha = file_sha256(resume) if resume is not None else None
    parent_steps = 0
    if parent is not None:
        if parent.get('inference_only') or 'replay' not in parent:
            raise ValueError('Resume requires the full learner/replay checkpoint, not an Actor export')
        parent_manifest=json.loads((Path(resume).parent/'manifest.json').read_text())
        if parent_manifest['fingerprint']!=parent['provenance']['run_fingerprint']:
            raise ValueError('Resume origin does not match the preserved parent run')
        expected_library=file_sha256(Path(library)/'manifest.json')
        if parent_manifest['definition']['library_manifest_sha256']!=expected_library:
            raise ValueError('Resume cannot change the frozen training source library')
        current=source_receipt()['files'];old=parent_manifest['files']
        fixed=[k for k in current if k.startswith(('env/','control/')) or k in
            ('scheduling/execution.py','scheduling/engine.py','thesis/protocol.py','thesis/profiles.py')]
        if any(current[k]!=old.get(k) for k in fixed):
            raise ValueError('Resume cannot silently change dynamics, controller or execution semantics')
        allowed_changes={'steps','threads','observation_schema'}
        if any(parent['config'].get(k)!=v for k,v in settings.items() if k not in allowed_changes):
            raise ValueError('Resume settings must match the parent except total budget and thread allocation')
        parent_steps=int(parent['counters']['rl_world_steps'])
        if steps<=parent_steps:
            raise ValueError('The requested total step budget must exceed the parent checkpoint')
    manifest = new_run(out, {'experiment':'thesis-control-training-v1', 'settings':settings,
        'resume_parent_sha256':parent_sha,'resume_parent_steps':parent_steps,
        'resume_semantics':'learner/replay/RNG retained; start new physical episodes; not live-trajectory continuation' if parent is not None else None,
        'library_manifest_sha256':file_sha256(Path(library)/'manifest.json'),
        'source_scene_ids':{k:[s['id'] for s in groups[k]] for k in keys},
        'formal_evaluation':False,'original_paper_replication':False})
    learner = WarmupSAC(settings)
    settings['observation_schema'] = learner.actor.observation_schema
    replay = Replay(settings['capacity'],learner.actor.observation_dim)
    counters = {'bc_world_steps':0,'bc_member_examples':0,'bc_updates':0,
        'rl_world_steps':0,'rl_member_transitions':0,'rl_updates':0,
        'single_world_steps':0,'multi_world_steps':0,'physical_steps':0,
        'actor_updates':0,'random_action_member_transitions':0,'exploratory_lambda_member_transitions':0,
        'active_lambda_histogram':[0]*10}
    if parent is not None:
        learner.restore(parent['training']);replay.restore(parent['replay'])
        counters=dict(parent['counters'])
        if counters['rl_updates']!=learner.updates:
            raise ValueError('Parent optimizer updates disagree with its counters')
        torch.set_rng_state(parent['torch_rng'])
        rng.bit_generator.state=json.loads(parent['numpy_rng_json'])
    episode_counts = Counter()
    events = (out/'episodes.jsonl').open('ab')
    metrics = (out/'learning.jsonl').open('ab')
    def sample():
        key = keys[int(rng.integers(len(keys)))]
        return TrainingWorld(groups[key][int(rng.integers(len(groups[key])))])
    def end(slot,phase,step):
        record = slot.record(phase,step)
        events.write(canonical_json(record));events.flush()
        if record['terminal']:
            episode_counts[(phase,record['reason'])] += 1
        slot.close()
    def save(name,phase):
        # Full learner, optimizer, replay and RNG, with every count explicit.
        payload={'format':CHECKPOINT_FORMAT,'config':deepcopy(settings),
            'observation_contract':learner.actor.spec.metadata(),
            'training':learner.training_state(),'inference_only':False,
            'task_training_phase':phase,'counters':dict(counters),
            'step':counters['rl_world_steps'],'replay':replay.state_dict(),
            'torch_rng':torch.get_rng_state(),'numpy_rng_json':json.dumps(rng.bit_generator.state),
            'provenance':{'run_fingerprint':manifest['fingerprint'],'source_sha256':manifest['source_sha256'],
                          'profile_sha256':profile_digest(profile),'original_paper_replication':False,
                          'parent_checkpoint_sha256':parent_sha}}
        temp=out/(name+'.tmp');torch.save(payload,temp);temp.replace(out/name)
    slots=[]
    try:
        if bc_steps and parent is None:
            teacher=FusionController(baseline='Boids')
            matcher=HungarianBoidsController()
            state_rows=[];action_rows=[]
            slot=sample()
            for step in range(bc_steps):
                world=slot.world
                if world.scene['seed']%2:
                    matcher._arrival_matching(world)
                packed=pack_observation(observe(world,mode='fusion',schema=learner.actor.observation_schema))
                action=teacher.act(world)
                before_steps=world.physics_steps
                _,mask,_=slot.advance(action)
                state_rows.append(packed[mask].copy());action_rows.append(action[mask].copy())
                counters['bc_world_steps']+=1;counters['bc_member_examples']+=int(mask.sum())
                counters['physical_steps']+=world.physics_steps-before_steps
                if slot.boundary.done:
                    end(slot,'teacher_collection',step+1)
                    slot=sample() if step+1<bc_steps else None
            if slot is not None:end(slot,'teacher_budget_boundary',bc_steps)
            x=torch.as_tensor(np.concatenate(state_rows),dtype=torch.float32)
            y=torch.as_tensor(np.concatenate(action_rows),dtype=torch.float32)
            bc_optimizer=torch.optim.Adam(learner.actor.parameters(),lr=3e-4)
            for update in range(bc_updates):
                indices=torch.as_tensor(rng.integers(len(x),size=256))
                joint,_=learner.actor(x[indices],deterministic=True,with_logprob=False)
                loss=F.mse_loss(joint[:,:2],y[indices])
                bc_optimizer.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(learner.actor.parameters(),10.,error_if_nonfinite=True)
                bc_optimizer.step();counters['bc_updates']+=1
                if (update+1)%250==0 or update+1==bc_updates:
                    metrics.write(canonical_json({'phase':'BC','update':update+1,'loss':float(loss.detach())}));metrics.flush()
                    print(json.dumps({'phase':'BC','update':update+1,'loss':float(loss.detach())}),flush=True)
            del x,y,state_rows,action_rows
        save('initial.pt','resumed_learner_before_new_episodes' if parent is not None else 'after_BC_before_RL' if bc_steps else 'random_before_RL')
        slots=[sample() for _ in range(worlds)]
        matcher=HungarianBoidsController()
        wall=perf_counter();next_save=((parent_steps//checkpoint_every)+1)*checkpoint_every
        while counters['rl_world_steps']<steps:
            used=min(worlds,steps-counters['rl_world_steps'])
            if mode == 'fusion':
                for slot in slots[:used]:
                    if slot.world.scene['seed']%2:
                        matcher._arrival_matching(slot.world)
            observations=[pack_observation(observe(slot.world,mode=mode,
                schema=learner.actor.observation_schema)) for slot in slots[:used]]
            joint=learner.actor.behavior(np.concatenate(observations),explore=True)
            offset=0
            for i,packed in enumerate(observations):
                slot=slots[i];world=slot.world;n=world.n_usv
                chosen=joint[offset:offset+n].copy();offset+=n
                active_before=world.assignments>=0
                if counters['rl_world_steps'] < settings['random_action_steps']:
                    chosen[:,:2]=rng.uniform(-1.,1.,(n,2))
                    counters['random_action_member_transitions']+=int(active_before.sum())
                if mode=='fusion' and settings['mixture_exploration_probability']>0:
                    explore=(rng.random(n)<settings['mixture_exploration_probability']) & active_before
                    chosen[explore,2]=rng.uniform(0.,1.,int(explore.sum()))
                    counters['exploratory_lambda_member_transitions']+=int(explore.sum())
                bins=np.minimum(9,(chosen[active_before,2]*10).astype(int))
                counters['active_lambda_histogram']=(np.asarray(counters['active_lambda_histogram'])+np.bincount(bins,minlength=10)).tolist()
                command=actions_from_joint(packed,chosen,mode,learner.actor.observation_schema)
                old_steps=world.physics_steps
                rewards,active,terminal=slot.advance(command)
                successor=pack_observation(observe(world,mode=mode,schema=learner.actor.observation_schema))
                replay.add(packed[active],chosen[active],np.asarray(rewards)[active],successor[active],terminal[active])
                counters['rl_world_steps']+=1;counters['rl_member_transitions']+=int(active.sum())
                counters['physical_steps']+=world.physics_steps-old_steps
                counters['single_world_steps' if world.n_targets==1 else 'multi_world_steps']+=1
                step=counters['rl_world_steps']
                if step>=settings['warmup'] and replay.size>=batch_size and step%update_every==0:
                    values=learner.update(replay.sample(batch_size,rng,'cpu'))
                    counters['rl_updates']+=1
                    counters['actor_updates']=learner.actor_updates
                    if counters['rl_updates']%100==0:
                        row={'phase':'RL','world_step':step,'updates':learner.updates,**values}
                        metrics.write(canonical_json(row));metrics.flush()
                if slot.boundary.done:
                    end(slot,'RL',step);slots[i]=sample()
            if counters['rl_world_steps']>=next_save:
                save(f"step-{counters['rl_world_steps']:08d}.pt",'RL')
                print(json.dumps({'phase':'RL',**counters,'wall_elapsed_s':perf_counter()-wall}),flush=True)
                next_save+=checkpoint_every
        for slot in slots:end(slot,'RL_budget_boundary',counters['rl_world_steps'])
        slots=[]
        save('final.pt','RL_complete_budget_not_convergence')
        summary={'status':'executed_declared_budget','convergence_claim':False,'formal_evaluation':False,
            'counters':dict(counters),'new_rl_world_steps':counters['rl_world_steps']-parent_steps,
            'parent_checkpoint_sha256':parent_sha,'episode_counts_scope':'this invocation only','episode_counts':{f'{k[0]}:{k[1]}':v for k,v in episode_counts.items()},
            'checkpoint_sha256':file_sha256(out/'final.pt'),'source_sha256':manifest['source_sha256'],
            'control_profile':profile,'profile_sha256':profile_digest(profile),
            'adapter_distribution':learner.actor.adapter_distribution,'selected_checkpoint':'final.pt',
            'training_recipe':recipe,'learning_starts_world_step':settings['warmup'],
            'critic_updates_before_actor':settings['critic_updates_before_actor'],
            'evaluation_lambda_clamping':False}
        atomic_json(out/'training.json',summary)
        return summary
    finally:
        for slot in slots:slot.close()
        events.close();metrics.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--library',type=Path,default=Path('data/benchmarks_v12/train'))
    p.add_argument('--seed',type=int,default=41);p.add_argument('--profile',choices=list(PROFILES),default='task-guidance-v3')
    p.add_argument('--steps',type=int,default=20000);p.add_argument('--bc-steps',type=int,default=6000);p.add_argument('--bc-updates',type=int,default=2000)
    p.add_argument('--mode',choices=['fusion','sac'],default='fusion');p.add_argument('--worlds',type=int,default=4)
    p.add_argument('--adapter',choices=['legacy-deterministic-v1','conditional-squashed-gaussian-v2'],default='legacy-deterministic-v1')
    p.add_argument('--update-every',type=int,default=4);p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--threads',type=int,default=1);p.add_argument('--checkpoint-every',type=int,default=10000)
    p.add_argument('--recipe',choices=['legacy-v1','stabilized-v2'],default='stabilized-v2')
    p.add_argument('--resume',type=Path,help='Full learner checkpoint; preserve original seed/mode/settings, use a new output directory')
    a=p.parse_args();report=train(a.out,a.library,seed=a.seed,profile=a.profile,steps=a.steps,bc_steps=a.bc_steps,
        bc_updates=a.bc_updates,mode=a.mode,worlds=a.worlds,adapter=a.adapter,update_every=a.update_every,
        batch_size=a.batch_size,threads=a.threads,checkpoint_every=a.checkpoint_every,resume=a.resume,recipe=a.recipe)
    print(json.dumps(report))

if __name__=='__main__':main()
