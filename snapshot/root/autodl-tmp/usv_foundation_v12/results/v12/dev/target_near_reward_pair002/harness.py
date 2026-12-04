"""Private paired continuation for a missing target-near reward; never a release model."""
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
import argparse, copy, hashlib, importlib.util, json, math, os, shutil, subprocess, sys, time, traceback

ROOT=Path('/root/autodl-tmp/usv_foundation_v12')
OUT=ROOT/'results/v12/dev/target_near_reward_pair002'
PREDECESSOR=ROOT/'results/v12/dev/target_near_reward_pair001'
MAIN=ROOT/'results/v12/main_training_attempt003/fusion_seed_41'
DEPENDENCY=ROOT/'results/v12/dev/large_batch_conditional001'
ARMS=('original_reward','target_near_cost')
BUDGET=80000
FORMAT='usv-private-target-near-reward-pair-v1-NOT-FORMAL'
def now():return datetime.now(timezone.utc).isoformat()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def write(path,record):
    with Path(path).open('x') as f:json.dump(record,f,indent=2,allow_nan=False);f.write('\n')
def emit(f,row):f.write(json.dumps(row,allow_nan=False)+'\n');f.flush()
def support():
    s=importlib.util.spec_from_file_location('target_near_support',OUT/'support.py')
    module=importlib.util.module_from_spec(s);s.loader.exec_module(module);module.OUT=OUT
    return module

def prepare():
    assert {p.name for p in OUT.iterdir()}=={'harness.py'}
    os.sched_setaffinity(0,{193})
    os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    # Preserve the exact predecessor parent; only fix the diagnostic's object hashing.
    os.link(PREDECESSOR/'parent.pt',OUT/'parent.pt')
    cfg=json.loads((MAIN/'config.json').read_text())
    expected=cfg['training_source_sha256']
    originals={str(p.relative_to(ROOT)).replace('\\','/'):sha(p)
        for folder in ('env','control','scheduling','data') for p in sorted((ROOT/folder).glob('*.py'))}
    originals['evaluate_foundation.py']=sha(ROOT/'evaluate_foundation.py')
    assert all(originals[k]==v for k,v in expected.items())
    for arm in ARMS:
        code=OUT/arm/'code';code.mkdir(parents=True)
        for relative in originals:
            target=code/relative;target.parent.mkdir(exist_ok=True)
            shutil.copyfile(ROOT/relative,target)
    path=OUT/ARMS[1]/'code/env/world.py'
    old=path.read_text()
    anchor='        self.control_steps += 1\n'
    assert old.count(anchor)==1
    addition='''        # Private reward-only diagnostic: current unfinished-target distance.
        # No future target model, action override, altered terminal or deadline.
        active_targets = np.flatnonzero(~self.confirmed)
        if len(active_targets):
            near_distance = np.linalg.norm(
                self.state[:, None, :2] - self.target_pos[None, active_targets, :], axis=2).min(axis=1)
            local_risk = np.clip((self.r_min - near_distance) / (self.r_min - self.r_safe), 0., 1.) ** 2
            reward -= 2. * elapsed * local_risk * (original >= 0)
'''
    path.write_text(old.replace(anchor,addition+anchor))
    shutil.copyfile(ROOT/'results/v12/dev/uniform_reuse_pair001/support.py',OUT/'support.py')
    with (OUT/'resource_checks.jsonl').open('x') as log:support().guard(log,'prepare_parent_metadata',[193])
    import torch
    torch.set_num_threads(1)
    parent=torch.load(OUT/'parent.pt',map_location='cpu',weights_only=True,mmap=True)
    assert parent['config']['seed']==41 and parent['config']['mission_training']
    assert parent['config']['training_source_sha256']==expected
    assert parent['config']['world_config']=={} and parent['imitation_updates']==4000
    paths={arm:{relative:sha(OUT/arm/'code'/relative) for relative in originals} for arm in ARMS}
    changed=[r for r in originals if paths[ARMS[0]][r]!=paths[ARMS[1]][r]]
    assert changed==['env/world.py']
    multi_source=MAIN/'multi_dev_000400000/evaluation_manifest.json'
    multi=json.loads(multi_source.read_text())
    assert len(multi['jobs'])==32
    write(OUT/'multi_jobs.json',multi['jobs'])
    protocol=dict(schema='usv-target-near-local-credit-pair-v1',created_at_utc=now(),
        harness_sha256=sha(__file__),support_sha256=sha(OUT/'support.py'),source_sha256=paths,
        parent_sha256=sha(OUT/'parent.pt'),parent_step=parent['step'],parent_RL_updates=parent['training']['updates'],
        parent_selection='Same400k inode retained by predecessor at preparation time; not selected by dev performance.',
        predecessor_protocol_sha256=sha(PREDECESSOR/'protocol.json'),
        preflight_correction='Generic tensor digest used repr for RNG/SafetyFilter objects, introducing process-address differences. Use existing canonical snapshot_hash; keep failed first preflight and unchanged intervention/parent/budget.',
        parent_config=parent['config'],multi_jobs_sha256=sha(OUT/'multi_jobs.json'),
        manifest_sha256={s:sha(ROOT/f'data/benchmarks_v12/{s}/manifest.json') for s in ('train','dev')},
        rationale='At both100k and400k all11 observed target-collision vessels had no hull-near dense penalty during their last10s. Test local target-near feedback as a possible learning fix; this is not a proven cause.',
        source_audit_sha256='59dd231d4022e35565a8e4548211fd5f48eb2f6d790340d8f52b6c28d6d16663',
        intervention='Assigned action-time vessels receive -2*actual_elapsed*clip((r_min-nearest_unfinished_target_distance)/(r_min-r_safe),0,1)^2 at the true step endpoint. All original reward terms remain. No physical dynamics or action change.',
        magnitude='At most2 reward units per physical second per assigned vessel; zero outside13m. This is reward shaping, not a policy-invariance claim.',
        arms=list(ARMS),new_World_steps_per_arm=BUDGET,new_RL_updates_per_arm=38001,
        replay='Fresh empty200k Replay in BOTH arms; no approximate relabeling of parent rows without exact elapsed times. Full parent actor/critics/targets/Adam/temperature state retained. Fresh physical worlds; not uninterrupted trajectory continuation.',
        collection='One single and one multi worker, original Fixed3Parallel/NearestDistance scheduling distribution, L_agi1, frozen train scenarios.',
        new_BC_updates=0,historical_BC_updates=4000,validation_local_steps=[0,20000,40000,60000,80000],
        validation='Same100 single dev cases and32 multi dev jobs for both arms; all actual trajectories/events kept. Raw rewards across different objectives are not a performance comparison.',
        screen=dict(points=[60000,80000],single_safe_loss_max=5,single_extra_collisions_max=2,
            multi_safe_min=2,multi_safe_improvement_min=2,multi_fewer_collisions_min=3,multi_confirmations_no_fewer=True,zero_constraints=True),
        conditional_queue='Run only if the registered large-batch pure-SAC trial completes and fails its original screen. Otherwise record NOT_RUN; no automatic alternate launch.',
        dependency_protocol_sha256='ba527917eb4b3cbe5ea9151361358ff21cb7652849f441b8166903595016f63d',
        CPU_affinity=[196,203],minimum_RAM_GiB=4,total_target_cores=18,
        formal_release_eligible=False,automatic_adoption=False,automatic_extension=False,
        adoption_requirement='Any favorable result still requires an explicit fair common-reward decision and independently initialized main policies; no private checkpoint promotion.')
    write(OUT/'protocol.json',protocol)
    print(json.dumps(dict(prepared=True,parent_step=parent['step'],parent_RL_updates=parent['training']['updates'],
        parent_sha256=protocol['parent_sha256'],protocol_sha256=sha(OUT/'protocol.json'),World_steps=0,RL_updates=0)))

def verify():
    p=json.loads((OUT/'protocol.json').read_text())
    assert p['harness_sha256']==sha(__file__) and p['parent_sha256']==sha(OUT/'parent.pt')
    assert sha(OUT/'support.py')==p['support_sha256'] and sha(OUT/'multi_jobs.json')==p['multi_jobs_sha256']
    for arm,files in p['source_sha256'].items():
        for relative,digest in files.items():assert sha(OUT/arm/'code'/relative)==digest,(arm,relative)
    for split,digest in p['manifest_sha256'].items():assert sha(ROOT/f'data/benchmarks_v12/{split}/manifest.json')==digest
    return p

def configure(arm,cpus):
    os.sched_setaffinity(0,set(cpus))
    os.environ.update(OMP_NUM_THREADS=str(len(cpus)),MKL_NUM_THREADS=str(len(cpus)),OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    sys.path.insert(0,str(OUT/arm/'code'))
    import torch
    torch.set_num_threads(len(cpus));torch.set_num_interop_threads(1)

def preflight_arm(arm):
    p=verify();configure(arm,[193])
    import numpy as np
    from env.world import World
    from data.records import snapshot_hash
    scenes=[]
    for near in (False,True):
        source=json.loads((ROOT/'data/benchmarks_v12/train/3_1/000.json').read_text())
        # Explicit synthetic unit fixture only; never inserted into Replay/library/data.
        if near:
            source['usv_state'][0][:2]=(np.asarray(source['target_pos'][0])+[10.,0.]).tolist()
        world=World(source);initial=world.save_state();records=[]
        while not world.done and len(records)<4:
            start=world.time;old_assignment=world.assignments.copy()
            reward=world.step(np.zeros((world.n_usv,2)))
            ids=np.flatnonzero(~world.confirmed)
            penalty=np.zeros(world.n_usv)
            if len(ids):
                d=np.linalg.norm(world.state[:,None,:2]-world.target_pos[None,ids],axis=2).min(axis=1)
                penalty=2*(world.time-start)*np.clip((world.r_min-d)/(world.r_min-world.r_safe),0,1)**2*(old_assignment>=0)
            records.append(dict(physical_snapshot_sha256=snapshot_hash(world.save_state()),reward=reward.tolist(),expected_penalty=penalty.tolist(),elapsed=world.time-start))
        scenes.append(dict(synthetic_near_fixture=near,initial_sha256=snapshot_hash(initial),steps=records))
    write(OUT/arm/'preflight.json',dict(arm=arm,scenes=scenes,optimizer_updates=0,Replay_rows=0))

def preflight():
    verify()
    for arm in ARMS:subprocess.run([sys.executable,__file__,'preflight_arm','--arm',arm],check=True)
    a,b=[json.loads((OUT/arm/'preflight.json').read_text()) for arm in ARMS]
    nonzero=0;steps=0
    for sa,sb in zip(a['scenes'],b['scenes']):
        assert sa['initial_sha256']==sb['initial_sha256'] and len(sa['steps'])==len(sb['steps'])
        for ra,rb in zip(sa['steps'],sb['steps']):
            assert ra['physical_snapshot_sha256']==rb['physical_snapshot_sha256']
            for x,y,c in zip(ra['reward'],rb['reward'],rb['expected_penalty']):
                assert math.isclose(x-y,c,rel_tol=2e-6,abs_tol=2e-6),(x,y,c)
                nonzero+=c>0
            steps+=2
    assert nonzero>0
    write(OUT/'preflight.json',dict(passed=True,World_steps=steps,optimizer_updates=0,
        nonzero_penalty_vessel_steps=nonzero,physical_snapshots_bit_identical=True,
        synthetic_fixture_only=True,source_sha256={arm:sha(OUT/arm/'preflight.json') for arm in ARMS}))
    print(json.dumps(dict(preflight_passed=True,World_steps=steps,summary_sha256=sha(OUT/'preflight.json'))))

def run_arm(arm):
    p=verify();configure(arm,[196,203]);h=support()
    import numpy as np,torch
    from control.sac import SharedSAC
    from control.train import Replay,validate,add_collected_transition
    from control.collectors import ProcessCollector
    from control.controller import FusionController
    from scheduling.execution import ensure_fleet_execution_controller
    import evaluate_foundation as ev
    out=OUT/arm; (out/'raw').mkdir()
    parent=torch.load(OUT/'parent.pt',map_location='cpu',weights_only=True,mmap=True)
    cfg=copy.deepcopy(parent['config']);cfg.update(worlds=2,workers=2,threads=2,validation_workers=2,
        train_library=str(ROOT/'data/benchmarks_v12/train'),dev_library=str(ROOT/'data/benchmarks_v12/dev'))
    assert cfg['capacity']==200000 and cfg['mission_training'] and cfg['world_config']=={}
    sac=SharedSAC(cfg);sac.restore(copy.deepcopy(parent['training']))
    replay=Replay(200000,sac.actor.observation_dim)
    rng=np.random.default_rng();rng.bit_generator.state=copy.deepcopy(parent['numpy_rng'])
    replay_rng=np.random.default_rng(120604)
    torch.set_rng_state(parent['torch_cpu_rng'].clone())
    identity=dict(learner=h.digest(sac.training_state()),episode_rng=h.digest(rng.bit_generator.state),
        replay_rng=h.digest(replay_rng.bit_generator.state),torch_rng=h.digest(torch.get_rng_state()),Replay_rows=0)
    assert identity['learner']==h.digest(parent['training'])
    write(out/'initial_identity.json',identity)
    local=updates=chunk=0;raw=[];losses={};started=time.monotonic()
    def checkpoint(full=False):
        path=out/f'actor_{local:06d}.pt'
        state=dict(format=FORMAT,actor=sac.actor.state_dict(),actor_config=sac.actor.distribution_config(),
            local_step=local,new_RL_updates=updates,parent_sha256=p['parent_sha256'],formal_release_eligible=False)
        if full:state.update(training=sac.training_state(),replay=replay.state_dict(),
            episode_rng=rng.bit_generator.state,replay_rng=replay_rng.bit_generator.state,torch_rng=torch.get_rng_state())
        with path.open('xb') as f:torch.save(state,f)
        return path
    def measure(path):
        training_rng=torch.get_rng_state().clone()
        single=validate(sac.actor,cfg,p['parent_step']+local)
        single.update(local_step=local,new_RL_updates=updates,arm=arm)
        with (out/'single_validation.jsonl').open('a') as f:emit(f,single)
        checksum=sha(path);key=(str(path),'ARBoids',41,'cpu')
        controller=ensure_fleet_execution_controller(FusionController(baseline='ARBoids',actor=sac.actor,training=True,seed=41))
        ev._CONTROLLERS[key]=(controller,copy.deepcopy(controller.save_state()))
        directory=out/f'multi_dev_{local:06d}';directory.mkdir()
        jobs=copy.deepcopy(json.loads((OUT/'multi_jobs.json').read_text()))
        for index,job in enumerate(jobs):
            job.update(out=str(directory),record_path=f'records/{index:03d}_{job["method"]}.json',
                fingerprint=hashlib.sha256((sha(OUT/'protocol.json')+checksum).encode()).hexdigest(),
                checkpoint=str(path),checkpoint_sha256=checksum,trained_seed=41,
                controller_role='private_bound_reward_diagnostic_NOT_FORMAL')
        write(directory/'evaluation_manifest.json',dict(jobs=jobs,formal_evaluation=False,protocol_sha256=sha(OUT/'protocol.json')))
        # No random policy construction; all episode dynamics are real and deterministic.
        records=[ev._run_episode(job) for job in jobs]
        del ev._CONTROLLERS[key]
        assert torch.equal(training_rng,torch.get_rng_state()),'Validation consumed learner RNG'
        multi=dict(episodes=len(records),safe_successes=sum(r['safe_success'] for r in records),
            collisions=sum(r['reason'].endswith('collision') for r in records),
            confirmed_targets=sum(r['confirmed_count'] for r in records),
            constraint_violations=sum(r['constraint_violations'] for r in records),
            terminal_counts=dict(Counter(r['reason'] for r in records)))
        row=dict(local_step=local,new_RL_updates=updates,
            single={k:single[k] for k in ('episodes','successes','collisions','timeouts')},multi=multi)
        with (out/'validation.jsonl').open('a') as f:emit(f,row)
        print(json.dumps(dict(arm=arm,validation=row)),flush=True)
    def save_raw():
        nonlocal raw,chunk
        keys=('state','joint','rewards','successor','replay_mask','policy_terminal','action_time_assignments',
            'physical_successor_assignments','successor_assignments','policy_action','executed_action','idle_override')
        arrays={key:np.concatenate([r[key] for r in raw]) for key in keys}
        arrays.update(offsets=np.r_[0,np.cumsum([len(r['state']) for r in raw])],
            world_terminal=np.array([r['terminal'] for r in raw]),absolute_step=np.array([r['record']['step'] for r in raw]),
            scenario_id=np.array([r['record']['scenario_id'] for r in raw]),episode_id=np.array([r['record']['episode_id'] for r in raw]))
        with (out/'raw'/f'{chunk:04d}.npz').open('xb') as f:np.savez_compressed(f,**arrays)
        raw=[];chunk+=1
    with (out/'training.jsonl').open('x',buffering=1) as log:
        h.guard(log,'initial_validation',[196,203]);measure(checkpoint())
        with ProcessCollector(cfg,rng,sac.actor,parent['episodes_started']) as collector:
            while local<BUDGET:
                if local%1000==0:h.guard(log,f'{arm}:{local}',[196,203])
                for row in collector.batch(p['parent_step']+local,BUDGET-local):
                    local+=1;add_collected_transition(replay,row);raw.append(row)
                    if row['terminal']:emit(log,{**row['record'],'local_step':local})
                    if local>=4000 and local%2==0:
                        losses=sac.update(replay.sample(256,replay_rng,sac.device));updates+=1
                        assert all(math.isfinite(v) for v in losses.values())
                if local%1000==0:emit(log,dict(event='progress',local_step=local,new_RL_updates=updates,wall_seconds=time.monotonic()-started,**losses))
                if local%2000==0:save_raw()
                if local%20000==0:measure(checkpoint(full=local==BUDGET))
            for row in collector.unfinished_records(p['parent_step']+local):emit(log,{**row,'administrative_censor_not_terminal':True})
    if raw:save_raw()
    assert updates==38001 and local==BUDGET
    write(out/'summary.json',dict(World_steps=local,new_RL_updates=updates,new_BC_updates=0,
        final_full_sha256=sha(out/f'actor_{BUDGET:06d}.pt')))

def compare():
    p=verify()
    assert json.loads((OUT/ARMS[0]/'initial_identity.json').read_text())==json.loads((OUT/ARMS[1]/'initial_identity.json').read_text())
    by={arm:{r['local_step']:r for r in map(json.loads,(OUT/arm/'validation.jsonl').read_text().splitlines())} for arm in ARMS}
    assert by[ARMS[0]][0]['single']==by[ARMS[1]][0]['single'] and by[ARMS[0]][0]['multi']==by[ARMS[1]][0]['multi']
    points=[]
    for step in (20000,40000,60000,80000):
        a,b=(by[arm][step] for arm in ARMS)
        conditions=dict(single_safe_retained=b['single']['successes']>=a['single']['successes']-5,
            single_collision_limit=b['single']['collisions']<=a['single']['collisions']+2,
            multi_safe_absolute=b['multi']['safe_successes']>=2,
            multi_safe_improved=b['multi']['safe_successes']>=a['multi']['safe_successes']+2,
            multi_collision_reduced=b['multi']['collisions']<=a['multi']['collisions']-3,
            multi_confirmations_retained=b['multi']['confirmed_targets']>=a['multi']['confirmed_targets'],
            zero_constraints=a['multi']['constraint_violations']==b['multi']['constraint_violations']==0)
        points.append(dict(local_step=step,control=a,candidate=b,conditions=conditions,passed=all(conditions.values())))
    write(OUT/'comparison.json',dict(at_utc=now(),points=points,
        diagnostic_screen_met=all(r['passed'] for r in points[-2:]),protocol_sha256=sha(OUT/'protocol.json'),
        formal_release_eligible=False,automatic_adoption=False,convergence_claim=False))

def run_when_ready():
    p=verify();os.sched_setaffinity(0,{196,203})
    assert json.loads((OUT/'preflight.json').read_text())['passed']
    write(OUT/'queue_receipt.json',dict(at_utc=now(),pid=os.getpid(),pgid=os.getpgrp(),protocol_sha256=sha(OUT/'protocol.json')))
    while not (DEPENDENCY/'comparison.json').exists():
        if (DEPENDENCY/'interrupted.json').exists():raise RuntimeError('Dependency interrupted; no automatic substitution')
        if (DEPENDENCY/'not_run.json').exists():
            write(OUT/'not_run.json',dict(at_utc=now(),reason='Previous registered path not run; await research interpretation'));return
        time.sleep(30)
    assert sha(DEPENDENCY/'protocol.json')==p['dependency_protocol_sha256']
    c=json.loads((DEPENDENCY/'comparison.json').read_text())
    if c['diagnostic_screen_met']:
        write(OUT/'not_run.json',dict(at_utc=now(),reason='Large-batch trial passed; interpret it before another intervention'));return
    with (OUT/'resource_admission.jsonl').open('x') as log:admission=support().guard(log,'before_new_pair',[196,203])
    write(OUT/'launch_receipt.json',dict(at_utc=now(),pid=os.getpid(),cpus=[196,203],admission=admission,dependency_comparison_sha256=sha(DEPENDENCY/'comparison.json')))
    for arm in ARMS:subprocess.run([sys.executable,__file__,'run_arm','--arm',arm],check=True)
    compare()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','preflight','preflight_arm','run_arm','run_when_ready','compare'])
    parser.add_argument('--arm',choices=ARMS);args=parser.parse_args()
    try:
        if args.command in ('preflight_arm','run_arm'):globals()[args.command](args.arm)
        else:globals()[args.command]()
    except BaseException:
        if (OUT/'protocol.json').exists() and not (OUT/'interrupted.json').exists():write(OUT/'interrupted.json',dict(at_utc=now(),error=traceback.format_exc()))
        raise
