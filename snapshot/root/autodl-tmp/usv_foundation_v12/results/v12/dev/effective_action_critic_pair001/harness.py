"""Matched private Critic-input diagnostic; no change to production execution."""
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
import argparse, copy, hashlib, importlib.util, json, math, os, shutil, subprocess, sys, time, traceback

ROOT=Path('/root/autodl-tmp/usv_foundation_v12')
OUT=ROOT/'results/v12/dev/effective_action_critic_pair001'
PARENT=ROOT/'results/v12/dev/target_near_reward_pair002/parent.pt'
PARENT_SHA='b5c9ccfe1d9c8fc575822def5f270673247e6f62a33528430fc035a91686c88c'
ARMS=('masked_effective_action','observed_effective_action')
CPUS={ARMS[0]:[196,203],ARMS[1]:[197,199]}
BUDGET=80000
FORMAT='usv-private-effective-action-critic-pair-v1-NOT-FORMAL'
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
    s=importlib.util.spec_from_file_location('effective_action_support',OUT/'support.py')
    module=importlib.util.module_from_spec(s);s.loader.exec_module(module);module.OUT=OUT
    return module
def prepare():
    assert {p.name for p in OUT.iterdir()}=={'harness.py'}
    assert sha(PARENT)==PARENT_SHA
    os.link(PARENT,OUT/'parent.pt')
    originals={str(p.relative_to(ROOT)).replace('\\','/'):sha(p)
        for folder in ('env','control','scheduling','data') for p in sorted((ROOT/folder).glob('*.py'))}
    originals['evaluate_foundation.py']=sha(ROOT/'evaluate_foundation.py')
    for arm in ARMS:
        code=OUT/arm/'code';code.mkdir(parents=True)
        for relative in originals:
            target=code/relative;target.parent.mkdir(exist_ok=True);shutil.copyfile(ROOT/relative,target)
        path=code/'control/sac.py';source=path.read_text()
        anchor='self.joint_action = nn.Linear(2 if self.spec.policy_mode == "sac" else 3, WIDTH // 4)'
        assert source.count(anchor)==1
        source=source.replace(anchor,anchor.replace('else 3','else 5'))
        old='        joint_features = F.leaky_relu(self.joint_action(joint[:, :self.joint_action.in_features]))'
        extra=('torch.zeros_like(joint[:, :2])' if arm==ARMS[0] else
               '(1.0 - joint[:, 2:3]) * state[:, EGO_DIM:BOIDS_END] + joint[:, 2:3] * joint[:, :2]')
        new='''        if self.spec.policy_mode == "sac":
            features = joint[:, :2]
        else:
            # Preserve all original Decision/Adapter inputs. The extra channels
            # are algebraic present-action features, not future state forecasts.
            effective = EXTRA
            features = torch.cat((joint[:, :3], effective), dim=1)
        joint_features = F.leaky_relu(self.joint_action(features))'''.replace('EXTRA',extra)
        assert source.count(old)==1
        path.write_text(source.replace(old,new))
    shutil.copyfile(ROOT/'results/v12/dev/uniform_reuse_pair001/support.py',OUT/'support.py')
    source_jobs=ROOT/'results/v12/main_training_attempt003/fusion_seed_41/multi_dev_000400000/evaluation_manifest.json'
    jobs=json.loads(source_jobs.read_text())['jobs'];assert len(jobs)==32
    write(OUT/'multi_jobs.json',jobs)
    source_hashes={arm:{relative:sha(OUT/arm/'code'/relative) for relative in originals} for arm in ARMS}
    assert [r for r in originals if source_hashes[ARMS[0]][r]!=source_hashes[ARMS[1]][r]]==['control/sac.py']
    protocol=dict(schema='usv-effective-action-critic-pair-v1',created_at_utc=now(),
        harness_sha256=sha(__file__),support_sha256=sha(OUT/'support.py'),source_sha256=source_hashes,
        original_source_sha256=originals,parent_sha256=PARENT_SHA,parent_step=400000,parent_RL_updates=198001,
        parent_selection='Same fixed400k seed41 parent already retained by the reward pair; no new performance selection.',
        mechanism='Full MOE/Decision/conditional Gaussian Adapter and twin Critic remain. Both Critic action embeddings have5 inputs: original Decision2+theta1, plus2 zero channels in control or exact current pre-filter fused thrust in candidate. No action/Actor/observation/reward/physics/safety/target/deadline modification.',
        rationale='Observed nonzero Q variation and input gradients along physical-action-equivalent joint coordinates motivate testing an explicit algebraic feature. They do not prove causation or predict improvement.',
        evidence_sha256=['e22031f4cc76becb29c89ea309751c138163dc487177a54d4efa5b029badda0e','ca8b81681d003f86540701c3b3d9c5087bb90a4c209a25a095975dc8cedf217d'],
        initialization='Both critic and target first-layer weights and Adam first/second moments are identically zero-padded from3 to5 channels; original values and all other learner state retained. Initial Actor and Q equivalence checked. No preflight weights retained.',
        replay='Identical parent200k real FIFO rows restored; new independent Replay RNG126142 common to both. Fresh physical episodes from parent episode RNG; not exact continuation of unsaved live Worlds.',
        device='cuda:0 for both, TF32false, deterministic algorithms, CUBLAS4096:8; parent was CPU. Common new CUDA RNG126142; CPU RNG restored. No bit-identical continuation-to-parent numerical claim.',
        arms=list(ARMS),new_World_steps_per_arm=BUDGET,new_RL_updates_per_arm=40000,new_BC_updates=0,historical_BC_updates=4000,
        collection='One single and one multi worker, original reward and scheduler mixture, L_agi1, frozen train scenes only.',
        validation_steps=[0,20000,40000,60000,80000],validation='100 identical dev single scenes plus32 identical multi jobs per point, CPU inference; all terminal outcomes and multi trajectories retained.',
        screen=dict(points=[60000,80000],single_safe_loss_max=5,single_extra_collisions_max=2,
            multi_safe_min=2,multi_safe_improvement_min=2,multi_fewer_collisions_min=3,multi_confirmations_no_fewer=True,zero_constraints=True),
        resources=dict(cpus=CPUS,learner_threads=1,physics_workers_per_arm=2,GPU_fraction_per_arm=.10,
            minimum_RAM_GiB=4,minimum_GPU_free_MiB=4096,minimum_disk_GiB=2,total_CPU_target=18),
        manifest_sha256={s:sha(ROOT/f'data/benchmarks_v12/{s}/manifest.json') for s in ('train','dev')},
        multi_jobs_sha256=sha(OUT/'multi_jobs.json'),formal_release_eligible=False,automatic_adoption=False,automatic_extension=False,
        adoption_requirement='A favorable development screen requires a separate fair main-training decision and clean integration; no private pilot is a formal checkpoint.')
    write(OUT/'protocol.json',protocol)
    print(json.dumps(dict(prepared=True,protocol_sha256=sha(OUT/'protocol.json'),new_World_steps=0,new_RL_updates=0)))
def verify():
    p=json.loads((OUT/'protocol.json').read_text())
    assert sha(__file__)==p['harness_sha256'] and sha(OUT/'parent.pt')==p['parent_sha256']
    assert sha(OUT/'support.py')==p['support_sha256'] and sha(OUT/'multi_jobs.json')==p['multi_jobs_sha256']
    for arm,files in p['source_sha256'].items():
        for relative,digest in files.items():assert sha(OUT/arm/'code'/relative)==digest,(arm,relative)
    for split,digest in p['manifest_sha256'].items():assert sha(ROOT/f'data/benchmarks_v12/{split}/manifest.json')==digest
    return p
def configure(arm,cuda):
    os.sched_setaffinity(0,set(CPUS[arm]))
    os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
        CUBLAS_WORKSPACE_CONFIG=':4096:8',CUDA_VISIBLE_DEVICES='0' if cuda else '')
    sys.path.insert(0,str(OUT/arm/'code'))
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    if cuda:torch.cuda.set_per_process_memory_fraction(.10,0)
def padded_state(parent,sac):
    import torch
    state=copy.deepcopy(parent['training'])
    weights=('q1.joint_action.weight','q2.joint_action.weight')
    def padded(t):
        assert tuple(t.shape)==(128,3)
        return torch.cat((t,torch.zeros((128,2),dtype=t.dtype,device=t.device)),dim=1)
    for role in ('critic','target'):
        for name in weights:state[role][name]=padded(state[role][name])
    names=[name for name,_ in sac.critic.named_parameters()]
    ids=[i for group in state['critic_optimizer']['param_groups'] for i in group['params']]
    assert len(ids)==len(names)
    for name,i in zip(names,ids):
        if name in weights:
            for key in ('exp_avg','exp_avg_sq','max_exp_avg_sq'):
                if key in state['critic_optimizer']['state'][i]:
                    state['critic_optimizer']['state'][i][key]=padded(state['critic_optimizer']['state'][i][key])
    return state
def construct(arm,cuda):
    import numpy as np,torch
    from control.sac import SharedSAC
    from control.train import Replay
    parent=torch.load(OUT/'parent.pt',map_location='cpu',weights_only=True,mmap=True)
    assert parent['step']==400000 and parent['training']['updates']==198001 and parent['imitation_updates']==4000
    cfg=copy.deepcopy(parent['config']);cfg.update(device='cuda:0' if cuda else 'cpu',threads=1,worlds=2,workers=2,validation_workers=2,
        train_library=str(ROOT/'data/benchmarks_v12/train'),dev_library=str(ROOT/'data/benchmarks_v12/dev'))
    assert cfg['world_config']=={} and cfg['mission_training'] and cfg['capacity']==200000
    sac=SharedSAC(cfg);state=padded_state(parent,sac);sac.restore(state)
    assert support().digest(sac.training_state())==support().digest(state)
    replay=Replay(200000,77);replay.restore(parent['replay'])
    scene_rng=np.random.default_rng();scene_rng.bit_generator.state=copy.deepcopy(parent['numpy_rng'])
    replay_rng=np.random.default_rng(126142)
    torch.set_rng_state(parent['torch_cpu_rng'].clone())
    if cuda:torch.cuda.manual_seed_all(126142)
    return parent,cfg,sac,replay,scene_rng,replay_rng
def preflight_arm(arm):
    verify();configure(arm,True)
    import numpy as np,torch
    from control.sac import pack_observation,EGO_DIM,BOIDS_END
    from control.features import observe
    from env.world import World
    from data.records import snapshot_hash
    parent,cfg,sac,replay,rng,rrng=construct(arm,True);h=support()
    original_spec=importlib.util.spec_from_file_location('control.original_private_reference',ROOT/'control/sac.py')
    original=importlib.util.module_from_spec(original_spec);original_spec.loader.exec_module(original)
    reference=original.TwinCritic('fusion',sac.actor.observation_schema).to(sac.device)
    reference.load_state_dict(parent['training']['critic']);reference.eval()
    states=torch.as_tensor(replay.state[:64],device=sac.device);joint=torch.as_tensor(replay.action[:64],device=sac.device)
    with torch.no_grad():
        expected=reference(states,joint);actual=sac.critic(states,joint)
        error=max(float((x-y).abs().max()) for x,y in zip(expected,actual))
    assert error<=2e-5
    full_before=h.digest(sac.training_state());snapshots=[];actions=[]
    for m in (3,6):
        scene=json.loads((ROOT/f'data/benchmarks_v12/train/{m}_1/000.json').read_text());world=World(scene)
        packed=pack_observation(observe(world,'fusion',cfg['observation_schema']))
        decision=sac.actor.behavior(packed,False)
        action=(1-decision[:,2:3])*packed[:,EGO_DIM:BOIDS_END]+decision[:,2:3]*decision[:,:2]
        world.step(action);snapshots.append(snapshot_hash(world.save_state()));actions.append(action)
    losses=sac.update(replay.sample(64,rrng,sac.device));assert all(math.isfinite(v) for v in losses.values())
    weights=sac.critic.state_dict()
    extra_norm=sum(float(weights[k][:,3:].abs().sum()) for k in ('q1.joint_action.weight','q2.joint_action.weight'))
    assert (extra_norm==0) if arm==ARMS[0] else (extra_norm>0)
    write(OUT/arm/'preflight.json',dict(initial_padded_learner_sha256=full_before,initial_Q_max_abs_error=error,
        physical_snapshots=snapshots,actions_sha256=h.digest(actions),World_steps=2,private_functional_RL_updates=1,
        extra_channel_weight_L1_after_update=extra_norm,finite_losses=True,no_preflight_weights_saved=True))
def preflight():
    verify()
    for arm in ARMS:subprocess.run([sys.executable,__file__,'preflight_arm','--arm',arm],check=True)
    a,b=[json.loads((OUT/arm/'preflight.json').read_text()) for arm in ARMS]
    for key in ('initial_padded_learner_sha256','physical_snapshots','actions_sha256'):assert a[key]==b[key],key
    write(OUT/'preflight.json',dict(passed=True,initial_padded_learner_identical=True,initial_physical_actions_and_snapshots_identical=True,
        Q_max_abs_error_vs_parent=max(a['initial_Q_max_abs_error'],b['initial_Q_max_abs_error']),World_steps=4,private_functional_RL_updates=2,
        no_preflight_weights_saved=True,arm_sha256={arm:sha(OUT/arm/'preflight.json') for arm in ARMS}))
    print(json.dumps(dict(preflight_passed=True,preflight_sha256=sha(OUT/'preflight.json'))))
def resource_guard(arm,stage,initial=False):
    while True:
        usage=lambda:int(dict(x.split() for x in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())['usage_usec'])/1e6
        u,t=usage(),time.monotonic();time.sleep(1)
        cores=(usage()-u)/(time.monotonic()-t)
        raw=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],text=True).strip().splitlines()[0]
        utilization,used,total=map(int,raw.split(','))
        row=dict(at_utc=now(),arm=arm,stage=stage,idle_stage_total_cores=cores,
            available_RAM_bytes=int(Path('/sys/fs/cgroup/memory.max').read_text())-int(Path('/sys/fs/cgroup/memory.current').read_text()),
            free_disk_bytes=shutil.disk_usage(OUT).free,GPU_utilization=utilization,GPU_free_MiB=total-used)
        with (OUT/f'resources_{arm}.jsonl').open('a') as f:emit(f,row)
        if row['available_RAM_bytes']<4*2**30 or row['free_disk_bytes']<2*2**30 or row['GPU_free_MiB']<4096:
            raise RuntimeError('Own paired experiment stopped to preserve shared resource headroom')
        if cores+(4 if initial else 2)<=18 and (not initial or (row['GPU_free_MiB']>=6144 and utilization<=40)):return row
        time.sleep(15)
def run_arm(arm):
    p=verify();configure(arm,True);resource_guard(arm,'before_allocation',True)
    import numpy as np,torch
    from control.sac import LowerPolicy
    from control.train import validate,add_collected_transition
    from control.collectors import ProcessCollector
    from control.controller import FusionController
    from scheduling.execution import ensure_fleet_execution_controller
    import evaluate_foundation as ev
    parent,cfg,sac,replay,rng,rrng=construct(arm,True);h=support();out=OUT/arm;(out/'raw').mkdir()
    identity=dict(learner=h.digest(sac.training_state()),Replay=h.digest(replay.state_dict()),scene_rng=h.digest(rng.bit_generator.state),
        Replay_rng=h.digest(rrng.bit_generator.state),CPU_RNG=h.digest(torch.get_rng_state()),CUDA_RNG=h.digest(torch.cuda.get_rng_state()),Replay_rows=replay.size)
    write(out/'initial_identity.json',identity)
    local=updates=chunk=0;raw=[];losses={};started=time.monotonic()
    def checkpoint(full=False):
        path=out/f'actor_{local:06d}.pt'
        state=dict(format=FORMAT,arm=arm,actor=sac.actor.state_dict(),actor_config=sac.actor.distribution_config(),
            local_step=local,new_RL_updates=updates,parent_sha256=PARENT_SHA,protocol_sha256=sha(OUT/'protocol.json'),formal_release_eligible=False)
        if full:state.update(training=sac.training_state(),replay=replay.state_dict(),episode_rng=rng.bit_generator.state,
            replay_rng=rrng.bit_generator.state,torch_cpu_rng=torch.get_rng_state(),torch_cuda_rng=torch.cuda.get_rng_state())
        with path.open('xb') as f:torch.save(state,f)
        return path
    def measure(path):
        cpu_rng=torch.get_rng_state().clone();cuda_rng=torch.cuda.get_rng_state().clone()
        with torch.random.fork_rng(devices=[]):
            cpu_actor=LowerPolicy(**sac.actor.distribution_config())
        cpu_actor.load_state_dict({k:v.detach().cpu() for k,v in sac.actor.state_dict().items()});cpu_actor.eval()
        evalcfg=copy.deepcopy(cfg);evalcfg['device']='cpu'
        single=validate(cpu_actor,evalcfg,400000+local);single.update(local_step=local,new_RL_updates=updates,arm=arm)
        with (out/'single_validation.jsonl').open('a') as f:emit(f,single)
        checksum=sha(path);key=(str(path),'ARBoids',41,'cpu')
        controller=ensure_fleet_execution_controller(FusionController(baseline='ARBoids',actor=cpu_actor,training=True,seed=41))
        ev._CONTROLLERS[key]=(controller,copy.deepcopy(controller.save_state()))
        directory=out/f'multi_dev_{local:06d}';directory.mkdir();jobs=copy.deepcopy(json.loads((OUT/'multi_jobs.json').read_text()))
        for index,job in enumerate(jobs):
            job.update(out=str(directory),record_path=f'records/{index:03d}_{job["method"]}.json',
                fingerprint=hashlib.sha256((sha(OUT/'protocol.json')+checksum).encode()).hexdigest(),checkpoint=str(path),
                checkpoint_sha256=checksum,trained_seed=41,controller_role='private_Critic_representation_diagnostic_NOT_FORMAL')
        write(directory/'evaluation_manifest.json',dict(jobs=jobs,formal_evaluation=False,protocol_sha256=sha(OUT/'protocol.json')))
        records=[ev._run_episode(job) for job in jobs];del ev._CONTROLLERS[key]
        assert torch.equal(cpu_rng,torch.get_rng_state()) and torch.equal(cuda_rng,torch.cuda.get_rng_state())
        multi=dict(episodes=len(records),safe_successes=sum(r['safe_success'] for r in records),
            collisions=sum(r['reason'].endswith('collision') for r in records),confirmed_targets=sum(r['confirmed_count'] for r in records),
            constraint_violations=sum(r['constraint_violations'] for r in records),terminal_counts=dict(Counter(r['reason'] for r in records)))
        row=dict(local_step=local,new_RL_updates=updates,single={k:single[k] for k in ('episodes','successes','collisions','timeouts')},multi=multi)
        with (out/'validation.jsonl').open('a') as f:emit(f,row)
        print(json.dumps(dict(arm=arm,validation=row)),flush=True)
    def save_raw():
        nonlocal raw,chunk
        keys=('state','joint','rewards','successor','replay_mask','policy_terminal','action_time_assignments','successor_assignments','policy_action','executed_action')
        arrays={k:np.concatenate([r[k] for r in raw]) for k in keys}
        arrays.update(offsets=np.r_[0,np.cumsum([len(r['state']) for r in raw])],world_terminal=np.array([r['terminal'] for r in raw]),
            absolute_step=np.array([r['record']['step'] for r in raw]),scenario_id=np.array([r['record']['scenario_id'] for r in raw]),episode_id=np.array([r['record']['episode_id'] for r in raw]))
        with (out/'raw'/f'{chunk:04d}.npz').open('xb') as f:np.savez_compressed(f,**arrays)
        raw=[];chunk+=1
    with (out/'training.jsonl').open('x',buffering=1) as log:
        measure(checkpoint())
        with ProcessCollector(cfg,rng,sac.actor,parent['episodes_started']) as collector:
            while local<BUDGET:
                if local%2000==0:resource_guard(arm,local)
                for row in collector.batch(400000+local,BUDGET-local):
                    local+=1;add_collected_transition(replay,row);raw.append(row)
                    if row['terminal']:emit(log,{**row['record'],'local_step':local})
                    if local%2==0:
                        losses=sac.update(replay.sample(256,rrng,sac.device));updates+=1
                        assert all(math.isfinite(v) for v in losses.values())
                if local%1000==0:emit(log,dict(event='progress',local_step=local,new_RL_updates=updates,wall_seconds=time.monotonic()-started,**losses))
                if local%2000==0:save_raw()
                if local%20000==0:measure(checkpoint(full=local==BUDGET))
            for row in collector.unfinished_records(400000+local):emit(log,{**row,'administrative_censor_not_terminal':True})
    if raw:save_raw()
    assert updates==40000 and local==BUDGET
    write(out/'summary.json',dict(World_steps=local,new_RL_updates=updates,new_BC_updates=0,final_full_sha256=sha(out/f'actor_{BUDGET:06d}.pt')))
def compare():
    p=verify();assert json.loads((OUT/ARMS[0]/'initial_identity.json').read_text())==json.loads((OUT/ARMS[1]/'initial_identity.json').read_text())
    by={arm:{r['local_step']:r for r in map(json.loads,(OUT/arm/'validation.jsonl').read_text().splitlines())} for arm in ARMS}
    assert by[ARMS[0]][0]['single']==by[ARMS[1]][0]['single'] and by[ARMS[0]][0]['multi']==by[ARMS[1]][0]['multi']
    points=[]
    for step in (20000,40000,60000,80000):
        a,b=(by[arm][step] for arm in ARMS)
        conditions=dict(single_safe_retained=b['single']['successes']>=a['single']['successes']-5,
            single_collision_limit=b['single']['collisions']<=a['single']['collisions']+2,
            multi_safe_absolute=b['multi']['safe_successes']>=2,multi_safe_improved=b['multi']['safe_successes']>=a['multi']['safe_successes']+2,
            multi_collision_reduced=b['multi']['collisions']<=a['multi']['collisions']-3,
            multi_confirmations_retained=b['multi']['confirmed_targets']>=a['multi']['confirmed_targets'],
            zero_constraints=a['multi']['constraint_violations']==b['multi']['constraint_violations']==0)
        points.append(dict(local_step=step,control=a,candidate=b,conditions=conditions,passed=all(conditions.values())))
    write(OUT/'comparison.json',dict(at_utc=now(),points=points,diagnostic_screen_met=all(r['passed'] for r in points[-2:]),
        protocol_sha256=sha(OUT/'protocol.json'),formal_release_eligible=False,automatic_adoption=False,convergence_claim=False))
def run():
    verify();assert json.loads((OUT/'preflight.json').read_text())['passed']
    admission=resource_guard(ARMS[0],'pair_launch',True)
    write(OUT/'launch_receipt.json',dict(at_utc=now(),pid=os.getpid(),pgid=os.getpgrp(),admission=admission,protocol_sha256=sha(OUT/'protocol.json')))
    children=[]
    for arm in ARMS:
        stdout=(OUT/arm/'stdout.log').open('xb');stderr=(OUT/arm/'stderr.log').open('xb')
        child=subprocess.Popen([sys.executable,'-X','utf8','-u',__file__,'run_arm','--arm',arm],stdout=stdout,stderr=stderr)
        children.append((arm,child,stdout,stderr))
    while any(child.poll() is None for _,child,_,_ in children):
        failed=[(arm,child.returncode) for arm,child,_,_ in children if child.poll() not in (None,0)]
        if failed:
            for _,child,_,_ in children:
                if child.poll() is None:child.terminate()
            raise RuntimeError(f'Paired run interrupted: {failed}')
        time.sleep(15)
    for _,child,stdout,stderr in children:stdout.close();stderr.close();assert child.returncode==0
    compare()
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','preflight','preflight_arm','run_arm','run','compare'));parser.add_argument('--arm',choices=ARMS)
    args=parser.parse_args()
    try:
        if args.action.endswith('_arm'):globals()[args.action](args.arm)
        else:globals()[args.action]()
    except BaseException as exc:
        if args.action=='run' and not (OUT/'interrupted.json').exists():write(OUT/'interrupted.json',dict(at_utc=now(),error=type(exc).__name__,message=str(exc)))
        raise
