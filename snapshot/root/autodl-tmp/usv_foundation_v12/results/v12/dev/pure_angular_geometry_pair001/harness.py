"""Private from-scratch SAC observation ablation; no Boids/BC/physics changes."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, copy, gc, hashlib, json, math, os, shutil, signal, subprocess, sys, threading, time, traceback

ROOT = Path('/root/autodl-tmp/usv_foundation_v12')
OUT = ROOT / 'results/v12/dev/pure_angular_geometry_pair001'
ARMS = ('masked_geometry', 'observed_geometry')
SCHEMA = 'marine-physical-sac-angular-gap-diagnostic-v2'
STEPS = list(range(20000, 200001, 20000))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
now = lambda: datetime.now(timezone.utc).isoformat()


def write(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def replace_once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def prepare():
    assert {p.name for p in OUT.iterdir()} == {'harness.py'}
    config = json.loads((ROOT/'results/v12/main_training_attempt002/sac_seed_41/config.json').read_text())
    assert config['policy_mode'] == 'sac' and config['imitation_steps'] == config['imitation_updates'] == 0
    assert config['trim_action'] == -1/3 and config['curriculum_steps'] == 80000
    assert config.get('horizon') is None and config.get('validation_horizon') is None and config['world_config'] == {}
    for key in ('baseline', 'observation_schema', 'foundation_version', 'training_source_sha256', 'library_evidence'):
        config.pop(key, None)
    config.update(steps=200000, experiment_role='pilot', early_stop_plateau=False,
        observation_schema=SCHEMA, device='cuda:0', cuda_memory_fraction=.10,
        threads=1, workers=2, worlds=2, validation_workers=2, validation_every=20000,
        checkpoint_every=20000, log_every=1000,
        train_library=str(ROOT/'data/benchmarks_v12/train'), dev_library=str(ROOT/'data/benchmarks_v12/dev'))
    write(OUT/'requested_config.json', config)
    sources = {}
    for arm in ARMS:
        code = OUT/arm/'code'
        code.mkdir(parents=True)
        for folder in ('env', 'control', 'scheduling', 'data'):
            (code/folder).mkdir()
            for path in sorted((ROOT/folder).glob('*.py')):
                shutil.copyfile(path, code/path.relative_to(ROOT))
        path = code/'control/observations.py'
        text = path.read_text()
        text = replace_once(text, '\ndef observation_spec(mode="fusion", schema=None):',
            f'\nLOCAL_ANGULAR_SCHEMA = {SCHEMA!r}\nPURE_ANGULAR_OBSERVATION = ObservationSpec(LOCAL_ANGULAR_SCHEMA, "sac", 21, 8, "current_physical_context_and_local_angular_gaps", own_dim=21)\n\ndef observation_spec(mode="fusion", schema=None):')
        text = replace_once(text, '        spec = PURE_SAC_OBSERVATION',
            '        spec = PURE_ANGULAR_OBSERVATION if schema == LOCAL_ANGULAR_SCHEMA else PURE_SAC_OBSERVATION')
        path.write_text(text)
        path = code/'control/features.py'
        text = path.read_text()
        text = replace_once(text, '\ndef observe_pure(world):',
            f'\nLOCAL_ANGULAR_FEATURES_ENABLED = {arm == ARMS[1]}\n\ndef observe_pure(world, schema=None):')
        text = replace_once(text, '    spec = observation_spec("sac")', '    spec = observation_spec("sac", schema)')
        text = replace_once(text, '        return observe_pure(world)', '        return observe_pure(world, schema)')
        anchor = '        ego[ids, 18] = np.arctan2(local[:, 1], local[:, 0]) / np.pi'
        text = replace_once(text, anchor, anchor + '''
        if spec.ego_dim == 21 and LOCAL_ANGULAR_FEATURES_ENABLED:
            # Current coalition geometry only: no reference role, force,
            # rule action, velocity forecast, or target-internal parameter.
            angle = np.arctan2(-relative[:, 1], -relative[:, 0])
            offsets = (angle[None, :] - angle[:, None]) % TWO_PI
            diagonal = np.eye(len(ids), dtype=bool)
            ego[ids, 19] = np.where(diagonal, np.inf, (-offsets) % TWO_PI).min(axis=1) / TWO_PI
            ego[ids, 20] = np.where(diagonal, np.inf, offsets).min(axis=1) / TWO_PI''')
        path.write_text(text)
        sources[arm] = {p.relative_to(code).as_posix(): sha(p) for p in code.rglob('*.py')}
    differences = [name for name in sources[ARMS[0]] if sources[ARMS[0]][name] != sources[ARMS[1]][name]]
    assert differences == ['control/features.py']
    control = (OUT/ARMS[0]/'code/control/features.py').read_text()
    candidate = (OUT/ARMS[1]/'code/control/features.py').read_text()
    assert control.replace('LOCAL_ANGULAR_FEATURES_ENABLED = False', 'LOCAL_ANGULAR_FEATURES_ENABLED = True') == candidate
    write(OUT/'protocol.json', dict(schema='usv-pure-angular-geometry-ablation-v1', at_utc=now(),
        harness_sha256=sha(__file__), source_sha256=sources, config_sha256=sha(OUT/'requested_config.json'),
        manifests={s: sha(ROOT/f'data/benchmarks_v12/{s}/manifest.json') for s in ('train', 'dev')},
        from_scratch=True, checkpoint_loaded=False, BC_steps=0, BC_updates=0, seed=41,
        World_steps_per_arm=200000, RL_updates_per_arm=98001, observation_dim=69,
        arms=list(ARMS), validation_steps=STEPS,
        hypothesis='Explicit current clockwise/counterclockwise adjacent coalition angular gaps may make coverage learning easier than inferring them after masked mean aggregation. This is not an established cause of the earlier failure.',
        scientific_difference='The same two ego input channels are zero in the control and current measured angular gaps in the candidate. Both use identical 69-input full512 MOE/Decision/twin-critic architectures and initial random parameter draws.',
        unchanged=['Fossen physics', 'current-velocity safety <=0.5s', 'frozen train/dev and natural deadlines',
            'common original reward', 'all original67 physical inputs', 'RL algorithm and learning rates',
            'batch256/replay200k/update ratio', '80k agility curriculum', 'no teacher, Boids features or BC'],
        provenance_caveat='The masked69-input control is a fresh architecture-matched ablation, not an exact rerun of the historical67-input baseline. CPU and CUDA timing results are not efficacy evidence.',
        screen=dict(steps=[180000,200000], safe_min_per100=8, additional_safe_min=5,
            collision_max_per100=30, additional_collisions_max=3, distinct_safe_scenes_min=5,
            successful_sizes_min=2),
        resource=dict(cpu_affinity=[193], GPU=0, CUDA_allocator_fraction=.10,
            total_CPU_target_cores=18, minimum_RAM_GiB=4, minimum_GPU_free_MiB=4096,
            initial_GPU_free_MiB=6144, initial_GPU_utilization_max=20),
        formal_release_eligible=False, automatic_adoption=False, automatic_extension=False))
    print(json.dumps(dict(prepared=True, protocol_sha256=sha(OUT/'protocol.json'))))


def verify():
    protocol = json.loads((OUT/'protocol.json').read_text())
    assert sha(__file__) == protocol['harness_sha256']
    assert sha(OUT/'requested_config.json') == protocol['config_sha256']
    for arm, files in protocol['source_sha256'].items():
        for name, digest in files.items():
            assert sha(OUT/arm/'code'/name) == digest, (arm,name)
    for split, digest in protocol['manifests'].items():
        assert sha(ROOT/f'data/benchmarks_v12/{split}/manifest.json') == digest
    return protocol


def tensor_digest(state):
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        array = tensor.detach().cpu().contiguous().numpy()
        h.update(name.encode()); h.update(str(array.dtype).encode()); h.update(str(array.shape).encode()); h.update(array.tobytes())
    return h.hexdigest()


def configure(arm, cuda):
    os.sched_setaffinity(0, {193})
    os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
        NUMEXPR_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8', CUDA_VISIBLE_DEVICES='0' if cuda else '')
    sys.path.insert(0, str(OUT/arm/'code'))
    import torch
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False


def preflight_arm(arm):
    verify(); configure(arm, False)
    import numpy as np, torch
    from control.sac import SharedSAC, pack_observation
    from control.features import observe
    from env.world import World
    from data.records import snapshot_hash
    import control.guidance as guidance
    def forbidden(*args, **kwargs):
        raise AssertionError('Pure observation invoked Boids guidance')
    guidance.fields = forbidden
    cfg = json.loads((OUT/'requested_config.json').read_text()); cfg['device']='cpu'
    torch.manual_seed(cfg['seed']); sac=SharedSAC(cfg)
    initial = dict(actor=tensor_digest(sac.actor.state_dict()), critic=tensor_digest(sac.critic.state_dict()),
                   target=tensor_digest(sac.target.state_dict()))
    packed, snapshots, transitions = [], [], []
    for m in (3,4,5,6):
        scene=json.loads((ROOT/f'data/benchmarks_v12/train/{m}_1/000.json').read_text())
        world=World(scene)
        before=snapshot_hash(world.save_state())
        obs=observe(world,mode='sac',schema=SCHEMA)
        assert 'boids' not in obs and before==snapshot_hash(world.save_state())
        state=pack_observation(obs); assert state.shape==(m,69)
        gaps=state[:,19:21]
        assert np.isfinite(state).all() and np.all((gaps>=0)&(gaps<=1))
        if arm==ARMS[0]: assert not gaps.any()
        else: assert np.allclose(gaps.sum(axis=0),1.,atol=1e-6)
        joint=np.zeros((m,3),dtype=np.float32);joint[:,2]=1
        reward=world.step(joint[:,:2]); successor=pack_observation(observe(world,mode='sac',schema=SCHEMA))
        transitions.append((state,joint,reward[:,None],successor,np.full((m,1),world.done,dtype=np.float32)))
        packed.append(state); snapshots.append(dict(before=before,after=snapshot_hash(world.save_state())))
        regular=World(scene)
        angles=np.arange(m)*2*np.pi/m
        regular.state[:,:2]=regular.target_pos[0]+regular.radius*np.column_stack((np.cos(angles),np.sin(angles)))
        regular_gaps=pack_observation(observe(regular,mode='sac',schema=SCHEMA))[:,19:21]
        assert np.allclose(regular_gaps,1/m if arm==ARMS[1] else 0,atol=1e-6)
    batch=tuple(torch.as_tensor(np.concatenate([t[k] for t in transitions])) for k in range(5))
    loss=sac.update(batch); assert sac.updates==1 and all(math.isfinite(v) for v in loss.values())
    with (OUT/arm/'preflight_inputs.npz').open('xb') as f: np.savez_compressed(f,packed=np.concatenate(packed))
    write(OUT/arm/'preflight.json',dict(initial_parameters=initial,physical_snapshots=snapshots,
        World_steps=4,private_functional_optimizer_updates=1,Boids_calls=0,BC_updates=0,
        inputs_sha256=sha(OUT/arm/'preflight_inputs.npz'),no_preflight_weights_saved=True))


def preflight():
    verify()
    for arm in ARMS:
        subprocess.run([sys.executable,__file__,'preflight_arm','--arm',arm],check=True)
    import numpy as np
    a,b=[json.loads((OUT/arm/'preflight.json').read_text()) for arm in ARMS]
    assert a['initial_parameters']==b['initial_parameters'] and a['physical_snapshots']==b['physical_snapshots']
    x,y=[np.load(OUT/arm/'preflight_inputs.npz')['packed'] for arm in ARMS]
    assert np.array_equal(x[:,:19],y[:,:19]) and np.array_equal(x[:,21:],y[:,21:])
    assert not x[:,19:21].any() and np.any(y[:,19:21]>0)
    write(OUT/'preflight.json',dict(passed=True,World_steps=8,private_functional_optimizer_updates=2,
        identical_initial_neural_parameters=True,physical_snapshots_bit_identical=True,
        original67_inputs_bit_identical=True,Boids_calls=0,BC_updates=0,
        source_sha256={arm:sha(OUT/arm/'preflight.json') for arm in ARMS}))
    print(json.dumps(dict(preflight_passed=True,summary_sha256=sha(OUT/'preflight.json'))))


def resources():
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],text=True).strip().splitlines()[0]
    utilization,used,total=map(int,raw.split(','))
    return dict(available_RAM_bytes=int(Path('/sys/fs/cgroup/memory.max').read_text())-int(Path('/sys/fs/cgroup/memory.current').read_text()),
        free_disk_bytes=shutil.disk_usage(OUT).free,GPU_utilization=utilization,GPU_free_MiB=total-used)


def usage():
    return int(dict(line.split() for line in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())['usage_usec'])/1e6


def admission(arm,step,initial=False):
    while True:
        a,t=usage(),time.monotonic();time.sleep(1)
        row=dict(at_utc=now(),arm=arm,step=step,other_idle_stage_cores=(usage()-a)/(time.monotonic()-t),**resources())
        with (OUT/'resources.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        if row['available_RAM_bytes']<4*2**30 or row['free_disk_bytes']<2*2**30 or row['GPU_free_MiB']<4096:
            raise RuntimeError('Own diagnostic stopped to retain shared memory/disk headroom')
        ready=row['other_idle_stage_cores']+1<=18
        if initial:ready=ready and row['GPU_free_MiB']>=6144 and row['GPU_utilization']<=20
        if ready:return row
        time.sleep(15)


def run_arm(arm):
    verify();configure(arm,True);admission(arm,0,initial=True)
    import torch
    from control.train import train
    assert torch.cuda.is_available()
    stop=threading.Event()
    def watcher():
        bad=0
        while not stop.wait(30):
            r=resources()
            bad=bad+1 if r['available_RAM_bytes']<4*2**30 or r['GPU_free_MiB']<4096 or r['free_disk_bytes']<2*2**30 else 0
            if bad>=2:os.kill(os.getpid(),signal.SIGINT);return
    thread=threading.Thread(target=watcher,daemon=True);thread.start()
    def observer(event,sac,settings,step,run,measured):
        if event=='boundary':admission(arm,step)
        if event=='initialized':
            write(OUT/arm/'initial_identity.json',dict(actor=tensor_digest(sac.actor.state_dict()),
                critic=tensor_digest(sac.critic.state_dict()),target=tensor_digest(sac.target.state_dict()),
                CPU_RNG_sha256=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
                CUDA_RNG_sha256=hashlib.sha256(torch.cuda.get_rng_state().cpu().numpy().tobytes()).hexdigest(),
                RL_updates=sac.updates,BC_updates=0,checkpoint_loaded=False))
    try:train(json.loads((OUT/'requested_config.json').read_text()),OUT/arm/'run',observer=observer)
    finally:stop.set();thread.join(timeout=1)
    verify()


def compare():
    verify()
    a,b=[json.loads((OUT/arm/'initial_identity.json').read_text()) for arm in ARMS]
    assert a==b and a['RL_updates']==a['BC_updates']==0
    data={}
    for arm in ARMS:
        summary=json.loads((OUT/arm/'run/summary.json').read_text())
        assert summary['step']==200000 and summary['SAC_updates']==98001
        assert summary['bc_updates']==summary['bc_env_steps']==0
        data[arm]={r['step']:r for r in map(json.loads,(OUT/arm/'run/validation.jsonl').read_text().splitlines())}
    points=[]
    for step in STEPS:
        a,b=(data[arm][step] for arm in ARMS)
        identity=lambda r:(r['n_usv'],r['scenario_seed'],r['scenario_sha256'])
        assert sorted(map(identity,a['records']))==sorted(map(identity,b['records']))
        good=[r for r in b['records'] if r['reason']=='safe_success']
        cases=len({r['scenario_seed'] for r in good});sizes=len({r['n_usv'] for r in good})
        passed=b['successes']>=8 and b['successes']>=a['successes']+5 and b['collisions']<=30 and b['collisions']<=a['collisions']+3 and cases>=5 and sizes>=2
        points.append(dict(step=step,control_safe=a['successes'],control_collisions=a['collisions'],
            candidate_safe=b['successes'],candidate_collisions=b['collisions'],distinct_safe_scenes=cases,
            successful_sizes=sizes,screen_passed=passed))
    write(OUT/'comparison.json',dict(at_utc=now(),protocol_sha256=sha(OUT/'protocol.json'),points=points,
        diagnostic_screen_met=all(r['screen_passed'] for r in points[-2:]),formal_release_eligible=False,
        automatic_adoption=False,automatic_extension=False,convergence_claim=False,
        final_weights_sha256={arm:sha(OUT/arm/'run/lower.pt') for arm in ARMS}))
    print((OUT/'comparison.json').read_text())


def run():
    verify();os.sched_setaffinity(0,{193})
    assert json.loads((OUT/'preflight.json').read_text())['passed']
    write(OUT/'launch_receipt.json',dict(at_utc=now(),pid=os.getpid(),pgid=os.getpgrp(),cpus=[193],
        GPU=0,protocol_sha256=sha(OUT/'protocol.json'),from_scratch=True,checkpoint_loaded=False,BC_updates=0))
    for arm in ARMS:subprocess.run([sys.executable,__file__,'run_arm','--arm',arm],check=True)
    compare()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','preflight','preflight_arm','run_arm','run','compare']);p.add_argument('--arm',choices=ARMS)
    args=p.parse_args()
    try:
        globals()[args.command](args.arm) if args.command in ('preflight_arm','run_arm') else globals()[args.command]()
    except BaseException:
        if (OUT/'protocol.json').exists() and not (OUT/'interrupted.json').exists():
            write(OUT/'interrupted.json',dict(at_utc=now(),error=traceback.format_exc()))
        raise
