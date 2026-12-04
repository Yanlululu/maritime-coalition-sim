"""Private pure-SAC observed-motion ablation, reusing the completed zero-channel control."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,copy,hashlib,importlib.util,json,os,shutil,subprocess,sys
ROOT=Path('/root/autodl-tmp/usv_foundation_v12')
PRIOR=ROOT/'results/v12/dev/pure_angular_geometry_pair001'
OUT=ROOT/'results/v12/dev/pure_observed_acceleration001'
CONTROL='masked_reference';CANDIDATE='observed_motion'
SCHEMA='marine-physical-sac-observed-acceleration-diagnostic-v1'
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def write(p,x):
    with Path(p).open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def replace(text,old,new):
    assert text.count(old)==1,old
    return text.replace(old,new)
def support():
    spec=importlib.util.spec_from_file_location('observed_motion_training_support',OUT/'support.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.OUT=OUT;module.ARMS=(CONTROL,CANDIDATE);module.SCHEMA=SCHEMA;module.verify=verify
    return module
def prepare():
    assert {p.name for p in OUT.iterdir()}=={'harness.py'}
    assert sha(PRIOR/'protocol.json')=='638cc12062b7d3ceec78ae5564812e8d3e46578b0f141c4d63fdea32e7aaba7b'
    prior=json.loads((PRIOR/'comparison.json').read_text());assert not prior['diagnostic_screen_met']
    assert not (PRIOR/'interrupted.json').exists()
    control=PRIOR/'masked_geometry'
    summary=json.loads((control/'run/summary.json').read_text())
    assert summary['step']==200000 and summary['SAC_updates']==98001 and summary['bc_updates']==0
    (OUT/CONTROL).mkdir();(OUT/CANDIDATE).mkdir()
    # Immutable read-only reference paths; no duplicate training or synthetic control outcomes.
    for name in ('run','initial_identity.json','code'):
        os.symlink(control/name,OUT/CONTROL/name,target_is_directory=(control/name).is_dir())
    shutil.copyfile(PRIOR/'harness.py',OUT/'support.py')
    cfg=json.loads((PRIOR/'requested_config.json').read_text());cfg['observation_schema']=SCHEMA
    assert cfg['imitation_steps']==cfg['imitation_updates']==0 and cfg['world_config']=={}
    write(OUT/'requested_config.json',cfg)
    code=OUT/CANDIDATE/'code';shutil.copytree(control/'code',code,ignore=shutil.ignore_patterns('__pycache__'))
    path=code/'control/observations.py';text=path.read_text()
    text=replace(text,'marine-physical-sac-angular-gap-diagnostic-v2',SCHEMA)
    text=replace(text,'current_physical_context_and_local_angular_gaps','current_physical_context_and_measured_target_acceleration')
    text=text.replace('LOCAL_ANGULAR_SCHEMA','LOCAL_MOTION_SCHEMA').replace('PURE_ANGULAR_OBSERVATION','PURE_MOTION_OBSERVATION')
    path.write_text(text)
    path=code/'control/features.py';text=path.read_text()
    start=text.index('        if spec.ego_dim == 21 and LOCAL_ANGULAR_FEATURES_ENABLED:')
    end=text.index('\n    neighbors, mask = _physical_neighbors(world)',start)
    text=text[:start]+'''        if spec.ego_dim == 21:
            # Observed velocity difference over the PREVIOUS actual control
            # interval only. No target mode/phase/model or forward simulation.
            acceleration = np.broadcast_to(world.observed_target_acceleration[j], (len(ids), 2))
            ego[ids, 19:21] = body_components(acceleration, yaw[ids]) / 3.0
'''+text[end:]
    text=replace(text,'LOCAL_ANGULAR_FEATURES_ENABLED = False\n','')
    text=replace(text,'67 physical values; no rule routine, role slot, desired force or action.',
        '67 current physical values plus2 observed acceleration values; no rule feature.')
    path.write_text(text)
    path=code/'env/world.py';text=path.read_text()
    anchor="        self.target_vel = np.array(scene['target_velocity'], dtype=np.float64)"
    text=replace(text,anchor,anchor+'\n        self.observed_target_acceleration = np.zeros_like(self.target_vel)')
    anchor='        before, start = self._potential(), self.time'
    text=replace(text,anchor,anchor+'\n        measured_previous_target_velocity = self.target_vel.copy()')
    anchor='        self.control_steps += 1'
    text=replace(text,anchor,'''        # A measurement derived from observed past/current velocity; all
        # physics, safety commands, rewards and terminal decisions above stand.
        self.observed_target_acceleration = ((self.target_vel - measured_previous_target_velocity) / elapsed
                                            if elapsed > 1.e-11 else np.zeros_like(self.target_vel))
'''+anchor)
    path.write_text(text)
    sources={arm:{p.relative_to(OUT/arm/'code').as_posix():sha(p) for p in sorted((OUT/arm/'code').rglob('*.py'))} for arm in (CONTROL,CANDIDATE)}
    changed=[k for k in sources[CONTROL] if sources[CONTROL][k]!=sources[CANDIDATE][k]]
    assert sorted(changed)==['control/features.py','control/observations.py','env/world.py']
    write(OUT/'protocol.json',dict(schema='usv-pure-observed-acceleration-v1',at_utc=datetime.now(timezone.utc).isoformat(),
        driver_sha256=sha(__file__),support_sha256=sha(OUT/'support.py'),source_sha256=sources,
        config_sha256=sha(OUT/'requested_config.json'),manifests={s:sha(ROOT/f'data/benchmarks_v12/{s}/manifest.json') for s in ('train','dev')},
        preceding_pair_comparison_sha256=sha(PRIOR/'comparison.json'),control_run=str(control/'run'),
        control_summary_sha256=sha(control/'run/summary.json'),control_final_sha256=sha(control/'run/lower.pt'),
        control_validation_sha256=sha(control/'run/validation.jsonl'),control_initial_identity_sha256=sha(control/'initial_identity.json'),
        rationale='Current target position/velocity alone omits measured turning/acceleration history. Test whether two causal finite-difference velocity channels help pure control. This is a state-information hypothesis, not a demonstrated cause or target model.',
        intervention='Two previously zero ego channels contain observed target velocity change divided by actual elapsed preceding control time, rotated into hull coordinates and scaled by3m/s^2. Initial history is zero. It never enters SafetyFilter. No future target-state query or internal mode/phase parameter enters the policy.',
        control_reuse='Completed masked69-input geometry arm is reused explicitly: its extra channels are identically zero. Both policies have the same69-input full512 MOE/Decision/twin-Critic topology and identical initial random parameter/RNG draws. This is a later development comparison against a known control, not a prospectively simultaneous rerun or historical67-input baseline.',
        scientific_scope='Only current observed-motion history and its versioned neural input change. State snapshots include that history. Common physical fields, original67 inputs, reward, natural deadlines and0.5s CV safety must remain identical under identical commands.',
        candidate_World_steps=200000,candidate_RL_updates=98001,BC_steps=0,BC_updates=0,checkpoint_loaded=False,
        curriculum='Unchanged80k agility curriculum and all400 frozen single train scenes.',
        validation_steps=list(range(20000,200001,20000)),
        screen=dict(steps=[180000,200000],safe_min_per100=8,additional_safe_min=5,collision_max_per100=30,
            additional_collisions_max=3,distinct_safe_scenes_min=5,successful_sizes_min=2),
        resources=dict(CPU_affinity=[193],GPU=0,CUDA_fraction=.10,minimum_RAM_GiB=4,minimum_GPU_free_MiB=4096,total_CPU_target=18),
        formal_release_eligible=False,automatic_adoption=False,automatic_extension=False))
    print(json.dumps(dict(prepared=True,protocol_sha256=sha(OUT/'protocol.json'),candidate_World_steps=0,RL_updates=0)))
def verify():
    p=json.loads((OUT/'protocol.json').read_text())
    assert p['driver_sha256']==sha(__file__) and p['support_sha256']==sha(OUT/'support.py')
    assert p['config_sha256']==sha(OUT/'requested_config.json')
    for arm,files in p['source_sha256'].items():
        for name,digest in files.items():assert sha(OUT/arm/'code'/name)==digest,(arm,name)
    for split,digest in p['manifests'].items():assert sha(ROOT/f'data/benchmarks_v12/{split}/manifest.json')==digest
    for key,name in (('control_summary_sha256','run/summary.json'),('control_validation_sha256','run/validation.jsonl'),('control_initial_identity_sha256','initial_identity.json')):
        assert sha(OUT/CONTROL/name)==p[key]
    return p
def preflight():
    verify();h=support();h.configure(CANDIDATE,False)
    import numpy as np,torch
    from control.sac import SharedSAC,pack_observation
    from control.features import observe
    from env.world import World
    from data.records import snapshot_hash
    import control.guidance as guidance
    def forbidden(*a,**k):raise AssertionError('Pure observed-motion features called Boids guidance')
    guidance.fields=forbidden
    original_spec=importlib.util.spec_from_file_location('env.original_measured_motion_reference',OUT/CONTROL/'code/env/world.py')
    reference=importlib.util.module_from_spec(original_spec);original_spec.loader.exec_module(reference)
    old_features_spec=importlib.util.spec_from_file_location('control.original_measured_motion_features',ROOT/'control/features.py')
    old_features=importlib.util.module_from_spec(old_features_spec);old_features_spec.loader.exec_module(old_features)
    cfg=json.loads((OUT/'requested_config.json').read_text());cfg['device']='cpu'
    torch.manual_seed(cfg['seed']);sac=SharedSAC(cfg)
    prior=json.loads((OUT/CONTROL/'initial_identity.json').read_text())
    for key in ('actor','critic','target'):assert h.tensor_digest(getattr(sac,key).state_dict())==prior[key]
    rows=[];samples=[];world_steps=0;nonzero=0
    for m in (3,4,5,6):
        cases=[json.loads(p.read_text()) for p in sorted((ROOT/f'data/benchmarks_v12/train/{m}_1').glob('*.json'))]
        scene=next(c for c in cases if c['targets'][0]['mode'] in ('circle','sine','apf','bearing'))
        world=World(scene);ref=reference.World(scene)
        for k in range(8):
            before=snapshot_hash(world.save_state());observation=observe(world,'sac',SCHEMA)
            packed=pack_observation(observation);old=pack_observation(old_features.observe_pure(ref))
            assert snapshot_hash(world.save_state())==before and 'boids' not in observation
            assert packed.shape==(m,69) and np.array_equal(packed[:,:19],old[:,:19]) and np.array_equal(packed[:,21:],old[:,19:])
            nonzero+=int(np.any(packed[:,19:21]!=0))
            action=np.full((m,2),-.2,dtype=np.float32);prior_velocity=world.target_vel.copy();prior_time=world.time
            reward=world.step(action);other_reward=ref.step(action);world_steps+=2
            assert np.array_equal(reward,other_reward)
            snapshot=world.save_state();snapshot['payload'].pop('observed_target_acceleration')
            assert snapshot_hash(snapshot)==snapshot_hash(ref.save_state())
            assert np.array_equal(world.observed_target_acceleration,(world.target_vel-prior_velocity)/(world.time-prior_time))
            saved=world.save_state();world.restore_state(saved);assert snapshot_hash(saved)==snapshot_hash(world.save_state())
            successor=pack_observation(observe(world,'sac',SCHEMA))
            joint=np.column_stack((action,np.ones(m,dtype=np.float32)))
            samples.append((packed,joint,reward[:,None],successor,np.full((m,1),world.done,dtype=np.float32)))
        rows.append(dict(n_usv=m,scene_id=scene['id'],original_physical_fields_bit_identical=True))
    assert nonzero>0
    batch=tuple(torch.as_tensor(np.concatenate([s[k] for s in samples])) for k in range(5))
    losses=sac.update(batch);assert all(np.isfinite(v) for v in losses.values())
    write(OUT/'preflight.json',dict(passed=True,World_steps=world_steps,discarded_functional_RL_updates=1,no_preflight_weights_saved=True,
        identical_initial_neural_parameters_to_completed_control=True,original67_inputs_bit_identical=True,
        original_physical_fields_and_rewards_bit_identical=True,history_snapshot_restore_bit_identical=True,
        observed_nonzero_history_frames=nonzero,Boids_calls=0,BC_updates=0,records=rows))
    print(json.dumps(dict(preflight_passed=True,preflight_sha256=sha(OUT/'preflight.json'))))
def run():
    verify();assert json.loads((OUT/'preflight.json').read_text())['passed']
    write(OUT/'launch_receipt.json',dict(at_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),pgid=os.getpgrp(),
        cpus=[193],GPU=0,protocol_sha256=sha(OUT/'protocol.json'),control_reused=True,from_scratch=True,BC_updates=0))
    h=support();h.run_arm(CANDIDATE);h.compare()
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','preflight','run'));args=parser.parse_args()
    try:globals()[args.action]()
    except BaseException as exc:
        if (OUT/'protocol.json').exists() and not (OUT/'interrupted.json').exists():
            write(OUT/'interrupted.json',dict(at_utc=datetime.now(timezone.utc).isoformat(),error=type(exc).__name__,message=str(exc)))
        raise
