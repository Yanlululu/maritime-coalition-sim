"""Separate from-scratch pure-SAC annular-residence reward arm; same fixed scene-selection curriculum."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,ast,hashlib,json,os,shutil,signal,sys,threading,time,traceback
ROOT=Path('/root/autodl-tmp/usv_foundation_v12')
OUT=ROOT/'results/v12/dev/annular_residence_curriculum_pilot001'
MAIN=ROOT/'results/v12/main_training_attempt002/sac_seed_41'
REFERENCE=ROOT/'results/v12/dev/context_mission_candidate_preparation001/v12_context_mission_reference'
STEPS=tuple(range(20000,200001,20000))

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def write(p,v):
    with Path(p).open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')

def prepare():
    if {p.name for p in OUT.iterdir()}!={'harness.py','scene_curriculum.py'}:raise FileExistsError('Use a fresh preparation')
    config=json.loads((MAIN/'config.json').read_text())
    assert config['policy_mode']=='sac' and config['seed']==41 and config['imitation_steps']==config['imitation_updates']==0
    assert config['world_config']=={} and config['horizon'] is None and config['validation_horizon'] is None
    assert config['curriculum_steps']==80000 and config['validation_episodes']==100
    code=OUT/'code';code.mkdir()
    before={}
    for folder in ('env','control','scheduling','data'):
        (code/folder).mkdir()
        for p in sorted((REFERENCE/folder).glob('*.py')):
            rel=p.relative_to(REFERENCE);before[rel.as_posix()]=sha(p);shutil.copyfile(p,code/rel)
    path=code/'control/train.py';original=path.read_text();text=original
    old='index = int(episode_id) if validation else int(rng.integers(len(rows)))'
    new='''selection = {}
        if validation:
            index = int(episode_id)
        else:
            from .scene_curriculum import choose_index
            index, selection = choose_index(rows, rng, step)'''
    if text.count(old)!=1:raise ValueError('Sampling anchor changed')
    text=text.replace(old,new)
    old='"library_manifest_sha256": meta["manifest_sha256"]}'
    if text.count(old)!=1:raise ValueError('Provenance anchor changed')
    text=text.replace(old,'"library_manifest_sha256": meta["manifest_sha256"], **selection}')
    old='("scenario_id", "scenario_sha256", "scenario_path", "library_manifest_sha256") if key in slot}'
    new='("scenario_id", "scenario_sha256", "scenario_path", "library_manifest_sha256", "scene_curriculum_stage", "scene_curriculum_pool_size", "scene_sampling_probability", "scene_curriculum") if key in slot}'
    if text.count(old)!=1:raise ValueError('Episode provenance anchor changed')
    text=text.replace(old,new);ast.parse(text);path.write_text(text)
    shutil.copyfile(OUT/'scene_curriculum.py',code/'control/scene_curriculum.py')
    for key in ('baseline','observation_schema','foundation_version','training_source_sha256','library_evidence'):config.pop(key,None)
    config.update(steps=200000,experiment_role='pilot',early_stop_plateau=False,threads=2,workers=2,worlds=2,
        validation_workers=2,validation_every=20000,checkpoint_every=20000,log_every=1000,
        train_library=str(ROOT/'data/benchmarks_v12/train'),dev_library=str(ROOT/'data/benchmarks_v12/dev'))
    write(OUT/'requested_config.json',config)
    import difflib
    (OUT/'sampling.patch').write_text(''.join(difflib.unified_diff(original.splitlines(True),text.splitlines(True),fromfile='reference/control/train.py',tofile='pilot/control/train.py')))
    world_path=code/'env/world.py';world_original=world_path.read_text()
    world_anchor='        return reward.astype(np.float32)'
    reward_addition="""        # Development reward arm: measured endpoint annular residence only.
        # No teacher, desired slot, future target model, or physical-time change.
        # Collision terminals never receive this positive component.
        if not self.reason.endswith('collision'):
            current_ranges = np.linalg.norm(self.state[:, :2] - self.target_pos[np.maximum(original, 0)], axis=1)
            resident = (original >= 0) & (current_ranges >= self.r_min) & (current_ranges <= self.r_max)
            reward += .2 * elapsed * resident
        return reward.astype(np.float32)"""
    if world_original.count(world_anchor)!=1:raise ValueError('Reward anchor changed')
    world_changed=world_original.replace(world_anchor,reward_addition);ast.parse(world_changed);world_path.write_text(world_changed)
    (OUT/'annular_reward.patch').write_text(''.join(difflib.unified_diff(world_original.splitlines(True),world_changed.splitlines(True),fromfile='reference/env/world.py',tofile='pilot/env/world.py')))
    refs=OUT/'reference';refs.mkdir()
    shutil.copyfile(MAIN/'initial_validation.json',refs/'initial_validation.json')
    bystep={int(r['step']):r for r in (json.loads(x) for x in (MAIN/'validation.jsonl').read_text().splitlines())}
    for step in STEPS:write(refs/f'validation_{step:06d}.json',bystep[step])
    # Static pool description uses only frozen TRAIN source scenes. No World construction.
    import importlib.util
    spec=importlib.util.spec_from_file_location('curriculum',OUT/'scene_curriculum.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    train=ROOT/'data/benchmarks_v12/train';rows=[]
    for i in range(100):
        for m in range(3,7):
            p=train/f'{m}_1/{i:03d}.json';rows.append(({'path':p.relative_to(train).as_posix(),'sha256':sha(p)},json.loads(p.read_text())))
    pools=[]
    for step in (0,40000,80000,120000):
        stage,ids=module.pool_indices(rows,step)
        pools.append({'stage':stage,'begins_at_step':step,'size':len(ids),
            'source_entries':[dict(rows[i][0],id=rows[i][1]['id']) for i in ids]})
    write(OUT/'train_pools.json',pools)
    files={p.relative_to(OUT).as_posix():sha(p) for p in code.rglob('*.py')}
    for p in (OUT/'requested_config.json',OUT/'train_pools.json',OUT/'sampling.patch',OUT/'annular_reward.patch',*refs.glob('*.json')):files[p.relative_to(OUT).as_posix()]=sha(p)
    protocol={'schema':'usv-pure-sac-annular-residence-curriculum-pilot-v1','created_at_utc':now(),'harness_sha256':sha(__file__),
        'from_scratch':True,'BC_updates':0,'world_steps':200000,'RL_updates':98001,'seed':41,
        'physical_changes':[],'reward_changes':['+0.2*actual_dt per action-time assigned vessel inside its effective ring at a safe step endpoint'],'network_changes':[],'agility_curriculum_changes':[],
        'only_scientific_change_relative_to_sampling_pilot':'positive individual annular-residence reward; identical fixed sampling curriculum and all learner settings',
        'sampling_reference_protocol_sha256':'ae703f35bb74d22a9c63282c6de7d6e4452f083e861e92a5e46a6d69409df949',
        'reward_component_discounted_upper_bound':8.0,'upper_bound_basis':'0.2rate *0.2control_dt /(1-0.995); not a proof of policy invariance or convergence',
        'sampling_reference':'results/v12/dev/scene_sampling_curriculum_pilot001',
        'pool_sizes':[p['size'] for p in pools],'resets_only_at_natural_terminals':True,
        'validation_steps':list(STEPS),'validation':'same100dev cases25per size; initial and all20kpoints',
        'screen':{'steps':[180000,200000],'safe_min_per100':10,'collision_max_per100':20,'safe_scene_seeds_min':3,'additional_safe_vs_sampling_min':5,'additional_collisions_vs_sampling_max':3},
        'comparison':'primary: identical seed41 scene-sampling curriculum without the annular bonus; secondary: original seed41 main run',
        'source_before':before,'files':files,'manifests':{s:sha(ROOT/f'data/benchmarks_v12/{s}/manifest.json') for s in ('train','dev')},
        'new_data_scope':'train outcomes and dev diagnostics only','formal_release_eligible':False,'automatic_extension':False,'automatic_adoption':False,
        'resource_budget_cores':2,'total_target_cores':18,'minimum_memory_headroom_bytes':4*2**30}
    write(OUT/'protocol.json',protocol)
    print(json.dumps({'prepared':True,'protocol_sha256':sha(OUT/'protocol.json'),'pool_sizes':protocol['pool_sizes'],'World_steps':0,'optimizer_updates':0}))

def verify():
    p=json.loads((OUT/'protocol.json').read_text())
    if p['harness_sha256']!=sha(__file__):raise ValueError('Harness changed')
    for rel,expected in p['files'].items():
        if sha(OUT/rel)!=expected:raise ValueError('Prepared source changed: '+rel)
    for split,expected in p['manifests'].items():
        if sha(ROOT/f'data/benchmarks_v12/{split}/manifest.json')!=expected:raise ValueError('Frozen split changed')
    return p

def resources():
    import psutil
    maximum=int(Path('/sys/fs/cgroup/memory.max').read_text());used=int(Path('/sys/fs/cgroup/memory.current').read_text())
    return {'RAM_available':min(psutil.virtual_memory().available,maximum-used),'disk_free':shutil.disk_usage(OUT).free}

def run(cpus):
    protocol=verify();import psutil
    if len(cpus)!=2 or not set(cpus)<=os.sched_getaffinity(0):raise ValueError('Two observed available CPUs required')
    u=lambda:int(dict(x.split() for x in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())['usage_usec'])
    start,t=u(),time.monotonic();busy=psutil.cpu_percent(interval=3,percpu=True);cores=(u()-start)/1e6/(time.monotonic()-t)
    row={**resources(),'measured_used_cores':cores,'cpus':cpus,'host_busy_percent':[busy[i] for i in cpus]}
    row['admitted']=row['RAM_available']>=4*2**30 and row['disk_free']>=2*2**30 and cores+2<=18 and max(row['host_busy_percent'])<=50
    write(OUT/'resource_admission.json',row)
    if not row['admitted']:raise RuntimeError('Resource admission failed')
    os.sched_setaffinity(0,cpus);os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    sys.path.insert(0,str(OUT/'code'))
    from control.train import train
    config=json.loads((OUT/'requested_config.json').read_text())
    write(OUT/'launch_receipt.json',{'at_utc':now(),'pid':os.getpid(),'pgid':os.getpgrp(),'cpus':cpus,'protocol_sha256':sha(OUT/'protocol.json'),
        'from_scratch':True,'checkpoint_loaded':False,'BC_updates':0,'formal_release_eligible':False})
    stop=threading.Event()
    def watch_memory():
        bad=0
        with (OUT/'runtime_resources.jsonl').open('x',buffering=1) as log:
            while not stop.wait(30):
                row={**resources(),'at_utc':now()}
                bad=bad+1 if row['RAM_available']<4*2**30 or row['disk_free']<2**30 else 0
                row['sustained_pressure_checks']=bad;log.write(json.dumps(row)+'\n');log.flush()
                if bad>=2:
                    os.kill(os.getpid(),signal.SIGINT);return
    watcher=threading.Thread(target=watch_memory,daemon=True);watcher.start()
    try:train(config,OUT/'run')
    except BaseException:
        write(OUT/'interrupted.json',{'at_utc':now(),'error':traceback.format_exc(),'automatic_resume':False});raise
    finally:stop.set();watcher.join(timeout=1)
    verify();compare()

def compare():
    p=verify();finish=json.loads((OUT/'run/summary.json').read_text())
    if finish.get('step')!=200000 or finish.get('SAC_updates')!=98001:raise ValueError('Incomplete registered run')
    initial=json.loads((OUT/'run/initial_validation.json').read_text());before=json.loads((OUT/'reference/initial_validation.json').read_text())
    fields=('n_usv','scenario_seed','reason','elapsed_s');key=lambda r:tuple(r[k] for k in fields)
    initial_match=sorted(map(key,initial['records']))==sorted(map(key,before['records']))
    measured={r['step']:r for r in (json.loads(x) for x in (OUT/'run/validation.jsonl').read_text().splitlines())}
    points=[]
    for step in STEPS:
        row=measured[step];ref=json.loads((OUT/f'reference/validation_{step:06d}.json').read_text())
        identity=lambda r:(r['n_usv'],r['scenario_seed'],r['scenario_sha256'])
        if sorted(map(identity,row['records']))!=sorted(map(identity,ref['records'])):raise ValueError('Unpaired dev cases')
        seeds={r['scenario_seed'] for r in row['records'] if r['reason']=='safe_success'}
        points.append({'step':step,'pilot_safe':row['successes'],'pilot_collisions':row['collisions'],
            'main_safe':ref['successes'],'main_collisions':ref['collisions'],'safe_scene_seeds':len(seeds),
            'screen_passed':row['successes']>=10 and row['collisions']<=20 and len(seeds)>=3})
    reference_root=ROOT/'results/v12/dev/scene_sampling_curriculum_pilot001'
    if sha(reference_root/'protocol.json')!=p['sampling_reference_protocol_sha256']:raise ValueError('Sampling reference protocol changed')
    sampling_finish=json.loads((reference_root/'run/summary.json').read_text())
    if sampling_finish.get('step')!=200000:raise ValueError('Sampling reference is not complete; do not invent comparator results')
    reference_rows={r['step']:r for r in (json.loads(x) for x in (reference_root/'run/validation.jsonl').read_text().splitlines())}
    for point in points:
        ref=reference_rows[point['step']];current=measured[point['step']]
        identity=lambda row:(row['n_usv'],row['scenario_seed'],row['scenario_sha256'])
        if sorted(map(identity,current['records']))!=sorted(map(identity,ref['records'])):raise ValueError('Sampling comparator uses different cases')
        point.update(sampling_safe=ref['successes'],sampling_collisions=ref['collisions'])
        point['screen_passed']=point['screen_passed'] and point['pilot_safe']>=ref['successes']+5 and point['pilot_collisions']<=ref['collisions']+3
    write(OUT/'comparison.json',{'complete':True,'initial_physical_outcomes_match':initial_match,'points':points,
        'diagnostic_screen_met':initial_match and all(r['screen_passed'] for r in points if r['step'] in (180000,200000)),
        'formal_performance_claim':False,'convergence_claim':False,'automatic_extension':False,'automatic_adoption':False,
        'protocol_sha256':sha(OUT/'protocol.json')})
    write(OUT/'ARTIFACTS_SHA256.json',{p.relative_to(OUT).as_posix():sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and '__pycache__' not in p.parts})

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('prepare','run','compare'));parser.add_argument('--cpus',nargs=2,type=int)
    args=parser.parse_args()
    if args.command=='prepare':prepare()
    elif args.command=='run':run(args.cpus)
    else:compare()
