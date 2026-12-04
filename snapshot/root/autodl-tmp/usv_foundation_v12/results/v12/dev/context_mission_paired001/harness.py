"""Bounded, private development comparison; never exports a release checkpoint."""
from __future__ import annotations
import argparse
import copy
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

ROOT = Path('/root/autodl-tmp/usv_foundation_v12')
STAGE = ROOT/'results/v12/dev/context_mission_candidate_preparation001'
OUT = ROOT/'results/v12/dev/context_mission_paired001'
PARENT = ROOT/'results/v12/dev/fusion_actor_lr_stability_diagnostic001/parent/source_final400k.pt'
PARENT_SHA = '539907c9186ae826260dd41e8df00ef9a0c285f0800ab7100fd543e96f77eebe'
FORMAT = 'usv-private-context-mission-diagnostic-v1-NOT-FORMAL'
ARMS = {'legacy69': 'marine-fusion-role-v3', 'context77': 'marine-fusion-physical-context-v4'}
START, BUDGET, NEW_UPDATES = 400000, 80000, 38001
POINTS = (0, 20000, 40000, 60000, 80000)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def now(): return datetime.now(timezone.utc).isoformat()


def write(path, obj):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False); f.write('\n')


def emit(stream, obj):
    stream.write(json.dumps(obj, ensure_ascii=False, allow_nan=False)+'\n'); stream.flush()


def digest(value):
    import numpy as np
    import torch
    h = hashlib.sha256()
    def walk(v):
        if isinstance(v, torch.Tensor): v = v.detach().cpu().contiguous().numpy()
        if isinstance(v, np.ndarray):
            h.update(str((str(v.dtype), v.shape)).encode()); h.update(v.tobytes())
        elif isinstance(v, dict):
            for k in sorted(v, key=str): h.update(str(k).encode()); walk(v[k])
        elif isinstance(v, (list, tuple)):
            for x in v: walk(x)
        else: h.update(repr(v).encode())
    walk(value); return h.hexdigest()


def prepared():
    protocol = json.loads((OUT/'protocol.json').read_text())
    for rel, expected in protocol['files'].items():
        if sha(OUT/rel) != expected: raise ValueError('Prepared source changed: '+rel)
    if sha(__file__) != protocol['harness_sha256']: raise ValueError('Harness changed')
    if sha(PARENT) != PARENT_SHA: raise ValueError('Parent changed')
    for split, expected in protocol['manifests'].items():
        if sha(ROOT/f'data/benchmarks_v12/{split}/manifest.json') != expected: raise ValueError('Frozen split changed')
    return protocol


def prepare():
    if set(p.name for p in OUT.iterdir()) != {'harness.py'}: raise FileExistsError('Preparation requires a fresh directory')
    preflight = ROOT/'results/v12/dev/context_mission_preflight001/summary.json'
    if sha(preflight) != 'fc1ffadb17184c492de8161fe8511afcb4f13720187a670f098de1a8bf8385e9': raise ValueError('Wrong preflight')
    evidence = json.loads(preflight.read_text())
    if not evidence['passed'] or evidence['optimizer_updates'] != 0: raise ValueError('Preflight not passed')
    code = OUT/'code'; code.mkdir()
    staged = json.loads((STAGE/'STAGED_SHA256.json').read_text())
    for rel, expected in staged.items():
        path = Path(rel)
        if path.parts[0] != 'v12_context_mission_candidate' or path.suffix != '.py': continue
        src = STAGE/path
        if sha(src) != expected: raise ValueError('Candidate changed after preflight')
        dest = code/Path(*path.parts[1:]); dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(src, dest)
    # Same evaluator with direct substep collision and hold-reset telemetry.
    evaluator = ROOT/'evaluate_foundation.py'
    if sha(evaluator) != '6bb9ddb0dccab81bd041ef12cc0ca51e5510321d64c98eb6c8ede23338ab5805': raise ValueError('Wrong evaluator source')
    shutil.copyfile(evaluator, code/'evaluate_foundation.py')
    shutil.copyfile(STAGE/'v12_context_mission_experiment_plan.md', OUT/'experiment_plan.md')
    multi_protocol = ROOT/'results/v12/dev/multi_fusion73_400k_mechanism001/diagnostic_protocol.json'
    previous = json.loads(multi_protocol.read_text())
    if previous['command'][previous['command'].index('--alns-iterations')+1] != '16': raise ValueError('Wrong multi diagnostic')
    cases = []
    dev = ROOT/'data/benchmarks_v12/dev'
    for i in range(25):
        for m in range(3, 7):
            rel = f'{m}_1/{i:03d}.json'; p = dev/rel; scene = json.loads(p.read_text())
            cases.append({'mode':'single','method':'ARBoids','relative':rel,'sha256':sha(p), 'id':scene['id']})
    for scene in previous['selected_scenes']:
        if sha(dev/scene['path']) != scene['sha256']: raise ValueError('Multi diagnostic case changed')
        for method in previous['methods']:
            cases.append({'mode':'multi','method':method,'relative':scene['path'], 'sha256':scene['sha256'],'id':scene['id']})
    files = {p.relative_to(OUT).as_posix():sha(p) for p in code.rglob('*.py')}
    files['experiment_plan.md'] = sha(OUT/'experiment_plan.md')
    protocol = {'schema':'usv-context-mission-paired-development-v1','created_at_utc':now(),
        'harness_sha256':sha(__file__),'files':files,'parent':str(PARENT),'parent_sha256':PARENT_SHA,
        'preflight_sha256':sha(preflight),'previous_multi_protocol_sha256':sha(multi_protocol),
        'manifests':{s:sha(ROOT/f'data/benchmarks_v12/{s}/manifest.json') for s in ('train','dev')},
        'arms':ARMS,'order':list(ARMS),'local_world_steps_per_arm':BUDGET,'new_updates_per_arm':NEW_UPDATES,
        'parent_world_steps':START,'parent_RL_updates':198001,'historical_BC_updates':4000,'new_BC_updates':0,
        'first_update_after_local_world_step':4000,'update_every':2,'replay':'fresh200000 active-vessel rows; uniform sampling',
        'train_strata':'one single worker and one multi worker; natural deadlines; L_agi=1',
        'settings_changes':['explicit_schema','mission_training=true','no new BC','fresh Replay','absolute parent+local step'],
        'migration':'zero-fill only eight new context columns and corresponding Adam moments; preserve every old tensor/optimizer/RNG',
        'validation_points':list(POINTS),'cases':cases,'alns_iterations':16,'efficacy_calibration':None,
        'screen':{'points':[60000,80000],'fewer_multi_collisions':2,'no_fewer_confirmations':True,
            'maximum_extra_single_collisions':1,'maximum_lost_single_successes':3,'absolute_single_success_min':69,
            'absolute_single_collision_max':5,'final_safe_multi_min':3},
        'resource_max_own_cores':4,'total_target_cores':18,'minimum_RAM_headroom_bytes':4*2**30,
        'formal_evaluation':False,'convergence_claim':False,'automatic_extension':False,'automatic_adoption':False}
    write(OUT/'protocol.json', protocol)
    print(json.dumps({'prepared':True,'protocol_sha256':sha(OUT/'protocol.json'),'world_steps':0,'optimizer_updates':0}))


def modules():
    os.environ.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
    sys.path.insert(0, str(OUT/'code'))
    import torch
    torch.set_num_threads(2); torch.set_num_interop_threads(1)


def memory():
    import psutil
    maximum = Path('/sys/fs/cgroup/memory.max').read_text().strip()
    current = int(Path('/sys/fs/cgroup/memory.current').read_text())
    free = min(psutil.virtual_memory().available, int(maximum)-current) if maximum != 'max' else psutil.virtual_memory().available
    return {'effective_available_bytes':free, 'cgroup_used_bytes':current,'disk_free_bytes':shutil.disk_usage(OUT).free}


def admission(cpus):
    import psutil
    def usage(): return int(dict(x.split() for x in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())['usage_usec'])
    u, t = usage(), time.monotonic(); busy = psutil.cpu_percent(interval=3, percpu=True)
    used = (usage()-u)/1e6/(time.monotonic()-t)
    row = {**memory(),'at_utc':now(),'cpus':cpus,'host_busy_percent':[busy[c] for c in cpus], 'measured_used_cores':used}
    row['admitted'] = (used+len(cpus)<=18 and max(row['host_busy_percent'])<=50 and row['effective_available_bytes']>=4*2**30 and row['disk_free_bytes']>=2*2**30)
    return row


def initialize(parent, arm):
    import numpy as np
    import torch
    from control.sac import SharedSAC
    from control.train import Replay
    settings = copy.deepcopy(parent['config'])
    settings.update(observation_schema=ARMS[arm],mission_training=True,
        mission_training_schedulers=['Fixed3Parallel','NearestDistance'],imitation_steps=0,imitation_updates=0,
        workers=2,worlds=2,threads=2,validation_workers=2,train_library=str(ROOT/'data/benchmarks_v12/train'),
        dev_library=str(ROOT/'data/benchmarks_v12/dev'))
    sac = SharedSAC(settings); state = copy.deepcopy(parent['training']); expanded = []
    def grow(t):
        if t.ndim != 2 or t.shape[1] != 10: raise ValueError('Unexpected context matrix')
        return torch.cat((t, torch.zeros((t.shape[0],8),dtype=t.dtype,device=t.device)),dim=1)
    if arm == 'context77':
        for group, names in [('actor',['observation.context.weight']),
                ('critic',['q1.observation.context.weight','q2.observation.context.weight']),
                ('target',['q1.observation.context.weight','q2.observation.context.weight'])]:
            for name in names:
                state[group][name] = grow(state[group][name]); expanded.append(group+'.'+name)
        for group in ('actor','critic'):
            names = [name for name,_ in getattr(sac,group).named_parameters()]
            ids = [n for g in state[group+'_optimizer']['param_groups'] for n in g['params']]
            if len(names)!=len(ids): raise ValueError('Optimizer parameter order mismatch')
            for name, ident in zip(names,ids):
                if name.endswith('observation.context.weight'):
                    for moment in ('exp_avg','exp_avg_sq'):
                        state[group+'_optimizer']['state'][ident][moment] = grow(state[group+'_optimizer']['state'][ident][moment])
        state['observation_contract'] = sac.actor.spec.metadata()
        state['actor_config']['observation_schema'] = sac.actor.observation_schema
    sac.restore(state)
    # Inverse migration verifies EVERY inherited parameter, optimizer, scalar and metadata field.
    normalized = copy.deepcopy(sac.training_state())
    if arm == 'context77':
        for group in ('actor','critic','target'):
            for name, value in list(normalized[group].items()):
                if name.endswith('observation.context.weight'):
                    if torch.count_nonzero(value[:,10:]): raise ValueError('New physical input has nonzero initial weights')
                    normalized[group][name] = value[:,:10].contiguous()
        for group in ('actor','critic'):
            names=[name for name,_ in getattr(sac,group).named_parameters()]
            ids=[i for g in normalized[group+'_optimizer']['param_groups'] for i in g['params']]
            for name,ident in zip(names,ids):
                if name.endswith('observation.context.weight'):
                    value=normalized[group+'_optimizer']['state'][ident]
                    for k in ('exp_avg','exp_avg_sq'):
                        if torch.count_nonzero(value[k][:,10:]): raise ValueError('New Adam moments not zero')
                        value[k]=value[k][:,:10].contiguous()
        normalized['observation_contract'] = copy.deepcopy(parent['training']['observation_contract'])
        normalized['actor_config']['observation_schema'] = parent['training']['actor_config']['observation_schema']
    inherited_digest, restored_digest = digest(parent['training']), digest(normalized)
    if inherited_digest != restored_digest: raise ValueError('Migration changed inherited training state')
    rng = np.random.default_rng(); rng.bit_generator.state=copy.deepcopy(parent['numpy_rng'])
    torch.set_rng_state(parent['torch_cpu_rng'].clone())
    replay = Replay(settings['capacity'],sac.actor.observation_dim)
    identity = {'arm':arm,'settings':settings,'expanded_parameter_matrices':expanded,
        'inherited_training_state_sha256':inherited_digest,'inverse_migration_sha256':restored_digest,
        'numpy_rng_sha256':digest(rng.bit_generator.state),'torch_rng_sha256':digest(torch.get_rng_state()),
        'replay_rows':0,'parent_sha256':PARENT_SHA,'parent_RL_updates':sac.updates,
        'historical_BC_updates':parent['imitation_updates'],'new_BC_updates':0}
    return sac,replay,rng,settings,identity


def migration_check(parent):
    import numpy as np
    import torch
    from env.world import World
    from control.features import observe
    from control.sac import pack_observation
    a,_,_,_,ia=initialize(parent,'legacy69'); b,_,_,_,ib=initialize(parent,'context77')
    states=[]
    # Initial observable train states only: zero World steps, not a new evaluation subset.
    for group in ('3_1','4_1','5_1','6_1','6_3','9_4'):
        world=World(json.loads((ROOT/f'data/benchmarks_v12/train/{group}/000.json').read_text()))
        x=torch.as_tensor(pack_observation(observe(world,mode='fusion',schema=ARMS['legacy69'])))
        y=torch.as_tensor(pack_observation(observe(world,mode='fusion',schema=ARMS['context77'])))
        with torch.no_grad():
            aj,_=a.actor(x,deterministic=True,with_logprob=False);bj,_=b.actor(y,deterministic=True,with_logprob=False)
            comparisons=[('action',aj,bj)]
            for name in ('critic','target'):
                qa=getattr(a,name)(x,aj);qb=getattr(b,name)(y,aj)
                comparisons.extend((f'{name}{i}',u,v) for i,(u,v) in enumerate(zip(qa,qb)))
            for name,u,v in comparisons:
                if not torch.allclose(u,v,rtol=1e-5,atol=2e-6): raise ValueError('Initial migration not numerically equivalent: '+name)
            states.append({'group':group,'max_abs_errors':{name:float((u-v).abs().max()) for name,u,v in comparisons}})
    return {'passed':True,'rtol':1e-5,'atol':2e-6,'world_steps':0,'optimizer_updates':0,
        'original':ia,'expanded':ib,'comparisons':states,'unchanged_tensors_bitwise':True,'cross_architecture_bitwise_claim':False}


def snapshot(path, sac, replay, rng, arm, local_step, full=False):
    import torch
    data={'format':FORMAT,'formal_export_allowed':False,'arm':arm,'local_world_steps':local_step,
        'absolute_world_steps':START+local_step,'parent_checkpoint_sha256':PARENT_SHA,
        'protocol_sha256':sha(OUT/'protocol.json'),'new_BC_updates':0,'inherited_BC_updates':4000,
        'actor':sac.actor.state_dict(),'actor_config':sac.actor.distribution_config(),
        'actor_state_sha256':digest(sac.actor.state_dict()),'RL_updates':sac.updates}
    if full: data.update(training=sac.training_state(),replay=replay.state_dict(),
        numpy_rng=copy.deepcopy(rng.bit_generator.state),torch_cpu_rng=torch.get_rng_state())
    with path.open('xb') as f: torch.save(data,f)
    return sha(path)


def evaluation_initialize(checkpoint, expected):
    os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    sys.path.insert(0,str(OUT/'code'))
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    from control.sac import LowerPolicy
    from control.controller import FusionController
    from scheduling.execution import ensure_fleet_execution_controller
    import evaluate_foundation as ev
    if sha(checkpoint)!=expected: raise ValueError('Private evaluation checkpoint changed')
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if state['format']!=FORMAT or state['formal_export_allowed']: raise ValueError('Wrong private checkpoint')
    actor=LowerPolicy(**state['actor_config']);actor.load_state_dict(state['actor']);actor.eval()
    if digest(actor.state_dict())!=state['actor_state_sha256']: raise ValueError('Live actor not bound to private checkpoint')
    controller=ensure_fleet_execution_controller(FusionController(baseline='ARBoids',actor=actor,training=True,seed=73))
    ev._CONTROLLERS[(checkpoint,'ARBoids',73,'cpu')]=(controller,copy.deepcopy(controller.save_state()))


def evaluation_episode(job):
    from evaluate_foundation import _run_episode
    return _run_episode(job)


def evaluate(arm_dir, step, checkpoint, checksum, protocol):
    evaldir=arm_dir/f'dev_{step:06d}';evaldir.mkdir()
    fingerprint=hashlib.sha256((sha(OUT/'protocol.json')+checksum+str(step)).encode()).hexdigest()
    jobs=[]
    for index, case in enumerate(protocol['cases']):
        p=ROOT/'data/benchmarks_v12/dev'/case['relative']
        if sha(p)!=case['sha256']: raise ValueError('Frozen development case changed')
        scene=json.loads(p.read_text())
        jobs.append({'out':str(evaldir),'record_path':f"records/{index:03d}_{case['method']}.json",
            'fingerprint':fingerprint,'scene':scene,'scene_sha256':case['sha256'],'mode':case['mode'],
            'method':case['method'],'group':case['relative'].split('/')[0],'controller_baseline':'ARBoids',
            'controller_role':'private_bound_diagnostic_actor_NOT_FORMAL','trained_seed':73,
            'checkpoint':str(checkpoint),'checkpoint_sha256':checksum,'device':'cpu',
            'alns_iterations':16,'efficacy_calibration':None})
    write(evaldir/'evaluation_manifest.json',{'formal_evaluation':False,'jobs':jobs,'protocol_sha256':sha(OUT/'protocol.json')})
    # Child-only imports/initialization; training RNG is never consumed by evaluation.
    with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn'),initializer=evaluation_initialize,
            initargs=(str(checkpoint),checksum)) as pool:
        records=list(pool.map(evaluation_episode,jobs))
    result={'local_step':step,'absolute_step':START+step,'checkpoint_sha256':checksum,'formal_evaluation':False}
    for mode in ('single','multi'):
        rows=[r for r in records if r['mode']==mode]
        result[mode]={'episodes':len(rows),'terminal_counts':dict(Counter(r['reason'] for r in rows)),
            'safe_successes':sum(r['safe_success'] for r in rows),'collisions':sum(r['reason'].endswith('collision') for r in rows),
            'confirmed_targets':sum(r['confirmed_count'] for r in rows),'constraint_violations':sum(r['constraint_violations'] for r in rows),
            'reinforcements':sum(r['reinforcement_count'] for r in rows)}
    write(evaldir/'summary.json',result);return result


def raw_chunk(out, number, rows):
    import numpy as np
    keys=('state','joint','successor','rewards','replay_mask','policy_terminal','action_time_assignments',
          'physical_successor_assignments','successor_assignments','policy_action','executed_action','idle_override')
    offsets=np.r_[0,np.cumsum([len(r['state']) for r in rows])]
    arrays={k:np.concatenate([r[k] for r in rows]) for k in keys}
    arrays.update(offsets=offsets,absolute_step=np.asarray([r['record']['step'] for r in rows]),
        world_terminal=np.asarray([r['terminal'] for r in rows]),
        scenario_id=np.asarray([r['record']['scenario_id'] for r in rows]),
        training_stratum=np.asarray([r['record']['training_stratum'] for r in rows]),
        episode_id=np.asarray([r['record']['episode_id'] for r in rows]))
    with (out/f'raw_{number:03d}.npz').open('xb') as f:np.savez_compressed(f,**arrays)


def yield_for_shared_resources(log):
    """Collector workers are awaiting commands here; no physics advances while waiting."""
    def usage():return int(dict(x.split() for x in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())['usage_usec'])
    while True:
        start,t=usage(),time.monotonic();time.sleep(2)
        other=(usage()-start)/1e6/(time.monotonic()-t)
        resources={**memory(),'measured_idle_stage_cores':other,'reserved_own_cores':4}
        if resources['effective_available_bytes']<4*2**30:raise RuntimeError('RAM headroom below4GiB: stopping own candidate')
        if resources['disk_free_bytes']<2**30:raise RuntimeError('Disk headroom below1GiB: stopping own candidate')
        if other+4<=18:return resources
        emit(log,{'event':'resource_wait','at_utc':now(),'resources':resources,'physics_advanced':False})
        time.sleep(10)


def run_arm(parent,arm,protocol):
    import numpy as np
    import torch
    from control.collectors import ProcessCollector
    from control.train import add_collected_transition
    out=OUT/arm;out.mkdir();(out/'raw').mkdir()
    sac,replay,rng,settings,identity=initialize(parent,arm)
    write(out/'initial_identity.json',identity)
    local=updates=inserted=physical=option_ends=0;counts=Counter();terminal_counts=Counter();raw=[];raw_number=0
    started=time.monotonic();validations=[];losses={}
    with (out/'training.jsonl').open('x',buffering=1) as log, (out/'validation.jsonl').open('x',buffering=1) as vlog:
        try:
            initial=out/'at_000000.diagnostic.pt';checksum=snapshot(initial,sac,replay,rng,arm,0)
            measured=evaluate(out,0,initial,checksum,protocol);validations.append(measured);emit(vlog,measured)
            with ProcessCollector(settings,rng,sac.actor,parent['episodes_started']) as collector:
                while local<BUDGET:
                    for row in collector.batch(START+local,BUDGET-local):
                        local+=1;physical+=len(row['state']);n=add_collected_transition(replay,row);inserted+=n
                        counts[row['record']['training_stratum']+'_world_steps']+=1
                        counts[row['record']['training_stratum']+'_replay_rows']+=n
                        counts['IDLE_rows_excluded']+=int((~row['replay_mask']).sum())
                        option_ends+=int((row['policy_terminal'] & row['replay_mask']).sum())
                        raw.append(row)
                        if row['terminal']:
                            terminal_counts[row['record']['training_stratum']+':'+row['record']['reason']]+=1
                            emit(log,{**row['record'],'local_step':local})
                        if local>=4000 and local%2==0:
                            losses=sac.update(replay.sample(settings['batch_size'],rng,sac.device));updates+=1
                            if not all(np.isfinite(v) for v in losses.values()):raise FloatingPointError('Nonfinite loss')
                        if local%1000==0:
                            raw_chunk(out/'raw',raw_number,raw);raw=[];raw_number+=1
                            resources=yield_for_shared_resources(log)
                            emit(log,{'event':'progress','local_step':local,'local_updates':updates,'absolute_step':START+local,
                                'RL_updates':sac.updates,'wall_seconds':time.monotonic()-started,'physical_rows':physical,
                                'replay_insertions':inserted,'counts':dict(counts),'option_terminal_rows':option_ends,
                                'terminal_counts':dict(terminal_counts),'resources':resources,**losses})
                            if resources['effective_available_bytes']<4*2**30:raise RuntimeError('RAM headroom below4GiB: stopping own candidate')
                            if resources['disk_free_bytes']<2**30:raise RuntimeError('Disk headroom below1GiB: stopping own candidate')
                    if local in POINTS:
                        path=out/f'at_{local:06d}.diagnostic.pt';checksum=snapshot(path,sac,replay,rng,arm,local,full=local==BUDGET)
                        before=digest(torch.get_rng_state())
                        measured=evaluate(out,local,path,checksum,protocol);validations.append(measured);emit(vlog,measured)
                        if digest(torch.get_rng_state())!=before:raise RuntimeError('Evaluation consumed training RNG')
                for record in collector.unfinished_records(START+local):emit(log,{**record,'local_step':local})
            if raw:raw_chunk(out/'raw',raw_number,raw)
            if local!=BUDGET or updates!=NEW_UPDATES or sac.updates!=198001+NEW_UPDATES:raise AssertionError('Budget mismatch')
            result={'complete':True,'arm':arm,'world_steps':local,'new_RL_updates':updates,'inherited_RL_updates':198001,
                'new_BC_updates':0,'inherited_BC_updates':4000,'parent_sha256':PARENT_SHA,'counts':dict(counts),
                'terminal_counts':dict(terminal_counts),'physical_rows':physical,'replay_insertions':inserted,
                'option_terminal_rows':option_ends,'validation':validations,'wall_seconds':time.monotonic()-started,
                'formal_export_allowed':False,'convergence_claim':False,'independent_seed_replication':False}
            write(out/'summary.json',result);return result
        except BaseException:
            if raw:raw_chunk(out/'raw',raw_number,raw)
            write(out/'interrupted.json',{'complete':False,'world_steps':local,'new_RL_updates':updates,
                'exception':traceback.format_exc(),'automatic_resume':False})
            raise


def compare():
    results={arm:json.loads((OUT/arm/'summary.json').read_text()) for arm in ARMS}
    checks=[]
    for step in (60000,80000):
        a,b=[next(r for r in results[arm]['validation'] if r['local_step']==step) for arm in ARMS]
        conditions={'multi_collisions_reduced_by_two':b['multi']['collisions']<=a['multi']['collisions']-2,
            'confirmations_no_fewer':b['multi']['confirmed_targets']>=a['multi']['confirmed_targets'],
            'single_collisions_retained':b['single']['collisions']<=a['single']['collisions']+1,
            'single_successes_retained':b['single']['safe_successes']>=a['single']['safe_successes']-3,
            'single_safe_absolute':b['single']['safe_successes']>=69,'single_collision_absolute':b['single']['collisions']<=5}
        if step==80000:conditions['multi_safe_absolute']=b['multi']['safe_successes']>=3
        checks.append({'local_step':step,'conditions':conditions,'legacy69':a,'context77':b,'passed':all(conditions.values())})
    write(OUT/'comparison.json',{'complete':True,'diagnostic_screen_met':all(c['passed'] for c in checks),'checks':checks,
        'formal_evaluation':False,'automatic_adoption':False,'automatic_extension':False,'protocol_sha256':sha(OUT/'protocol.json')})


def run(cpus):
    protocol=prepared()
    if len(cpus)!=4 or len(set(cpus))!=4 or not set(cpus)<=os.sched_getaffinity(0):raise ValueError('Require4available CPUs')
    resources=admission(cpus)
    write(OUT/'resource_admission.json',resources)
    if not resources['admitted']:raise RuntimeError('Resource admission failed; no learning started')
    os.sched_setaffinity(0,cpus);modules()
    import torch
    from control.sac import read_checkpoint
    parent=read_checkpoint(PARENT)
    if parent['step']!=START or parent['training']['updates']!=198001 or parent['config']['seed']!=73:raise ValueError('Wrong parent step/seed')
    write(OUT/'migration_check.json',migration_check(parent))
    write(OUT/'launch_receipt.json',{'at_utc':now(),'pid':os.getpid(),'pgid':os.getpgrp(),'cpus':cpus,
        'protocol_sha256':sha(OUT/'protocol.json'),'parent_sha256':PARENT_SHA,'new_BC_updates':0})
    for arm in ARMS:run_arm(parent,arm,protocol)
    prepared();compare()
    write(OUT/'ARTIFACTS_SHA256.json',{p.relative_to(OUT).as_posix():sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and '__pycache__' not in p.parts})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','run','compare'])
    parser.add_argument('--cpus',type=int,nargs=4);args=parser.parse_args()
    if args.command=='prepare':prepare()
    elif args.command=='run':run(args.cpus)
    else:compare()
