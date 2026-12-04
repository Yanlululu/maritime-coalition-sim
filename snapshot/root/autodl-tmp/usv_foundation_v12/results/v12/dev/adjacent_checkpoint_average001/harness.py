"""Prospective development-only adjacent-parameter-average diagnostic.

Every candidate is actually executed. Reported outcome curves are never smoothed.
No original checkpoint or source file is modified and no optimizer is constructed.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,copy,hashlib,json,os,shutil,sys,time,traceback
ROOT=Path('/root/autodl-tmp/usv_foundation_v12')
OUT=ROOT/'results/v12/dev/adjacent_checkpoint_average001'
FORMAT='usv-private-adjacent-parameter-average-v1'
SEEDS=(41,73,109)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def write(p,x):
    with p.open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def resource():
    import psutil
    return {'memory_available':min(psutil.virtual_memory().available,
        int(Path('/sys/fs/cgroup/memory.max').read_text())-int(Path('/sys/fs/cgroup/memory.current').read_text())),
        'disk_free':shutil.disk_usage(OUT).free}
def prepare():
    if {p.name for p in OUT.iterdir()}!={'harness.py'}:raise FileExistsError('Fresh study required')
    code=OUT/'code';code.mkdir()
    sources={}
    for folder in ('env','control','scheduling','data'):
        (code/folder).mkdir()
        for p in sorted((ROOT/folder).glob('*.py')):
            rel=p.relative_to(ROOT);shutil.copyfile(p,code/rel);sources[rel.as_posix()]=sha(p)
    shutil.copyfile(ROOT/'evaluate_foundation.py',code/'evaluate_foundation.py')
    sources['evaluate_foundation.py']=sha(code/'evaluate_foundation.py')
    runs=[]
    for mode,final in (('fusion',400000),('sac',600000)):
        for seed in SEEDS:
            source=ROOT/f'results/v12/main_training_attempt002/{mode}_seed_{seed}'
            config=json.loads((source/'config.json').read_text())
            assert config['policy_mode']==mode and config['seed']==seed
            assert all(sources[k]==v for k,v in config['training_source_sha256'].items())
            if mode=='sac':assert config['imitation_steps']==config['imitation_updates']==0
            reference=[json.loads(x) for x in (source/'validation.jsonl').read_text().splitlines() if x]
            reference=next(r for r in reference if r['step']==final)
            name=f'{mode}_seed_{seed}';p=OUT/name;p.mkdir()
            write(p/'original_final_validation.json',reference)
            parents=[]
            for step in range(final-40000,final+1,10000):
                c=source/f'checkpoints/validation_{step:09d}.pt'
                if not c.is_file():raise FileNotFoundError(c)
                parents.append({'path':str(c),'step':step,'sha256':sha(c)})
            runs.append({'name':name,'mode':mode,'seed':seed,'last_main_step':final,'parents':parents,
                'reference_sha256':sha(p/'original_final_validation.json')})
    cases=[]
    dev=ROOT/'data/benchmarks_v12/dev'
    for i in range(25):
        for m in range(3,7):
            p=dev/f'{m}_1/{i:03d}.json';cases.append({'path':str(p),'sha256':sha(p)})
    protocol={'schema':'usv-adjacent-parameter-average-diagnostic-v1','created_at_utc':now(),
        'harness_sha256':sha(__file__),'source_sha256':sources,'runs':runs,'cases':cases,
        'dev_manifest_sha256':sha(dev/'manifest.json'),'World_steps_before_evaluation':0,'optimizer_updates':0,
        'average':'unweighted float64 arithmetic mean of every floating Actor tensor across the last five registered 10k checkpoints; cast back to original dtype',
        'selection':'same last-five rule for all six independent main runs; no per-seed or performance-ranked checkpoint selection',
        'format':FORMAT,'historical_RL_update_count':'original final checkpoint count, never the sum across overlapping checkpoint histories',
        'fresh_training':False,'resume_allowed':False,'formal_evaluation':False,'automatic_adoption':False,'automatic_extension':False,
        'screens':{
            'fusion':{'additional_safe_total_across300_min':15,'additional_collisions_total_max':0,'per_seed_additional_collisions_max':2},
            'sac':{'additional_safe_total_across300_min':3,'additional_collisions_total_max':0,'per_seed_additional_collisions_max':2}},
        'interpretation':'exploratory actual-policy stabilization test; not an empirical plateau or independent replication of training',
        'resource_budget_cores':1,'minimum_memory_bytes':4*2**30,'maximum_total_quota_cores':18}
    write(OUT/'protocol.json',protocol)
    print(json.dumps({'prepared':True,'protocol_sha256':sha(OUT/'protocol.json'),'World_steps':0,'optimizer_updates':0}))
def verify():
    p=json.loads((OUT/'protocol.json').read_text())
    assert sha(__file__)==p['harness_sha256']
    assert all(sha(OUT/'code'/k)==v for k,v in p['source_sha256'].items())
    return p
def measured_other_cores():
    usage=lambda:int(dict(x.split() for x in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())['usage_usec'])
    a,t=usage(),time.monotonic();time.sleep(1)
    return (usage()-a)/1e6/(time.monotonic()-t)
def average(run):
    import torch
    from control.sac import read_checkpoint,LowerPolicy
    tensors=None;template=None;parent_updates=[];constructors=[]
    for item in run['parents']:
        path=Path(item['path'])
        if sha(path)!=item['sha256']:raise ValueError('Parent checkpoint changed')
        s=read_checkpoint(path);cfg=s['config'];training=s['training']
        if int(s['step'])!=item['step'] or cfg['policy_mode']!=run['mode'] or cfg['seed']!=run['seed']:
            raise ValueError('Parent identity mismatch')
        if run['mode']=='sac' and (s['imitation_updates'] or s['imitation_env_steps']):raise ValueError('BC found in pure SAC')
        actor=training['actor'];constructors.append({k:v for k,v in training['actor_config'].items() if k!='initial_adapter_log_std'})
        if tensors is None:tensors={k:v.double().clone() if v.is_floating_point() else v.clone() for k,v in actor.items()}
        else:
            if set(tensors)!=set(actor):raise ValueError('Network topology changed')
            for k,v in actor.items():
                if v.shape!=tensors[k].shape:raise ValueError('Parameter shape changed')
                if v.is_floating_point():tensors[k].add_(v.double())
                elif not torch.equal(tensors[k],v):raise ValueError('Nonfloat buffers differ')
        parent_updates.append(training['updates']);template=s
    assert all(x==constructors[0] for x in constructors)
    averaged={k:(v/len(run['parents'])).to(template['training']['actor'][k].dtype) if v.is_floating_point() else v
        for k,v in tensors.items()}
    if not all(torch.isfinite(v).all() for v in averaged.values()):raise ValueError('Nonfinite averaged tensor')
    with torch.random.fork_rng(devices=[]):actor=LowerPolicy(**template['training']['actor_config'])
    actor.load_state_dict(averaged);actor.eval()
    checkpoint=OUT/run['name']/'averaged_actor.pt'
    payload={'format':FORMAT,'formal_export_allowed':False,'actor':averaged,
        'actor_config':template['training']['actor_config'],'observation_contract':actor.spec.metadata(),
        'parent_checkpoints':run['parents'],'parent_RL_updates':parent_updates,
        'historical_unique_RL_updates':int(parent_updates[-1]),'new_RL_updates':0,
        'historical_BC_updates':template['imitation_updates'],'new_BC_updates':0,'resume_allowed':False,
        'protocol_sha256':sha(OUT/'protocol.json')}
    with checkpoint.open('xb') as f:torch.save(payload,f)
    write(OUT/run['name']/'weight_manifest.json',{'checkpoint_sha256':sha(checkpoint),
        'actor_parameters':sum(v.numel() for v in averaged.values()),'parent_checkpoints':run['parents'],
        'full_architecture_preserved':True,'new_optimizer_updates':0,'historical_BC_updates':template['imitation_updates']})
    return actor,checkpoint,sha(checkpoint)
def run(cpu):
    p=verify();r={**resource(),'used_cores_before':measured_other_cores(),'cpu':cpu}
    r['admitted']=r['memory_available']>=4*2**30 and r['disk_free']>=2*2**30 and r['used_cores_before']+1<=18 and cpu in os.sched_getaffinity(0)
    write(OUT/'admission.json',r)
    if not r['admitted']:raise RuntimeError('Resource admission failed')
    os.sched_setaffinity(0,{cpu});os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    sys.path.insert(0,str(OUT/'code'));import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    from control.controller import FusionController
    from scheduling.execution import ensure_fleet_execution_controller
    import evaluate_foundation as ev
    write(OUT/'launch_receipt.json',{'at_utc':now(),'pid':os.getpid(),'cpu':cpu,'protocol_sha256':sha(OUT/'protocol.json')})
    results=[]
    with (OUT/'progress.jsonl').open('x',buffering=1) as log:
        for run in p['runs']:
            actor,checkpoint,checksum=average(run)
            method='SAC' if run['mode']=='sac' else 'ARBoids'
            controller=ensure_fleet_execution_controller(FusionController(baseline=method,actor=actor,training=True,seed=run['seed']))
            ev._CONTROLLERS.clear();ev._CONTROLLERS[(str(checkpoint),method,run['seed'],'cpu')]=(controller,copy.deepcopy(controller.save_state()))
            destination=OUT/run['name']/'dev';destination.mkdir()
            records=[]
            for index,case in enumerate(p['cases']):
                if index%10==0:
                    row={**resource(),'used_idle_stage_cores':measured_other_cores()}
                    if row['memory_available']<4*2**30 or row['disk_free']<2**30:raise RuntimeError('Own job stopped for resource pressure')
                    while row['used_idle_stage_cores']+1>18:
                        log.write(json.dumps({'event':'resource_pause','run':run['name'],'at_utc':now(),**row})+'\n')
                        time.sleep(15);row={**resource(),'used_idle_stage_cores':measured_other_cores()}
                        if row['memory_available']<4*2**30 or row['disk_free']<2**30:raise RuntimeError('Resource pressure while paused')
                scene_path=Path(case['path']);assert sha(scene_path)==case['sha256'];scene=json.loads(scene_path.read_text())
                job={'out':str(destination),'record_path':f'records/{index:03d}_{method}.json',
                    'fingerprint':hashlib.sha256((sha(OUT/'protocol.json')+checksum).encode()).hexdigest(),
                    'scene':scene,'scene_sha256':case['sha256'],'mode':'single','method':method,'group':f"{scene['n_usv']}_1",
                    'controller_baseline':method,'controller_role':'private_averaged_actor_NOT_FORMAL','trained_seed':run['seed'],
                    'checkpoint':str(checkpoint),'checkpoint_sha256':checksum,'device':'cpu','alns_iterations':16,'efficacy_calibration':None}
                record=ev._run_episode(job);records.append(record)
                log.write(json.dumps({'event':'episode','run':run['name'],'index':index,'reason':record['reason'],'elapsed_s':record['elapsed_s'],'at_utc':now()})+'\n')
            ref=json.loads((OUT/run['name']/'original_final_validation.json').read_text())
            def ids(rows):return sorted((x['n_usv'],x.get('scenario_seed',x.get('scene_seed')),x.get('scenario_sha256',x.get('scene_sha256'))) for x in rows)
            # Evaluation and training-validator schemas differ; use explicit scene manifest identity below.
            assert sorted((x['n_usv'],x['scenario_seed'],x['scenario_sha256']) for x in ref['records'])==sorted(
                (json.loads(Path(c['path']).read_text())['n_usv'],json.loads(Path(c['path']).read_text())['seed'],c['sha256']) for c in p['cases'])
            result={'run':run['name'],'mode':run['mode'],'seed':run['seed'],'episodes':len(records),
                'safe':sum(x['reason']=='safe_success' for x in records),'collisions':sum(x['reason'].endswith('collision') for x in records),
                'reference_safe':ref['successes'],'reference_collisions':ref['collisions'],
                'constraint_violations':sum(x['constraint_violations'] for x in records),'checkpoint_sha256':checksum,
                'new_training_updates':0,'not_convergence_evidence':True}
            write(OUT/run['name']/'summary.json',result);results.append(result)
            log.write(json.dumps({'event':'run_finished',**result,'at_utc':now()})+'\n')
    screens={}
    for mode,criteria in p['screens'].items():
        subset=[r for r in results if r['mode']==mode]
        delta_safe=sum(r['safe']-r['reference_safe'] for r in subset);delta_collision=sum(r['collisions']-r['reference_collisions'] for r in subset)
        screens[mode]={'additional_safe':delta_safe,'additional_collisions':delta_collision,
            'pass':delta_safe>=criteria['additional_safe_total_across300_min'] and delta_collision<=criteria['additional_collisions_total_max']
                and all(r['collisions']-r['reference_collisions']<=criteria['per_seed_additional_collisions_max'] for r in subset)}
    write(OUT/'summary.json',{'runs':results,'screens':screens,'episodes':sum(r['episodes'] for r in results),
        'optimizer_updates':0,'formal_evaluation':False,'automatic_adoption':False,'plateau_claim':False,'protocol_sha256':sha(OUT/'protocol.json')})
    verify()
    write(OUT/'ARTIFACTS_SHA256.json',{p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file() and '__pycache__' not in p.parts})
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('prepare','run'));parser.add_argument('--cpu',type=int)
    args=parser.parse_args()
    try:prepare() if args.command=='prepare' else run(args.cpu)
    except BaseException:
        if (OUT/'protocol.json').exists() and not (OUT/'interrupted.json').exists():write(OUT/'interrupted.json',{'at_utc':now(),'error':traceback.format_exc()})
        raise
