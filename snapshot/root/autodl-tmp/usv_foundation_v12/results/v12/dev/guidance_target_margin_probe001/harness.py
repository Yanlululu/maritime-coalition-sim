"""Prospective paired control-parameter probe; no environment difficulty change."""
from pathlib import Path
from datetime import datetime,timezone
from collections import Counter
import argparse,copy,hashlib,json,os,shutil,sys,time
ROOT=Path('/root/autodl-tmp/usv_foundation_v12')
OUT=ROOT/'results/v12/dev/guidance_target_margin_probe001'
MODEL=ROOT/'results/v12/main_training_attempt003/fusion_seed_41/averaged_checkpoints/average_000100000.pt'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def write(path,data):
    with Path(path).open('x') as f:json.dump(data,f,indent=2,allow_nan=False);f.write('\n')
def prepare():
    assert set(p.name for p in OUT.iterdir())=={'harness.py'}
    cases=[]
    for group in ('3_1','4_1','5_1','6_1','6_3','9_4'):
        for index in range(3):
            path=ROOT/f'data/benchmarks_v12/dev/{group}/{index:03d}.json'
            scene=json.loads(path.read_text())
            cases.append({'relative':f'{group}/{index:03d}.json','sha256':sha(path),
                'group':group,'difficulty':scene['design']['difficulty']})
    files={str(p.relative_to(ROOT)):sha(p) for folder in ('env','control','scheduling','data')
        for p in sorted((ROOT/folder).glob('*.py'))}
    files['evaluate_foundation.py']=sha(ROOT/'evaluate_foundation.py')
    write(OUT/'protocol.json',{'schema':'usv-guidance-target-margin-probe-v1','created_at_utc':now(),
        'harness_sha256':sha(__file__),'files':files,'checkpoint':str(MODEL),'checkpoint_sha256':sha(MODEL),
        'cases':cases,'arms':{'original_margin3':3.,'earlier_margin8':8.},'controller_methods':['Boids','ARBoids'],
        'multitarget_scheduler':'Fixed3Parallel','episodes':72,'optimizer_updates':0,
        'scientific_change':'Only the existing instantaneous geometric Boids target-repulsion onset: r_safe+3m -> r_safe+8m. No forecast or target-internal state is supplied.',
        'unchanged':['frozen source scene bytes','Fossen dynamics/thruster limits','target motion','initial state','natural deadline','hold and collision definitions','reactive safety horizon0.5s','full learned Actor weights','all other control parameters'],
        'interpretation':'Inference transfer of one early frozen fusion Actor plus a rule-only pair. Does not establish trained-policy benefit, final convergence, or formal evaluation performance.',
        'screen_per_controller':{'target_collision_fraction_reduction_min':.25,'total_collisions_must_not_increase':True,
            'single_safe_loss_max':1,'multi_confirmed_targets_must_not_decrease':True,'constraint_violations':0},
        'automatic_adoption':False,'formal_evaluation':False,
        'CPU_affinity':[193],'quota_target':18,'available_RAM_min_GiB':4,'free_disk_min_GiB':1})
    print(json.dumps({'prepared':True,'protocol_sha256':sha(OUT/'protocol.json'),'World_steps':0}))
def verify():
    p=json.loads((OUT/'protocol.json').read_text());assert sha(__file__)==p['harness_sha256']
    for name,digest in p['files'].items():assert sha(ROOT/name)==digest,name
    assert sha(MODEL)==p['checkpoint_sha256']
    for c in p['cases']:assert sha(ROOT/'data/benchmarks_v12/dev'/c['relative'])==c['sha256']
    return p
def usage():return int(dict(x.split() for x in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())['usage_usec'])/1e6
def guard():
    while True:
        a,t=usage(),time.monotonic();time.sleep(1);used=(usage()-a)/(time.monotonic()-t)
        memory=int(Path('/sys/fs/cgroup/memory.max').read_text())-int(Path('/sys/fs/cgroup/memory.current').read_text())
        disk=shutil.disk_usage(OUT).free
        if memory<4*2**30 or disk<2**30:raise RuntimeError('Own diagnostic stopped for RAM/disk headroom')
        if used+1<=18:return
        with (OUT/'resource_waits.jsonl').open('a') as f:f.write(json.dumps({'at_utc':now(),'aggregate_cores':used})+'\n')
        time.sleep(15)
def run():
    p=verify();os.sched_setaffinity(0,{193})
    os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    sys.path.insert(0,str(ROOT));from evaluate_foundation import _worker_init,_run_episode
    _worker_init();write(OUT/'launch_receipt.json',{'at_utc':now(),'pid':os.getpid(),'pgid':os.getpgrp(),
        'cpus':[193],'protocol_sha256':sha(OUT/'protocol.json')})
    records=[]
    for case in p['cases']:
        source=json.loads((ROOT/'data/benchmarks_v12/dev'/case['relative']).read_text())
        for controller in p['controller_methods']:
            for arm,margin in p['arms'].items():
                guard();scene=copy.deepcopy(source);scene.setdefault('config',{})['boids_target_margin']=margin
                # Bind the explicit controller-config variant, rather than
                # mislabeling its full JSON as byte-identical to the source.
                digest=hashlib.sha256(json.dumps(scene,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
                single=scene['n_targets']==1;directory=OUT/arm/controller;directory.mkdir(parents=True,exist_ok=True)
                index=len(records)
                job={'out':str(directory),'record_path':f'records/{index:03d}.json',
                    'fingerprint':sha(OUT/'protocol.json'),'scene':scene,'scene_sha256':digest,
                    'mode':'single' if single else 'multi','method':controller if single else 'Fixed3Parallel',
                    'group':case['group'],'controller_baseline':controller,
                    'controller_role':'development_geometric_repulsion_parameter_probe','trained_seed':41,
                    'checkpoint':None if controller=='Boids' else str(MODEL),
                    'checkpoint_sha256':None if controller=='Boids' else p['checkpoint_sha256'],
                    'device':'cpu','alns_iterations':16,'efficacy_calibration':None}
                result=_run_episode(job)
                row={k:result[k] for k in ('reason','elapsed_s','confirmed_count','control_calls','physics_steps','constraint_violations')}
                row.update(arm=arm,controller=controller,group=case['group'],scene=case['relative'],
                    source_scene_sha256=case['sha256'],effective_control_variant_sha256=digest,
                    record_path=str((directory/job['record_path']).relative_to(OUT)))
                records.append(row)
                with (OUT/'episodes.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    assert len(records)==p['episodes'];summaries={}
    for controller in p['controller_methods']:
        arms={}
        for arm in p['arms']:
            rows=[r for r in records if r['arm']==arm and r['controller']==controller]
            arms[arm]={'terminal_counts':dict(Counter(r['reason'] for r in rows)),
                'collisions':sum(r['reason'].endswith('collision') for r in rows),
                'target_collisions':sum(r['reason']=='target_collision' for r in rows),
                'single_safe':sum(r['group'].endswith('_1') and r['reason']=='safe_success' for r in rows),
                'multi_safe':sum(not r['group'].endswith('_1') and r['reason']=='safe_success' for r in rows),
                'multi_confirmed_targets':sum(r['confirmed_count'] for r in rows if not r['group'].endswith('_1')),
                'constraint_violations':sum(r['constraint_violations'] for r in rows)}
        a,b=arms.values()
        passed=(a['target_collisions']>0 and b['target_collisions']<=.75*a['target_collisions'] and
            b['collisions']<=a['collisions'] and b['single_safe']>=a['single_safe']-1 and
            b['multi_confirmed_targets']>=a['multi_confirmed_targets'] and b['constraint_violations']==0)
        summaries[controller]={'arms':arms,'development_screen_passed':passed}
    verify();write(OUT/'summary.json',{'at_utc':now(),'protocol_sha256':sha(OUT/'protocol.json'),
        'episodes':len(records),'summaries':summaries,'World_steps':sum(r['control_calls'] for r in records),
        'physics_steps':sum(r['physics_steps'] for r in records),'optimizer_updates':0,'automatic_adoption':False,
        'formal_evaluation':False,'raw_records_sha256':sha(OUT/'episodes.jsonl')})
    print(json.dumps({'summary_sha256':sha(OUT/'summary.json'),'summaries':summaries}))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','run']);args=parser.parse_args()
    {'prepare':prepare,'run':run}[args.command]()
