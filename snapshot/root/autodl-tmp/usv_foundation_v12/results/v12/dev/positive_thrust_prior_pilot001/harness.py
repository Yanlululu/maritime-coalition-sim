"""Prospective pure-SAC RL pilot: initial mean thrust only, no teacher or reward change."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,os,shutil,signal,sys,threading,time,traceback
ROOT=Path('/root/autodl-tmp/usv_foundation_v12')
OUT=ROOT/'results/v12/dev/positive_thrust_prior_pilot001'
MAIN=ROOT/'results/v12/main_training_attempt002/sac_seed_41'
PROBE=ROOT/'results/v12/dev/initial_thrust_exposure001'
STEPS=list(range(20000,200001,20000))
def now():return datetime.now(timezone.utc).isoformat()
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
def resources():return {'available_RAM_bytes':int(Path('/sys/fs/cgroup/memory.max').read_text())-int(Path('/sys/fs/cgroup/memory.current').read_text()),'free_disk_bytes':shutil.disk_usage(OUT).free}
def usage():return int(dict(x.split() for x in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())['usage_usec'])/1e6
def prepare():
    assert {p.name for p in OUT.iterdir()}=={'harness.py'}
    probe=json.loads((PROBE/'summary.json').read_text());assert probe['exposure_screen_met']['positive_250N']
    config=json.loads((MAIN/'config.json').read_text())
    assert config['trim_action']==-1/3 and config['imitation_steps']==config['imitation_updates']==0
    assert config['policy_mode']=='sac' and config['seed']==41 and config['curriculum_steps']==80000
    for key in ('baseline','observation_schema','foundation_version','training_source_sha256','library_evidence'):config.pop(key,None)
    config.update(trim_action=0.,steps=200000,experiment_role='pilot',early_stop_plateau=False,
        threads=1,workers=2,worlds=2,validation_workers=2,validation_every=20000,checkpoint_every=20000,log_every=1000,
        train_library=str(ROOT/'data/benchmarks_v12/train'),dev_library=str(ROOT/'data/benchmarks_v12/dev'))
    code=OUT/'code';code.mkdir();files={}
    for folder in ('env','control','scheduling','data'):
        (code/folder).mkdir()
        for path in sorted((ROOT/folder).glob('*.py')):
            rel=path.relative_to(ROOT);shutil.copyfile(path,code/rel);files['code/'+rel.as_posix()]=sha(path)
    write(OUT/'requested_config.json',config);files['requested_config.json']=sha(OUT/'requested_config.json')
    reference=OUT/'reference';reference.mkdir()
    shutil.copyfile(MAIN/'initial_validation.json',reference/'initial_validation.json')
    rows={r['step']:r for r in (json.loads(x) for x in (MAIN/'validation.jsonl').read_text().splitlines())}
    for step in STEPS:write(reference/f'validation_{step:06d}.json',rows[step])
    files.update({p.relative_to(OUT).as_posix():sha(p) for p in reference.glob('*.json')})
    write(OUT/'protocol.json',{'schema':'usv-pure-positive-thrust-prior-pilot-v1','created_at_utc':now(),
        'harness_sha256':sha(__file__),'files':files,'seed':41,'from_scratch':True,'checkpoint_loaded':False,
        'BC_updates':0,'World_steps':200000,'RL_updates':98001,'probe_summary_sha256':sha(PROBE/'summary.json'),
        'scientific_change':'Initial Decision mean bias: normalized0 maps to250N per twin thruster instead of normalized-1/3 mapping to0N; it remains fully trainable',
        'unchanged':['original common reward','full512 MOE and Actor/twin critics','all67 pure physical features','frozen train scenes and natural deadlines','80k target-agility curriculum','SAC rates,entropy,batch256,replay200k and update ratio','no BC or teacher data'],
        'comparison':'Prespecified historical seed41 main run at matching20000-step points; current source also contains inference-compatible fusion/external-context and observer extensions. This is not a newly rerun paired control.',
        'validation_steps':STEPS,'screen':{'steps':[180000,200000],'safe_min_per100':10,'collision_max_per100':20,
            'safe_scene_seeds_min':3,'additional_safe_vs_main_min':5,'additional_collisions_vs_main_max':3},
        'manifests':{s:sha(ROOT/f'data/benchmarks_v12/{s}/manifest.json') for s in ('train','dev')},
        'formal_release_eligible':False,'automatic_extension':False,'automatic_adoption':False,'total_target_quota_cores':18,'affinity_cores':1,
        'resource_note':'One hard-affinity core and one learner thread; the two physical/validation workers share this same core. Resource setting differs from the historical reference; no bit-identical trajectory comparison is claimed.'})
    print(json.dumps({'prepared':True,'protocol_sha256':sha(OUT/'protocol.json'),'World_steps':0,'optimizer_updates':0}))
def verify():
    protocol=json.loads((OUT/'protocol.json').read_text());assert sha(__file__)==protocol['harness_sha256']
    for name,digest in protocol['files'].items():assert sha(OUT/name)==digest,name
    for split,digest in protocol['manifests'].items():assert sha(ROOT/f'data/benchmarks_v12/{split}/manifest.json')==digest
    return protocol
def observer(event,sac,settings,step,run,measured):
    if event!='boundary':return
    while True:
        a,t=usage(),time.monotonic();time.sleep(1)
        row={**resources(),'at_utc':now(),'step':step,'other_idle_stage_cores':(usage()-a)/(time.monotonic()-t)}
        if row['available_RAM_bytes']<4*2**30 or row['free_disk_bytes']<2**30:raise RuntimeError('Own pilot stopped for RAM/disk pressure')
        with (OUT/'resources.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
        if row['other_idle_stage_cores']+1<=18:return
        time.sleep(15)
def run(cpus):
    verify();assert len(set(cpus))==1 and set(cpus)<=os.sched_getaffinity(0)
    os.sched_setaffinity(0,set(cpus));os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    observer('boundary',None,None,0,None,None)
    sys.path.insert(0,str(OUT/'code'));from control.train import train
    write(OUT/'launch_receipt.json',{'at_utc':now(),'pid':os.getpid(),'pgid':os.getpgrp(),'cpus':cpus,
        'protocol_sha256':sha(OUT/'protocol.json'),'from_scratch':True,'checkpoint_loaded':False,'BC_updates':0})
    stop=threading.Event()
    def watch():
        bad=0
        while not stop.wait(30):
            r=resources();bad=bad+1 if r['available_RAM_bytes']<4*2**30 or r['free_disk_bytes']<2**30 else 0
            if bad>=2:os.kill(os.getpid(),signal.SIGINT);return
    thread=threading.Thread(target=watch,daemon=True);thread.start()
    try:train(json.loads((OUT/'requested_config.json').read_text()),OUT/'run',observer=observer)
    except BaseException:write(OUT/'interrupted.json',{'at_utc':now(),'error':traceback.format_exc(),'automatic_resume':False});raise
    finally:stop.set();thread.join(timeout=1)
    verify();compare()
def compare():
    protocol=verify();summary=json.loads((OUT/'run/summary.json').read_text())
    assert summary['step']==200000 and summary['SAC_updates']==98001 and summary['bc_updates']==summary['bc_env_steps']==0
    measured={r['step']:r for r in (json.loads(x) for x in (OUT/'run/validation.jsonl').read_text().splitlines())}
    points=[]
    for step in STEPS:
        candidate=measured[step];reference=json.loads((OUT/f'reference/validation_{step:06d}.json').read_text())
        identity=lambda r:(r['n_usv'],r['scenario_seed'],r['scenario_sha256'])
        assert sorted(map(identity,candidate['records']))==sorted(map(identity,reference['records']))
        seeds=len({r['scenario_seed'] for r in candidate['records'] if r['reason']=='safe_success'})
        passed=candidate['successes']>=10 and candidate['collisions']<=20 and seeds>=3 and candidate['successes']>=reference['successes']+5 and candidate['collisions']<=reference['collisions']+3
        points.append({'step':step,'pilot_safe':candidate['successes'],'pilot_collisions':candidate['collisions'],
            'reference_safe':reference['successes'],'reference_collisions':reference['collisions'],'safe_scene_seeds':seeds,'screen_passed':passed})
    write(OUT/'comparison.json',{'at_utc':now(),'protocol_sha256':sha(OUT/'protocol.json'),'points':points,
        'diagnostic_screen_met':all(p['screen_passed'] for p in points[-2:]),'initial_bias_still_trainable':True,
        'formal_release_eligible':False,'main_change_adopted':False,'automatic_extension':False})
    print((OUT/'comparison.json').read_text())
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','run','compare']);parser.add_argument('--cpus',type=int,nargs=1)
    args=parser.parse_args();{'prepare':prepare,'run':lambda:run(args.cpus),'compare':compare}[args.command]()
