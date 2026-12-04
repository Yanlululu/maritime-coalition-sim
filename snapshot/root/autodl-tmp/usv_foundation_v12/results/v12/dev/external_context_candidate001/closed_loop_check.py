"""Actual train-scene integration check, without learning or score selection."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, copy, hashlib, json, os, shutil, sys, traceback
ROOT=Path('/root/autodl-tmp/usv_foundation_v12')
BASE=ROOT/'results/v12/dev/external_context_candidate001'
OUT=ROOT/'results/v12/dev/external_context_closed_loop001'
CODE=BASE/'code'
PARENT=ROOT/'results/v12/dev/fusion_actor_lr_stability_diagnostic001/parent/source_final400k.pt'
PARENT_SHA='539907c9186ae826260dd41e8df00ef9a0c285f0800ab7100fd543e96f77eebe'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def main(cpu):
    OUT.mkdir(exist_ok=False)
    os.sched_setaffinity(0,{cpu})
    os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    source=json.loads((CODE/'CHANGE.json').read_text())['after']
    assert all(sha(CODE/k)==v for k,v in source.items()) and sha(PARENT)==PARENT_SHA
    evaluator=OUT/'evaluator';evaluator.mkdir();shutil.copyfile(ROOT/'evaluate_foundation.py',evaluator/'evaluate_foundation.py')
    protocol={'schema':'usv-external-context-closed-loop-check-v1','created_at_utc':datetime.now(timezone.utc).isoformat(),
        'harness_sha256':sha(__file__),'source_sha256':source,'parent_sha256':PARENT_SHA,
        'evaluator_sha256':sha(evaluator/'evaluate_foundation.py'),'physics_and_reward_changed':False,
        'cases':[{'group':g,'index':0,'sha256':sha(ROOT/f'data/benchmarks_v12/train/{g}/000.json')}
                 for g in ('3_1','4_1','5_1','6_1','6_3','9_4')],
        'collector_World_steps':2048,'optimizer_updates':0,'performance_screen':None,
        'purpose':'complete physical episodes plus real mixed collector, not a performance or convergence test',
        'checkpoint_semantics':'legacy full actor with zero columns for external context; not newly trained'}
    write(OUT/'protocol.json',protocol)
    sys.path[:0]=[str(CODE),str(evaluator)]
    import numpy as np,torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    from control.sac import LowerPolicy
    from control.observations import FUSION_SCHEMA
    from control.controller import FusionController
    from scheduling.execution import ensure_fleet_execution_controller
    from control.collectors import ProcessCollector
    from control.train import Replay,add_collected_transition
    import evaluate_foundation as ev
    parent=torch.load(PARENT,map_location='cpu',weights_only=True)
    actor=LowerPolicy(**{**parent['training']['actor_config'],'observation_schema':FUSION_SCHEMA})
    state=copy.deepcopy(parent['training']['actor'])
    for key,value in list(state.items()):
        if key.endswith('observation.context.weight'):
            assert value.shape[1]==10
            state[key]=torch.cat([value,torch.zeros((value.shape[0],8),dtype=value.dtype)],dim=1)
    actor.load_state_dict(state);actor.eval()
    checkpoint=OUT/'private_zero_expanded_actor.pt'
    torch.save({'format':'usv-private-external-context-check-v1','actor':actor.state_dict(),
        'actor_config':actor.distribution_config(),'parent_sha256':PARENT_SHA,'optimizer_updates':0},checkpoint)
    controller=ensure_fleet_execution_controller(FusionController(baseline='ARBoids',actor=actor,training=True,seed=73))
    ev._CONTROLLERS[(str(checkpoint),'ARBoids',73,'cpu')]=(controller,copy.deepcopy(controller.save_state()))
    records=[]
    with (OUT/'progress.jsonl').open('x',buffering=1) as log:
        for case in protocol['cases']:
            group=case['group'];scene=json.loads((ROOT/f'data/benchmarks_v12/train/{group}/000.json').read_text())
            mode='single' if scene['n_targets']==1 else 'multi';method='ARBoids' if mode=='single' else 'NearestDistance'
            job={'out':str(OUT/'physical_episodes'),'record_path':f'records/{group}.json','fingerprint':sha(OUT/'protocol.json'),
                'scene':scene,'scene_sha256':case['sha256'],'mode':mode,'method':method,'group':group,
                'controller_baseline':'ARBoids','controller_role':'private_interface_check','trained_seed':73,
                'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),'device':'cpu','alns_iterations':16,'efficacy_calibration':None}
            row=ev._run_episode(job);records.append(row)
            log.write(json.dumps({'event':'physical_episode','group':group,'reason':row['reason'],'elapsed_s':row['elapsed_s'],
                                  'constraint_violations':row['constraint_violations']})+'\n')
        settings=copy.deepcopy(parent['config'])
        settings.update(observation_schema=FUSION_SCHEMA,mission_training=True,workers=2,worlds=2,threads=1,
            warmup=0,agility_start=1.,agility_end=1.,agility_jitter=0.,train_library=str(ROOT/'data/benchmarks_v12/train'),
            mission_training_schedulers=['Fixed3Parallel','NearestDistance'])
        rng=np.random.default_rng(122031);torch.manual_seed(122031)
        replay=Replay(20000,77);steps=rows=active_rows=idle_rows=options=0;strata={};terminals=[];chunks=[]
        with ProcessCollector(settings,rng,actor,0) as collector:
            while steps<2048:
                batch=collector.batch(steps,2048-steps)
                for tr in batch:
                    assert np.isfinite(tr['state']).all() and np.isfinite(tr['successor']).all() and np.isfinite(tr['rewards']).all()
                    assert tr['state'].shape[1]==77 and tr['successor'].shape[1]==77
                    active=tr['replay_mask'];idle=~active
                    assert np.array_equal(tr['policy_action'][active],tr['executed_action'][active])
                    inserted=add_collected_transition(replay,tr);assert inserted==int(active.sum())
                    steps+=1;rows+=len(active);active_rows+=inserted;idle_rows+=int(idle.sum())
                    options+=int((tr['policy_terminal'] & active).sum())
                    key=tr['record']['training_stratum'];strata[key]=strata.get(key,0)+1
                    chunks.append({k:tr[k] for k in ('state','joint','rewards','successor','terminal','replay_mask','policy_terminal','executed_action','action_time_assignments')})
                    if tr['terminal']:
                        assert tr['record']['constraint_violations']==0
                        terminals.append(tr['record']);log.write(json.dumps(tr['record'],allow_nan=False)+'\n')
                if steps%256==0:
                    torch.save(chunks,OUT/f'actual_transitions_{steps:06d}.pt');chunks=[]
                    log.write(json.dumps({'event':'collector_progress','World_steps':steps,'active_replay_rows':active_rows,'idle_excluded_rows':idle_rows})+'\n')
            unfinished=collector.unfinished_records(steps)
        if chunks:torch.save(chunks,OUT/f'actual_transitions_{steps:06d}.pt')
        assert steps==2048 and strata=={'single':1024,'multi':1024}
        write(OUT/'collector_summary.json',{'World_steps':steps,'all_vessel_rows':rows,'active_replay_rows':active_rows,
            'idle_excluded_rows':idle_rows,'option_terminal_rows':options,'strata':strata,'terminals':terminals,
            'unfinished_at_explicit_check_budget':unfinished,'optimizer_updates':0})
    assert all(sha(CODE/k)==v for k,v in source.items()) and sha(PARENT)==PARENT_SHA
    write(OUT/'summary.json',{'interface_checks_passed':True,'complete_train_scene_episodes':len(records),
        'episode_outcomes':[{'group':c['group'],'reason':r['reason'],'elapsed_s':r['elapsed_s']} for c,r in zip(protocol['cases'],records)],
        'collector_World_steps':steps,'collector_strata':strata,'idle_excluded_rows':idle_rows,
        'optimizer_updates':0,'performance_or_convergence_claim':False,'protocol_sha256':sha(OUT/'protocol.json')})
    write(OUT/'ARTIFACTS_SHA256.json',{p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file() and '__pycache__' not in p.parts})
    print(json.dumps({'interface_checks_passed':True,'summary_sha256':sha(OUT/'summary.json')}))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--cpu',type=int,required=True);args=parser.parse_args()
    try:main(args.cpu)
    except BaseException:
        if OUT.exists() and not (OUT/'interrupted.json').exists():write(OUT/'interrupted.json',{'error':traceback.format_exc()})
        raise
