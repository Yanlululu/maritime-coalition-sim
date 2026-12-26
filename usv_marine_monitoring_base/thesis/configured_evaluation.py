"""Complete physical evaluation of learned configuration search.

Train/dev only by default: this command diagnoses the implemented research
pipeline and does not turn development tuning into formal thesis evidence.
All compared configurations use the same feedback weights, profile and guard.
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
import multiprocessing as mp
from pathlib import Path
from data.records import atomic_json,file_sha256
from env.scenarios import benchmark_scenes
from .evidence import new_run,source_receipt
from .protocol import adapt_scene
from .profiles import apply_profile


def _worker(job):
    import torch
    from env.world import World
    from .controllers import ProfiledFusionController
    from .cost_model import CostSurrogate
    from .search import OptimizingController,SearchSettings
    from .diagnostics import trace_episode
    from .scheduling import DistanceDispatcher
    torch.set_num_threads(1)
    if source_receipt()['source_sha256']!=job['source_sha256']:
        raise ValueError('Source changed after declaration')
    for key in ('checkpoint','cost_model'):
        if file_sha256(job[key])!=job[key+'_sha256']:
            raise ValueError('Changed model bytes')
    method=job['method']
    base=ProfiledFusionController(job['checkpoint'],baseline=(method if method in ('ARBoids','ArrivalCost+Fusion') else 'ARBoids'))
    controller=base
    if method not in ('ARBoids','ArrivalCost+Fusion'):
        controller=OptimizingController(base,CostSurrogate(job['cost_model']),
            SearchSettings(**job['search_settings'],mode=method),seed=job['seed'],screen_count=job['screen_count'])
    result=trace_episode(World(job['scene']),controller,DistanceDispatcher(),job['out'],
        definition={'experiment_id':job['id'],'method_label':method,'cost_model_sha256':job['cost_model_sha256'],
            'search_settings':job['search_settings'],'source_entry':job['source_entry'],
            'real_future_labels_used_online':False,'screening_target_model':'current_observation_constant_velocity'})
    return {'id':job['id'],'method':method,'group':job['group'],'scene_seed':job['scene']['seed'],'result':result}


def run(library,checkpoint,cost_model,out,*,count=6,groups=('3_1','4_1','5_1','6_1','6_3','9_4'),
        methods=('ArrivalCost+Fusion','independent','correlated_roles','correlated_members'),
        profile='task-guidance-v3',population=48,iterations=4,screen_count=3,workers=4,seed=41):
    from .search import SearchSettings
    settings={'population':population,'iterations':iterations,'top_k':6}
    SearchSettings(**settings)
    if not 1<=count<=100 or not 1<=workers<=8:
        raise ValueError('Positive bounded case/worker counts required')
    allowed={'ARBoids','ArrivalCost+Fusion','independent','correlated_roles','correlated_members'}
    if not set(methods)<=allowed or len(set(methods))!=len(methods):raise ValueError('Unknown/duplicate method')
    library,checkpoint,cost_model,out=map(Path,(library,checkpoint,cost_model,out))
    source_manifest=json.loads((library/'manifest.json').read_text())
    if source_manifest['split']!='dev':raise ValueError('This implementation diagnostic is development-only')
    jobs=[];counts=Counter()
    for entry,source in benchmark_scenes(library,groups):
        group=f"{source['n_usv']}_{source['n_targets']}"
        if counts[group]>=count:continue
        counts[group]+=1
        scene=apply_profile(adapt_scene(source,batch_deadline_s=(source['config']['horizon'] if source['n_targets']==1 else 240.)),profile)
        for method in methods:
            index=len(jobs)
            jobs.append({'id':index,'group':group,'scene':scene,'source_entry':entry,'method':method,
                'checkpoint':str(checkpoint.resolve()),'checkpoint_sha256':file_sha256(checkpoint),
                'cost_model':str(cost_model.resolve()),'cost_model_sha256':file_sha256(cost_model),
                'search_settings':settings,'screen_count':screen_count,'seed':seed,
                'out':str(out.resolve()/f'episode-{index:05d}')})
    if any(counts[g]!=count for g in groups):raise ValueError('Missing requested source scenes')
    manifest=new_run(out,{'experiment':'configured-closed-loop-development-v1','formal_evaluation':False,
        'population_selection':'first N source-dev cases fixed before outcomes','jobs':jobs,
        'groups':list(groups),'count_per_group':count,'workers':workers,
        'source_library_sha256':file_sha256(library/'manifest.json'),
        'online_label_oracle':False,'wall_clock_latency_includes_search_and_safety_screen':True})
    for job in jobs:job['source_sha256']=manifest['source_sha256']
    results=[];errors=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
        pending={pool.submit(_worker,j):j['id'] for j in jobs}
        for future in as_completed(pending):
            try:
                row=future.result();results.append(row)
                print(json.dumps({'completed':row['id'],'method':row['method'],'reason':row['result']['reason']}),flush=True)
            except Exception as e:errors.append({'id':pending[future],'type':type(e).__name__,'message':str(e)})
    bucket=defaultdict(list)
    for row in results:bucket[(row['method'],row['group'])].append(row['result'])
    summary=[]
    for (method,group),rows in sorted(bucket.items()):
        times=[r['elapsed_s'] for r in rows if r['safe_success']]
        summary.append({'method':method,'group':group,'episodes':len(rows),'safe_successes':len(times),
            'mean_success_time_s':sum(times)/len(times) if times else None,
            'reasons':dict(Counter(r['reason'] for r in rows)),
            'constraint_violations':sum(len(r['constraint_violations']) for r in rows),
            'configuration_decisions':sum(r['configuration_decisions'] for r in rows)})
    by_case={(r['method'],r['group'],r['scene_seed']):r for r in results}
    paired=[]
    if 'ArrivalCost+Fusion' in methods:
        for method in methods:
            if method=='ArrivalCost+Fusion':continue
            pairs=[]
            for row in results:
                if row['method']!=method:continue
                reference=by_case.get(('ArrivalCost+Fusion',row['group'],row['scene_seed']))
                if reference and row['result']['safe_success'] and reference['result']['safe_success']:
                    pairs.append({'group':row['group'],'scene_seed':row['scene_seed'],
                        'reference_s':reference['result']['elapsed_s'],'method_s':row['result']['elapsed_s']})
            paired.append({'method':method,'reference':'ArrivalCost+Fusion','common_safe_count':len(pairs),'pairs':pairs})
    report={'schema':'configured-closed-loop-report-v1','complete':len(results)==len(jobs) and not errors,
        'planned':len(jobs),'executed':len(results),'errors':errors,'summary':summary,'paired_successes':paired,
        'episodes':sorted(results,key=lambda r:r['id']),'formal_evaluation':False}
    atomic_json(out/'evaluation.json',report)
    if errors:raise RuntimeError('Execution errors retained in evaluation.json')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--library',type=Path,default=Path('data/benchmarks_v12/dev'))
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--cost-model',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--count',type=int,default=6)
    p.add_argument('--groups',nargs='+',default=['3_1','4_1','5_1','6_1','6_3','9_4'])
    p.add_argument('--methods',nargs='+',default=['ArrivalCost+Fusion','independent','correlated_roles','correlated_members'])
    p.add_argument('--population',type=int,default=48);p.add_argument('--iterations',type=int,default=4)
    p.add_argument('--screen-count',type=int,default=3);p.add_argument('--workers',type=int,default=4);p.add_argument('--seed',type=int,default=41)
    a=p.parse_args();r=run(a.library,a.checkpoint,a.cost_model,a.out,count=a.count,groups=a.groups,
        methods=a.methods,population=a.population,iterations=a.iterations,screen_count=a.screen_count,workers=a.workers,seed=a.seed)
    print(json.dumps({'complete':r['complete'],'executed':r['executed']}))

if __name__=='__main__':main()
