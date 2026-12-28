"""Paired physical-mission comparisons; failed cases are never discarded."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from .config import MarineConfig


def _read(directory):
    directory=Path(directory)
    report=json.loads((directory/'evaluation.json').read_text())
    rows=report['episodes']
    if not rows or report['count']!=len(rows):
        raise ValueError('Evaluation is empty or incomplete')
    by_case={}
    for index,row in enumerate(rows):
        if row['scene'] in by_case:
            raise ValueError('Duplicate scenario identity')
        path=directory/f'episode-{index:05d}'
        if json.loads((path/'summary.json').read_text())!=row:
            raise ValueError('Aggregate outcome differs from the saved episode summary')
        if not np.isfinite(row['time']) or row['time']<0 or not 0<=row['completed_tasks']<=row['targets']:
            raise ValueError('Invalid physical completion or time value')
        scene=json.loads((path/'scene.json').read_text())
        cfg=MarineConfig.from_dict(json.loads((path/'config.json').read_text()))
        if scene['id']!=row['scene'] or scene['split']!=report['split']:
            raise ValueError('Scenario provenance disagrees with evaluation')
        if row['reason'] not in ('success','collision','timeout') or row['safe_success']!=(row['reason']=='success'):
            raise ValueError('Invalid mission outcome')
        by_case[row['scene']]={'row':row,'scene':scene,'contract':cfg.execution_contract()}
    return report,by_case


def compare_evaluations(left_directory,right_directory,*,resamples=4000,seed=271227):
    """Positive success difference favors left; negative time difference favors left.

    Bootstrap units are independent scenario identities, conditional on the two
    fixed policies. This is not a multiple-training-seed confidence interval.
    Physical initial conditions and execution semantics must match exactly.
    """
    if type(resamples) is not int or resamples<1:
        raise ValueError('A positive bootstrap count is required')
    left,a=_read(left_directory);right,b=_read(right_directory)
    if set(a)!=set(b) or left['split']!=right['split']:
        raise ValueError('Compare the same complete set of scenario identities')
    ids=list(a)
    for key in ids:
        if a[key]['scene']!=b[key]['scene'] or a[key]['contract']!=b[key]['contract']:
            raise ValueError('A paired scenario has different physical conditions or task semantics')
    l=[a[key]['row'] for key in ids];r=[b[key]['row'] for key in ids]
    rng=np.random.default_rng(seed)
    indices=rng.integers(0,len(ids),size=(resamples,len(ids)))
    def difference(values):
        values=np.asarray(values,dtype=float)
        return {'mean':float(values.mean()),'ci95':np.quantile(values[indices].mean(1),[.025,.975]).tolist()}
    result={'schema':'marine-paired-comparison-v1','left':str(left_directory),'right':str(right_directory),
            'split':left['split'],'paired_scenarios':len(ids),'scenario_ids':ids,
            'uncertainty_scope':'scenario variation conditional on fixed policies; not independent training seeds',
            'bootstrap_resamples':resamples,'all_failures_retained':True,
            'safe_success_difference':difference([x['safe_success']-y['safe_success'] for x,y in zip(l,r)]),
            'collision_difference':difference([int(x['reason']=='collision')-int(y['reason']=='collision') for x,y in zip(l,r)]),
            'completion_fraction_difference':difference([x['completed_tasks']/x['targets']-y['completed_tasks']/y['targets'] for x,y in zip(l,r)])}
    common=[(x,y) for x,y in zip(l,r) if x['safe_success'] and y['safe_success']]
    result['common_safe_scenarios']=len(common)
    result['mean_time_difference_common_safe']=float(np.mean([x['time']-y['time'] for x,y in common])) if common else None
    result['individual_success_times']={'left':left['success_time_mean'],'right':right['success_time_mean']}
    groups={}
    for x,y in zip(l,r):
        key=f"{x['vessels']}/{x['targets']}"
        row=groups.setdefault(key,{'scenarios':0,'left_safe':0,'right_safe':0,'left_collision':0,'right_collision':0})
        row['scenarios']+=1;row['left_safe']+=int(x['safe_success']);row['right_safe']+=int(y['safe_success'])
        row['left_collision']+=int(x['reason']=='collision');row['right_collision']+=int(y['reason']=='collision')
    result['by_size']=groups
    return result
