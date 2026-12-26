"""Declared speed/role-gain diagnostic, without choosing or changing test scenes."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from data.records import atomic_json,file_sha256
from .evidence import new_run
from .experiments import run_matrix


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--library',type=Path,default=Path('data/benchmarks_v12/dev'))
    p.add_argument('--count',type=int,default=6);p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    variants=[{'boids_max_speed':speed,'boids_phase_gain':gain} for speed in (2.2,3.2) for gain in (0.,.2,.55)]
    new_run(a.out,{'experiment':'rule-speed-phase-factorial-development-v1',
        'variants':variants,'count_per_group':a.count,'groups':['3_1','4_1','5_1','6_1','6_3','9_4'],
        'library_sha256':file_sha256(a.library/'manifest.json'),'method':'Boids only; not ARBoids or SAC',
        'formal_evaluation':False,'interpretation':'factorial diagnosis, no performance-band selection or automatic adoption'})
    results=[]
    for index,variant in enumerate(variants):
        result=run_matrix(a.library,Path('.'),a.out/f'variant-{index}',count=a.count,methods=('Boids',),
                          workers=a.workers,rule_overrides=variant)
        results.append({'variant':variant,'source_sha256':result['source_sha256'],'summary':result['summary'],
                        'completed':result['completed'],'complete':result['complete']})
    atomic_json(a.out/'sensitivity.json',{'variants':results,'complete':all(r['complete'] for r in results),
        'automatic_adoption':False,'scope':'frozen dev initial states, new common deadline protocol, declared rule overrides'})

if __name__=='__main__':main()
