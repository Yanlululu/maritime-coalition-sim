"""Diagnostic intervention on a learned native Adapter, not a new controller.

Every probe keeps the trained Decision tensors, native observations, physics,
seeds and success definition fixed. Fixed lambda=1 is NOT the separately
trained SAC baseline. No intervention is used during training or hidden in the
reported native ARBoids result.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from core.inference import load_policy
from core.training import evaluate, json_dump
from learning_check import paired_comparison, digest


class FixedMix:
    def __init__(self, policy, weight):
        if not np.isfinite(weight) or not 0 <= weight <= 1:
            raise ValueError('Weight must be finite and in [0,1]')
        self.policy, self.weight = policy, float(weight)

    def choose_action(self, state, deterministic=False):
        action = self.policy.choose_action(state, deterministic=deterministic).copy()
        if action.shape[1] != 3:
            raise ValueError('This intervention requires the adaptive native three-component action')
        action[:, 2] = self.weight
        return action


def run(checkpoint, output, *, seed_start=94000000, count=100, threads=1, device='cpu'):
    output=Path(output)
    if output.exists(): raise FileExistsError('Use a new output directory')
    if min(count,threads)<1 or seed_start<0: raise ValueError('Invalid evaluation arguments')
    torch.set_num_threads(threads)
    policy,config,steps=load_policy(checkpoint,device=device)
    if not config['agent']['adaptive']: raise ValueError('Require a native ARBoids checkpoint')
    seeds=list(range(seed_start,seed_start+count))
    output.mkdir(parents=True)
    json_dump({'checkpoint_sha256':digest(Path(checkpoint)),'actual_training_step':steps,
               'scene_seeds':seeds,'fixed_weights':[0.,.25,.5,.75,1.],
               'training_changed':False,'separately_trained_sac':False,
               'purpose':'diagnose reliance on the native rule branch; not select a replacement policy'},
               output/'protocol.json')
    native=evaluate(policy,config,seeds)
    json_dump(native,output/'native.json')
    reference=evaluate(None,config,seeds,method='Boids')
    json_dump(reference,output/'boids.json')
    summaries={}
    for weight in (0.,.25,.5,.75,1.):
        result=evaluate(FixedMix(policy,weight),config,seeds)
        result['diagnostic_fixed_weight']=weight
        json_dump(result,output/f'lambda-{weight:.2f}.json')
        summaries[str(weight)]={'success_rate':result['success_rate'],
                                 'outcome_counts':result['outcome_counts'],
                                 'against_native':paired_comparison(result,native,task='control')}
        print(json.dumps({'lambda':weight,'success_rate':result['success_rate']}),flush=True)
    zero=json.loads((output/'lambda-0.00.json').read_text())
    # The native AdaRes branch stores the mixed command in a float32
    # Decision array, whereas the direct Boids branch keeps its float64
    # command. Measure this difference; do not falsely require bitwise equality.
    zero_comparison=paired_comparison(zero,reference,task='control')
    differing_outcomes=sum(a['terminal_code']!=b['terminal_code']
                           for a,b in zip(zero['episodes'],reference['episodes']))
    summary={'actual_training_step':steps,'native_success_rate':native['success_rate'],
             'boids_success_rate':reference['success_rate'],'diagnostic_interventions':summaries,
             'lambda_zero_against_direct_boids':zero_comparison,
             'lambda_zero_differing_outcomes':differing_outcomes,
             'native_command_dtype_paths_differ':True,'not_a_pure_sac_comparison':True}
    json_dump(summary,output/'summary.json')
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed-start',type=int,default=94000000)
    p.add_argument('--count',type=int,default=100)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--device',default='cpu')
    a=p.parse_args()
    run(a.checkpoint,a.out,seed_start=a.seed_start,count=a.count,threads=a.threads,device=a.device)


if __name__=='__main__':main()
