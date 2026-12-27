"""Evaluate native baselines on paired seeds; no thesis-success relabeling."""
import argparse
from pathlib import Path
from core.training import read_config, evaluate, json_dump
from core.inference import load_policy
import torch


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,help='Full final.pt or exported actor.pt; trusted checkpoints only')
    p.add_argument('--device',default='cpu')
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--boids',action='store_true')
    p.add_argument('--config',type=Path,default=Path(__file__).parent/'configs/arboids.yaml')
    p.add_argument('--seed-start',type=int,default=91000000)
    p.add_argument('--count',type=int,default=100)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.threads<1:p.error('threads must be positive')
    torch.set_num_threads(a.threads)
    if a.count<1 or a.seed_start<0 or a.out.exists():p.error('Need positive count, nonnegative seed, and a new output file')
    if a.boids==bool(a.checkpoint):p.error('Choose exactly one of --boids or --checkpoint')
    if a.boids:
        cfg=read_config(a.config);agent=None;method='Boids';step=None
    else:
        agent,cfg,step=load_policy(a.checkpoint,device=a.device)
        method=None
    result=evaluate(agent,cfg,range(a.seed_start,a.seed_start+a.count),method=method)
    result['training_step']=step
    a.out.parent.mkdir(parents=True,exist_ok=True);json_dump(result,a.out)
    print({k:v for k,v in result.items() if k!='episodes'})


if __name__=='__main__':main()
