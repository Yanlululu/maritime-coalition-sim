"""Native HeteroMRTA training/evaluation; no maritime-task relabeling."""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import torch


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    train=sub.add_parser('train',help='Full native sequential rollouts and REINFORCE learning')
    train.add_argument('--out',type=Path,required=True)
    train.add_argument('--groups',type=int,required=True,help='Declared finite budget; each group has the author ten POMO rollouts')
    train.add_argument('--seed',type=int,default=41)
    train.add_argument('--device',default='cpu')
    train.add_argument('--threads',type=int,default=1)
    train.add_argument('--micro-batch',type=int,default=64,help='Memory chunk, NOT the 2048 training batch size')
    train.add_argument('--checkpoint-every',type=int,default=512)
    train.add_argument('--resume',type=Path)
    train.add_argument('--stop-at',type=int,help='Stop at a completed group without altering the declared budget')
    evaluation=sub.add_parser('evaluate',help='Original greedy policy with native action masks and task times')
    evaluation.add_argument('--checkpoint',type=Path,required=True)
    evaluation.add_argument('--weights-key',choices=('model','best_model'),default='model')
    evaluation.add_argument('--author-checkpoint',action='store_true')
    evaluation.add_argument('--seed-start',type=int,default=91000000)
    evaluation.add_argument('--count',type=int,default=100)
    evaluation.add_argument('--device',default='cpu')
    evaluation.add_argument('--threads',type=int,default=1)
    evaluation.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.threads < 1:parser.error('threads must be positive')
    if args.out.exists():parser.error('Use a new output path')
    torch.set_num_threads(args.threads)
    if args.command=='train':
        from mrta.training import run_training
        result=run_training(args.out,groups=args.groups,seed=args.seed,device=args.device,
            threads=args.threads,micro_batch=args.micro_batch,checkpoint_every=args.checkpoint_every,
            resume=args.resume,stop_at=args.stop_at)
    else:
        if args.count<1 or args.seed_start<0:parser.error('Positive count and nonnegative seed required')
        from mrta.inference import load_policy
        from mrta.rollout import evaluate
        from core.training import json_dump
        model,metadata=load_policy(args.checkpoint,device=args.device,weights_key=args.weights_key,
                                    author_checkpoint=args.author_checkpoint)
        result=evaluate(model,list(range(args.seed_start,args.seed_start+args.count)),device=args.device)
        result['policy']=metadata
        args.out.parent.mkdir(parents=True,exist_ok=True)
        json_dump(result,args.out)
    print(json.dumps({k:v for k,v in result.items() if k!='episodes'},ensure_ascii=False,allow_nan=False))


if __name__=='__main__':main()
