"""Marine baseline commands; native train.py / heteromrta.py remain reference paths."""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import torch
from marine.config import MarineConfig
from marine.training import train_control,load_policy,evaluate,write_json,rule_identity,digest,source_signature,runtime
from marine.scheduler_training import train_scheduler,load_allocator


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    for name in ('train-control','train-scheduler','evaluate'):
        p=sub.add_parser(name)
        p.add_argument('--config',type=Path,default=Path('configs/marine.yaml'))
        p.add_argument('--out',type=Path,required=True)
        p.add_argument('--device',default='cpu'); p.add_argument('--threads',type=int,default=1)
        if name!='evaluate':
            p.add_argument('--seed',type=int,default=41); p.add_argument('--stop-at',type=int)
            p.add_argument('--resume',type=Path)
        if name=='train-control': p.add_argument('--mode',choices=('fusion','sac','residual'),default='fusion')
        if name=='train-scheduler': p.add_argument('--lower',type=Path)
        if name=='evaluate':
            p.add_argument('--checkpoint',type=Path)
            p.add_argument('--scheduler',type=Path)
            p.add_argument('--count',type=int,default=14)
            p.add_argument('--split',choices=('dev','test'),default='dev')
            p.add_argument('--sizes',nargs='+',help='evaluation sampling sizes, e.g. 6x2 6x3 9x4')
            p.add_argument('--crew-size',type=int,help='fixed initial size for the distance reference')
            p.add_argument('--reinforcement',action='store_true',help='allow the distance reference to reinforce active tasks')
    replay=sub.add_parser('replay',help='re-execute a saved physical trajectory without policy weights')
    replay.add_argument('--episode',type=Path,required=True); replay.add_argument('--out',type=Path,required=True)
    compare=sub.add_parser('compare',help='pair complete physical evaluations without dropping failures')
    compare.add_argument('--left',type=Path,required=True);compare.add_argument('--right',type=Path,required=True)
    compare.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.command=='compare':
        from marine.comparison import compare_evaluations
        if args.out.exists(): raise FileExistsError('Use a new comparison report path')
        result=compare_evaluations(args.left,args.right);write_json(args.out,result)
        print(json.dumps(result,ensure_ascii=False,indent=2));return
    if args.command=='replay':
        from marine.replay import replay_episode
        if args.out.exists(): raise FileExistsError('Use a new replay report path')
        result=replay_episode(args.episode); write_json(args.out,result)
        print(json.dumps(result,ensure_ascii=False,indent=2)); return
    cfg=MarineConfig.load(args.config)
    if args.threads<1: raise ValueError('Threads must be positive')
    if args.command=='evaluate':
        if args.count<1: raise ValueError('Evaluation count must be positive')
        if args.sizes:
            try: cfg.scenario.sizes=[[int(v) for v in item.lower().split('x')] for item in args.sizes]
            except ValueError as error: raise ValueError('Sizes use vessel-count x target-count, e.g. 6x3') from error
            cfg.validate()
        if args.crew_size is not None and not cfg.task.min_members<=args.crew_size<=cfg.task.max_members:
            raise ValueError('Reference crew size is outside the configured coalition bounds')
    torch.set_num_threads(args.threads)
    if args.command=='train-control':
        result=train_control(cfg,args.out,mode=args.mode,seed=args.seed,device=args.device,threads=args.threads,
                             stop_at=args.stop_at,resume=args.resume)
    elif args.command=='train-scheduler':
        result=train_scheduler(cfg,args.out,lower=args.lower,seed=args.seed,device=args.device,threads=args.threads,
                               stop_at=args.stop_at,resume=args.resume)
    else:
        if args.out.exists(): raise FileExistsError('Use a new evaluation directory')
        agent=None; mode='boids'; lower_id=rule_identity(cfg)
        if args.checkpoint:
            agent,trained_cfg,metadata=load_policy(args.checkpoint,args.device)
            if trained_cfg.control_contract()!=cfg.control_contract(): raise ValueError('Evaluation config differs from the checkpoint experiment')
            if not metadata['trained']: raise ValueError('Evaluation requested a learned but never updated policy')
            mode=metadata['mode']; lower_id=metadata['policy_id']
        if args.scheduler and (args.crew_size is not None or args.reinforcement):
            raise ValueError('Learned scheduling cannot be silently combined with reference dispatch overrides')
        if args.scheduler:
            factory=load_allocator(args.scheduler,config=cfg,lower_id=lower_id,device=args.device)
        else:
            from marine.allocation import GreedyAllocator
            factory=lambda:GreedyAllocator(args.crew_size,args.reinforcement)
        args.out.mkdir(parents=True)
        write_json(args.out/'run.json',{'lower_id':lower_id,'scheduler':str(args.scheduler) if args.scheduler else 'distance',
                   'config':cfg.to_dict(),'split':args.split,'count':args.count,
                   'reference_crew_size':args.crew_size,'reference_reinforcement':args.reinforcement,
                   'lower_checkpoint_sha256':digest(args.checkpoint) if args.checkpoint else None,
                   'scheduler_checkpoint_sha256':digest(args.scheduler) if args.scheduler else None,
                   'source_signature':source_signature(),'runtime':runtime(args.device,args.threads)})
        result=evaluate(cfg,mode=mode,agent=agent,count=args.count,split=args.split,allocator_factory=factory,out=args.out)
    compact={k:v for k,v in result.items() if k not in ('history','episodes')}
    print(json.dumps(compact,ensure_ascii=False,indent=2))
    if result.get('interrupted_by_signal') is not None:
        raise SystemExit(128+int(result['interrupted_by_signal']))


if __name__=='__main__': main()
