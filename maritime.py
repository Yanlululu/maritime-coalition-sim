"""Marine baseline commands; native train.py / heteromrta.py remain reference paths."""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import torch
from marine.config import MarineConfig
from marine.training import train_control,load_policy,evaluate,write_json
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
    args=parser.parse_args(); cfg=MarineConfig.load(args.config)
    torch.set_num_threads(args.threads)
    if args.command=='train-control':
        result=train_control(cfg,args.out,mode=args.mode,seed=args.seed,device=args.device,threads=args.threads,
                             stop_at=args.stop_at,resume=args.resume)
    elif args.command=='train-scheduler':
        result=train_scheduler(cfg,args.out,lower=args.lower,seed=args.seed,device=args.device,threads=args.threads,
                               stop_at=args.stop_at,resume=args.resume)
    else:
        if args.out.exists(): raise FileExistsError('Use a new evaluation directory')
        agent=None; mode='boids'; lower_id='boids-distance-guidance-v1'
        if args.checkpoint:
            agent,trained_cfg,metadata=load_policy(args.checkpoint,args.device)
            if trained_cfg.to_dict()!=cfg.to_dict(): raise ValueError('Evaluation config differs from the checkpoint experiment')
            if not metadata['trained']: raise ValueError('Evaluation requested a learned but never updated policy')
            mode=metadata['mode']; lower_id=metadata['checkpoint_sha256']
        factory=load_allocator(args.scheduler,config=cfg,lower_id=lower_id,device=args.device) if args.scheduler else None
        args.out.mkdir(parents=True)
        write_json(args.out/'run.json',{'lower_id':lower_id,'scheduler':str(args.scheduler) if args.scheduler else 'distance',
                   'config':cfg.to_dict(),'split':args.split,'count':args.count})
        result=evaluate(cfg,mode=mode,agent=agent,count=args.count,split=args.split,allocator_factory=factory,out=args.out)
    compact={k:v for k,v in result.items() if k not in ('history','episodes')}
    print(json.dumps(compact,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
