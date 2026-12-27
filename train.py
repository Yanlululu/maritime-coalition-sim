"""Train one native baseline. Default is the full published ARBoids configuration."""
import argparse
from pathlib import Path
from core.training import read_config, run_training


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path(__file__).parent/'configs/arboids.yaml')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,default=41)
    p.add_argument('--device',default='cpu')
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--resume',type=Path)
    p.add_argument('--stop-at',type=int,help='Explicitly stop a segment without changing the full budget or curriculum')
    p.add_argument('--checkpoint-every',type=int,default=5000)
    a=p.parse_args()
    run_training(read_config(a.config),a.out,seed=a.seed,device=a.device,threads=a.threads,
                 resume=a.resume,stop_at=a.stop_at,checkpoint_every=a.checkpoint_every)


if __name__=='__main__':main()
