"""Sequential GPU training runs with bounded parallel physical sampling.

One heavy optimizer job runs at a time. Each run independently initializes its
network/replay/RNG. This is a foreground experiment driver, not a scheduler.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (41, 73, 109)


def settings(mode, seed, workers=8):
    cfg = dict(seed=seed, policy_mode=mode, steps=80000 if mode == 'fusion' else 120000,
               device='cuda:0', threads=2, worlds=workers, workers=workers,
               batch_size=512, capacity=120000, warmup=1024, update_every=2,
               updates_per_step=1, learning_rate=1.e-4, gamma=.99, tau=.005,
               theta_init=.1, trim_action=-1/3, theta_noise='uniform',
               initial_alpha=1. if mode == 'fusion' else .001,
               initial_log_std=0. if mode == 'fusion' else -3.,
               difficulty=None, horizon=420., agility_start=.35, agility_end=1.,
               agility_jitter=.05, curriculum_steps=20000,
               imitation_steps=3000 if mode == 'fusion' else 5000,
               imitation_updates=2500 if mode == 'fusion' else 8000,
               validation_every=5000, validation_episodes=60, validation_horizon=420.,
               validation_workers=1 if mode == 'fusion' else 4,
               checkpoint_every=10000, log_every=1000, save_replay=True,
               plateau_window=5, plateau_success_threshold=.95,
               plateau_max_collision_rate=.02, plateau_success_span=.03,
               plateau_return_rtol=.05, plateau_time_rtol=.05,
               early_stop_plateau=True)
    if mode == 'sac':
        cfg.update(actor_learning_rate=1.e-5, imitation_learning_rate=3.e-4,
                   imitation_full_curriculum=True, validate_initial=True)
    return cfg


def source_hashes():
    return {str(p.relative_to(ROOT)).replace('\\', '/'): hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ('env', 'control', 'scheduling') for p in sorted((ROOT/folder).glob('*.py'))}


def resources():
    report = {}
    for name in ('memory.current','memory.max','cpu.max'):
        p=Path('/sys/fs/cgroup')/name
        if p.exists(): report[name]=p.read_text().strip()
    try:
        report['gpu']=subprocess.run(['nvidia-smi','--query-gpu=memory.used,memory.total,utilization.gpu',
                                     '--format=csv,noheader'],capture_output=True,text=True,check=True).stdout.strip()
    except (OSError,subprocess.CalledProcessError):
        pass
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'results/foundation/training')
    p.add_argument('--modes',nargs='+',choices=('fusion','sac'),default=['fusion','sac'])
    p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS))
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--resume-existing',action='store_true')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'orchestration.jsonl').open('a',encoding='utf8') as journal:
        for mode in a.modes:
            for seed in a.seeds:
                out=a.out/f'{mode}_seed_{seed}';out.mkdir(exist_ok=True)
                if (out/'summary.json').exists():
                    summary=json.loads((out/'summary.json').read_text())
                    if summary.get('empirical_plateau',{}).get('met'):
                        continue
                cfg=settings(mode,seed,a.workers)
                config_path=out/'requested_config.json'
                config_path.write_text(json.dumps(cfg,indent=2)+'\n',encoding='utf8')
                evidence={'event':'start','mode':mode,'seed':seed,'source_sha256':source_hashes(),'resources':resources(),'started_at_unix':time.time()}
                (out/'provenance.json').write_text(json.dumps(evidence,indent=2)+'\n',encoding='utf8')
                journal.write(json.dumps(evidence)+'\n');journal.flush()
                command=[sys.executable,'-u','-m','control.train','--config',str(config_path),'--out',str(out)]
                if a.resume_existing and (out/'lower.pt').exists():
                    command += ['--resume',str(out/'lower.pt')]
                with (out/'console.log').open('a',encoding='utf8') as log:
                    result=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                                          env={**os.environ,'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'2'})
                event={'event':'exit','mode':mode,'seed':seed,'returncode':result.returncode,'resources':resources(),'time_unix':time.time()}
                journal.write(json.dumps(event)+'\n');journal.flush();print(json.dumps(event),flush=True)
                if result.returncode:
                    raise SystemExit(result.returncode)


if __name__=='__main__':
    main()
