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
    cfg = dict(seed=seed, policy_mode=mode, steps=100000 if mode == 'fusion' else 160000,
               device='cuda:0', threads=2, worlds=workers, workers=workers,
               batch_size=512, capacity=120000, warmup=512, update_every=2,
               updates_per_step=1, learning_rate=1.e-4, actor_learning_rate=1.e-5,
               gamma=.995, tau=.005, grad_clip=10.,
               theta_init=.5, trim_action=-1/3, theta_noise='gaussian',
               initial_alpha=.001, initial_log_std=-3.,
               initial_adapter_alpha=.1, initial_adapter_log_std=-1.,
               adapter_target_entropy=-.5, decision_target_entropy=-2.,
               difficulty=None, horizon=360., agility_start=.4, agility_end=1.,
               agility_jitter=.03, curriculum_steps=12000,
               imitation_steps=3000 if mode == 'fusion' else 5000,
               imitation_updates=4000 if mode == 'fusion' else 8000,
               imitation_learning_rate=2.e-4, imitation_full_curriculum=True,
               validate_initial=True,
               validation_every=5000, validation_episodes=60, validation_horizon=180.,
               validation_workers=4,
               checkpoint_every=10000, log_every=1000, save_replay=True,
               plateau_window=5, plateau_success_threshold=.9,
               plateau_max_collision_rate=.03, plateau_success_span=.05,
               plateau_return_rtol=.08, plateau_time_rtol=.10,
               early_stop_plateau=True)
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
    p.add_argument('--out',type=Path,default=ROOT/'results/v11/training')
    p.add_argument('--modes',nargs='+',choices=('fusion','sac'),default=['fusion','sac'])
    p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS))
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--resume-existing',action='store_true')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    journal_name = 'orchestration_' + '_'.join(a.modes) + '_' + '_'.join(map(str, a.seeds)) + '.jsonl'
    with (a.out/journal_name).open('a',encoding='utf8') as journal:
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
                evidence={'event':'start','foundation_version':'v1.1-foundation','run_role':'main',
                          'mode':mode,'seed':seed,'source_sha256':source_hashes(),
                          'resources':resources(),'started_at_unix':time.time()}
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
