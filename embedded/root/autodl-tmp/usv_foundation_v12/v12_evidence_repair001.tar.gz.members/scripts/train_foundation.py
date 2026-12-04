"""Sequential independent v1.2 runs on frozen libraries and natural deadlines.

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


def settings(mode, seed, workers=4, *, device='cpu', threads=2,
             train_library=None, dev_library=None, validation_workers=2, cuda_memory_fraction=.12):
    cfg = dict(seed=seed, policy_mode=mode, steps=400000 if mode == 'fusion' else 600000,
               experiment_role='main', train_library=str(train_library) if train_library else None,
               dev_library=str(dev_library) if dev_library else None,
               device=device, threads=threads, worlds=workers, workers=workers,
               cuda_memory_fraction=cuda_memory_fraction,
               batch_size=256, capacity=200000, warmup=4000, update_every=2,
               updates_per_step=1, learning_rate=3.e-4, actor_learning_rate=1.e-4,
               gamma=.995, tau=.005, grad_clip=10.,
               theta_init=.5, trim_action=-1/3, theta_noise='gaussian',
               initial_alpha=.05 if mode == 'fusion' else .1,
               initial_log_std=-1.5 if mode == 'fusion' else -.5,
               initial_adapter_alpha=.1, initial_adapter_log_std=-1.,
               adapter_target_entropy=-.5, decision_target_entropy=-2.,
               difficulty=None, agility_start=.4, agility_end=1.,
               agility_jitter=.03, curriculum_steps=80000,
               imitation_steps=3000 if mode == 'fusion' else 0,
               imitation_updates=4000 if mode == 'fusion' else 0,
               imitation_learning_rate=2.e-4, imitation_full_curriculum=True,
               validate_initial=True,
               validation_every=10000, validation_episodes=100,
               validation_workers=validation_workers,
               checkpoint_every=10000, log_every=1000, save_replay=True,
               plateau_window=5, plateau_success_threshold=.6,
               plateau_max_collision_rate=.06, plateau_success_span=.08,
               plateau_return_rtol=.10, plateau_time_rtol=.12,
               plateau_min_steps=140000, plateau_min_updates=60000,
               early_stop_plateau=True)
    return cfg


def source_hashes():
    return {str(p.relative_to(ROOT)).replace('\\', '/'): hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ('env', 'control', 'scheduling') for p in sorted((ROOT/folder).glob('*.py'))}


def library_digests(cfg):
    roots = {'train': Path(cfg['train_library']), 'dev': Path(cfg['dev_library']),
             'eval': Path(cfg['train_library']).parent/'eval'}
    return {split: hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest()
            for split, root in roots.items()}


def verify_existing_run(out, cfg, sources):
    """Read-only preflight. Never replace the original request/provenance."""
    original = json.loads((out/'requested_config.json').read_text(encoding='utf8'))
    provenance = json.loads((out/'provenance.json').read_text(encoding='utf8'))
    for config_key, evidence_key in (('policy_mode', 'mode'), ('seed', 'seed'), ('experiment_role', 'run_role')):
        if original.get(config_key) != cfg.get(config_key) or provenance.get(evidence_key) != cfg.get(config_key):
            raise ValueError(f'Existing run identity mismatch: {config_key}')
    core = lambda mapping: {k: v for k, v in mapping.items() if k.startswith(('env/', 'control/', 'scheduling/'))}
    if not core(provenance.get('source_sha256', {})) or core(provenance['source_sha256']) != core(sources):
        raise ValueError('Existing run physical/control/event source SHA-256 mismatch')
    if provenance.get('library_digests') != library_digests(cfg):
        raise ValueError('Existing run frozen-library manifest SHA-256 mismatch')
    if provenance.get('requested_config_sha256') != hashlib.sha256((out/'requested_config.json').read_bytes()).hexdigest():
        raise ValueError('Original requested_config.json differs from immutable provenance')
    resource_keys = {'steps', 'device', 'threads', 'workers', 'worlds', 'validation_workers',
                     'cuda_memory_fraction', 'log_every', 'checkpoint_every', 'save_replay',
                     'train_library', 'dev_library'}
    changed = sorted(k for k in (set(original) | set(cfg)) - resource_keys if original.get(k) != cfg.get(k))
    if changed:
        raise ValueError(f'Cannot resume with changed scientific configuration: {changed}')
    return provenance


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
    p.add_argument('--out',type=Path,default=ROOT/'results/v12/training')
    p.add_argument('--train-library',type=Path,required=True)
    p.add_argument('--dev-library',type=Path,required=True)
    p.add_argument('--modes',nargs='+',choices=('fusion','sac'),default=['fusion','sac'])
    p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS))
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--validation-workers',type=int,default=2)
    p.add_argument('--device',choices=('cpu','cuda:0'),default='cpu')
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--cuda-memory-fraction',type=float,default=.12)
    p.add_argument('--steps',type=int,help='Explicit per-run budget override; stored before training')
    p.add_argument('--resume-existing',action='store_true')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    journal_name = 'orchestration_' + '_'.join(a.modes) + '_' + '_'.join(map(str, a.seeds)) + '.jsonl'
    with (a.out/journal_name).open('a',encoding='utf8') as journal:
        for mode in a.modes:
            for seed in a.seeds:
                out=a.out/f'{mode}_seed_{seed}';out.mkdir(exist_ok=True)
                cfg=settings(mode,seed,a.workers,device=a.device,threads=a.threads,
                             train_library=a.train_library.resolve(),dev_library=a.dev_library.resolve(),
                             validation_workers=a.validation_workers,cuda_memory_fraction=a.cuda_memory_fraction)
                if a.steps is not None:
                    cfg['steps']=a.steps
                config_path=out/'requested_config.json'
                sources=source_hashes()
                existing = any(out.iterdir())
                resume_path = None
                if existing:
                    if not a.resume_existing:
                        raise FileExistsError(f'Run output already exists; use a new directory or explicit --resume-existing: {out}')
                    provenance = verify_existing_run(out, cfg, sources)
                    if (out/'summary.json').exists():
                        summary=json.loads((out/'summary.json').read_text(encoding='utf8'))
                        if summary.get('empirical_plateau',{}).get('met'):
                            journal.write(json.dumps({'event':'verified_existing_plateau','mode':mode,'seed':seed,
                                                      'origin_started_at_unix':provenance['started_at_unix']})+'\n')
                            journal.flush()
                            continue
                    resume_path=out/'lower.pt'
                    if not resume_path.is_file():
                        raise ValueError('Interrupted run has no resumable lower.pt; keep its evidence and start in a new directory')
                    requests=sorted(out.glob('resume_requested_*.json'))
                    config_path=out/f'resume_requested_{len(requests)+1:04d}.json'
                    with config_path.open('x',encoding='utf8') as stream:
                        stream.write(json.dumps(cfg,indent=2)+'\n')
                    evidence={'event':'resume_requested','foundation_version':'v1.2-foundation','run_role':'main',
                              'mode':mode,'seed':seed,'source_sha256':sources,'library_digests':library_digests(cfg),
                              'origin_provenance_sha256':hashlib.sha256((out/'provenance.json').read_bytes()).hexdigest(),
                              'original_requested_config_sha256':provenance['requested_config_sha256'],
                              'segment_requested_config':config_path.name,
                              'resources':resources(),'started_at_unix':time.time()}
                    with (out/'resume_requests.jsonl').open('a',encoding='utf8') as stream:
                        stream.write(json.dumps(evidence)+'\n')
                else:
                    with config_path.open('x',encoding='utf8') as stream:
                        stream.write(json.dumps(cfg,indent=2)+'\n')
                    evidence={'event':'start','foundation_version':'v1.2-foundation','run_role':'main',
                              'mode':mode,'seed':seed,'source_sha256':sources,'library_digests':library_digests(cfg),
                              'requested_config_sha256':hashlib.sha256(config_path.read_bytes()).hexdigest(),
                              'resources':resources(),'started_at_unix':time.time()}
                    with (out/'provenance.json').open('x',encoding='utf8') as stream:
                        stream.write(json.dumps(evidence,indent=2)+'\n')
                journal.write(json.dumps(evidence)+'\n');journal.flush()
                command=[sys.executable,'-u','-m','control.train','--config',str(config_path),'--out',str(out)]
                if resume_path is not None:
                    command += ['--resume',str(resume_path)]
                with (out/'console.log').open('a',encoding='utf8') as log:
                    result=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                                          env={**os.environ,'OMP_NUM_THREADS':str(a.threads),'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':str(a.threads)})
                event={'event':'exit','mode':mode,'seed':seed,'returncode':result.returncode,'resources':resources(),'time_unix':time.time()}
                journal.write(json.dumps(event)+'\n');journal.flush();print(json.dumps(event),flush=True)
                if result.returncode:
                    raise SystemExit(result.returncode)


if __name__=='__main__':
    main()
