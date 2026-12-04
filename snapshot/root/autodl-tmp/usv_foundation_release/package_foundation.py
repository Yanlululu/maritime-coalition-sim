"""Package measured remote artifacts, retaining relative extraction paths."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile
import time

ROOT = Path('/root/autodl-tmp/usv_foundation_v1')
ASSETS = Path('/root/autodl-tmp/usv_foundation_release/assets')
PREFIX = Path('usv_marine_monitoring_base')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def inventory(paths):
    result = []
    for name in paths:
        base = ROOT / name
        if not base.exists():
            raise FileNotFoundError(name)
        result.extend([base] if base.is_file() else (p for p in base.rglob('*') if p.is_file()))
    return sorted(set(p for p in result if not any(part in ('__pycache__', '.pytest_cache', '.venv', '.git') for part in p.parts)
                      and p.suffix not in ('.tmp', '.partial', '.pyc')))


def pack(name, paths):
    files = inventory(paths)
    target = ASSETS / (name + '.tar.gz')
    temporary = target.with_suffix('.partial')
    with tarfile.open(temporary, 'w:gz', compresslevel=2) as archive:
        for path in files:
            archive.add(path, arcname=str(PREFIX / path.relative_to(ROOT)), recursive=False)
    temporary.replace(target)
    record = dict(name=target.name, bytes=target.stat().st_size, sha256=digest(target),
                  file_count=len(files), original_bytes=sum(p.stat().st_size for p in files),
                  archive_prefix=str(PREFIX), packaged_at_unix=time.time())
    (ASSETS / (name + '.manifest.json')).write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('groups', nargs='+', choices=['fusion', 'sac41', 'sac73', 'sac109', 'development', 'evaluations', 'report', 'source'])
    a = p.parse_args()
    ASSETS.mkdir(parents=True, exist_ok=True)
    base = 'results/foundation/'
    paths = {
        'fusion': ('foundation-fusion-training', [base+'training/fusion_seed_'+str(s) for s in (41,73,109)]),
        'development': ('foundation-development-attempts', [base+'training/sac_seed_41', base+'training_sac_conservative']),
        'evaluations': ('foundation-evaluations-data', [base+x for x in ('single_fusion','single_sac_seed41','single_sac_seed73','single_sac_seed109','multi','ch4','ch5')]),
        'report': ('foundation-report-archive', [base+'report',base+'checks',base+'checks_final',base+'checks_local_final',
                  'baselines/archived_rl_scheduler'] + [str(p.relative_to(ROOT)) for p in (ROOT/base).iterdir() if p.is_file()]
                  + [str(p.relative_to(ROOT)) for p in (ROOT/base/'training').glob('*.jsonl')]),
        'source': ('foundation-source', [str(p.relative_to(ROOT)) for p in ROOT.iterdir() if p.name not in ('results','.venv','.git','__pycache__','.pytest_cache','work')]),
    }
    for seed in (41,73,109):
        paths['sac'+str(seed)] = (f'foundation-sac-seed{seed}-training', [base+f'training_sac/sac_seed_{seed}'])
    for group in a.groups:
        pack(*paths[group])


if __name__ == '__main__':
    main()
