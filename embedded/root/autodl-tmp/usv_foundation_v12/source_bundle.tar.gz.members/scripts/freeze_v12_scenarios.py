"""Freeze all v1.2 splits before main training; holdout stays configuration only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import hashlib,json
from datetime import datetime,timezone
from env.scenarios import freeze_benchmarks,canonical_bytes
from data.scenarios import final_holdout_configuration


def main():
    project=Path(__file__).resolve().parents[1]
    root=project/'data/benchmarks_v12'
    manifests={}
    for split in ('train','dev','eval'):
        manifest=freeze_benchmarks(root/split,split=split)
        manifests[split]={'count':manifest['count'],'frozen_at_utc':manifest['frozen_at_utc'],
                          'sha256':hashlib.sha256((root/split/'manifest.json').read_bytes()).hexdigest()}
    holdout=final_holdout_configuration()
    holdout['generator_sha256']=hashlib.sha256((project/'env/scenarios.py').read_bytes()).hexdigest()
    raw=canonical_bytes(holdout); path=root/'final_holdout_config.json'
    if path.exists() and path.read_bytes()!=raw:
        raise FileExistsError('Sealed holdout configuration cannot be replaced')
    path.write_bytes(raw)
    protocol={'schema':'usv-v12-freeze-protocol-v1','frozen_before_main_training':True,
              'frozen_at_utc':datetime.now(timezone.utc).isoformat(),
              'splits':manifests,'final_holdout_generated':False,
              'final_holdout_config_sha256':hashlib.sha256(raw).hexdigest(),
              'generator_sha256':holdout['generator_sha256'],
              'pilot_seed_ranges':[[20200000,20200024],[20210000,20210100]],
              'selection':'all prespecified cases; no controller outcome selection',
              'scenario_parameters_mutable_after_freeze':False}
    path=root/'freeze_protocol.json'
    if path.exists():
        existing=json.loads(path.read_text())
        assert existing['splits']==manifests and existing['generator_sha256']==protocol['generator_sha256']
        protocol=existing
    else:path.write_bytes(canonical_bytes(protocol))
    print(json.dumps(protocol),flush=True)


if __name__=='__main__':main()
