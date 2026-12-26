"""Export compact, provenance-bound actors without changing learned parameters."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import torch
from control.sac import read_checkpoint,load_actor
from data.records import atomic_json,canonical_json,file_sha256


def physical_control_digest(files):
    subset={k:v for k,v in files.items() if k.startswith(('env/','control/'))}
    return hashlib.sha256(canonical_json(subset)).hexdigest()


def export_actor(source,destination):
    source,destination=Path(source),Path(destination)
    if destination.exists():raise FileExistsError(destination)
    saved=read_checkpoint(source)
    if saved.get('inference_only') or int(saved.get('counters',{}).get('actor_updates',saved.get('counters',{}).get('rl_updates',0)))<=0:
        raise ValueError('Export requires a measured, nonempty completed RL training state')
    manifest=json.loads((source.parent/'manifest.json').read_text())
    fingerprint=manifest.pop('fingerprint')
    if hashlib.sha256(canonical_json(manifest)).hexdigest()!=fingerprint:
        raise ValueError('Changed original training manifest')
    if fingerprint!=saved['provenance']['run_fingerprint']:
        raise ValueError('Checkpoint and training origin differ')
    training={k:v for k,v in saved['training'].items() if k in
        ('actor','updates','policy_mode','policy_distribution','actor_config','observation_contract')}
    result={k:v for k,v in saved.items() if k in
        ('format','config','observation_contract','task_training_phase','counters','step','provenance')}
    result.update(training=training,inference_only=True,
        export={'parent_checkpoint_sha256':file_sha256(source),'parent_run_fingerprint':fingerprint,
            'physics_control_sha256':physical_control_digest(manifest['files']),
            'transformation':'exact Actor tensors; no averaging, quantization or selection'})
    destination.parent.mkdir(parents=True,exist_ok=True)
    torch.save(result,destination)
    restored=read_checkpoint(destination)
    if not all(torch.equal(v,restored['training']['actor'][k]) for k,v in saved['training']['actor'].items()):
        raise AssertionError('Actor export changed learned values')
    receipt={**result['export'],'actor_checkpoint_sha256':file_sha256(destination),
        'counters':result['counters'],'inference_only':True,'tensor_identity':True}
    atomic_json(destination.with_suffix('.receipt.json'),receipt)
    return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();print(json.dumps(export_actor(a.source,a.out)))

if __name__=='__main__':main()
