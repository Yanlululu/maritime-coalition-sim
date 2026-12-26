"""Immutable run definitions and source/environment receipts for thesis experiments."""
from __future__ import annotations
import hashlib
from copy import deepcopy
import importlib.metadata
import json
from pathlib import Path
import platform
from data.records import canonical_json, file_sha256, atomic_json


def source_receipt():
    root = Path(__file__).resolve().parents[1]
    files = {p.relative_to(root).as_posix(): file_sha256(p)
             for name in ('env', 'control', 'scheduling', 'data', 'thesis')
             for p in sorted((root / name).rglob('*.py'))}
    versions = {}
    for name in ('numpy', 'scipy', 'torch', 'pytest'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {'source_sha256': hashlib.sha256(canonical_json(files)).hexdigest(), 'files': files,
            'environment': {'python': platform.python_version(), 'platform': platform.platform(), 'packages': versions}}


def new_run(path, definition):
    """Refuse overwrite and bind the complete intended experiment before execution."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    receipt = source_receipt()
    manifest = {'schema': 'thesis-run-v1', 'definition': deepcopy(definition), **receipt}
    manifest['fingerprint'] = hashlib.sha256(canonical_json(manifest)).hexdigest()
    atomic_json(path / 'manifest.json', manifest)
    return manifest


def verify_bytes(path, digest):
    actual = file_sha256(path)
    if actual != digest:
        raise ValueError(f'Changed artifact bytes: {path}')
    return actual


def resume_run(path, definition, *, resource_keys=()):
    """Validate an existing immutable declaration before continuing its work.

    Only explicitly named top-level resource controls may differ. Checkpoints,
    candidate grids, scenario identities and code are never inferred or repaired.
    The original definition and creation-time environment remain unchanged.
    """
    path = Path(path)
    manifest = json.loads((path / 'manifest.json').read_text())
    unsigned = {k: v for k, v in manifest.items() if k != 'fingerprint'}
    if hashlib.sha256(canonical_json(unsigned)).hexdigest() != manifest['fingerprint']:
        raise ValueError('Original run manifest was changed')
    def compared(value):
        return {k: v for k, v in value.items() if k not in set(resource_keys)}
    if canonical_json(compared(manifest['definition'])) != canonical_json(compared(definition)):
        raise ValueError('Resume would change the predeclared experiment')
    current = source_receipt()
    if current['files'] != manifest['files'] or current['source_sha256'] != manifest['source_sha256']:
        raise ValueError('Resume requires the original executable source bytes')
    if current['environment']['packages'] != manifest['environment']['packages']:
        raise ValueError('Resume requires the same numerical package versions')
    return manifest
