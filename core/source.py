"""Load the pinned author's complete networks and environment, without patches."""
from __future__ import annotations
import hashlib
import importlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / 'refs' / 'ARBoids'
LOCK = json.loads((ROOT / 'upstream.json').read_text())


def load_native():
    for name, expected in LOCK['sha256'].items():
        path = UPSTREAM / name
        if not path.is_file():
            raise RuntimeError('Missing author source. Run git submodule update --init --recursive.')
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'Author source differs from pinned commit: {name}')
    train = (UPSTREAM / 'train').resolve()
    if str(train) not in sys.path:
        sys.path.insert(0, str(train))
    modules = [importlib.import_module(name) for name in ('policy.networks', 'envs.TADgame', 'envs.modules')]
    for module in modules:
        if not Path(module.__file__).resolve().is_relative_to(train):
            raise RuntimeError(f'Conflicting Python module: {module.__name__}')
    networks, environment, dynamics = modules
    return networks, environment.TADEnv, dynamics.WAMV
