"""Import the fixed author's full network, task environment and sequential worker."""
from __future__ import annotations
import hashlib
import importlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / 'refs' / 'HeteroMRTA'
LOCK = json.loads((Path(__file__).parent / 'upstream.json').read_text())


def load_native():
    for name, digest in LOCK['sha256'].items():
        path = UPSTREAM / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f'Missing or changed pinned HeteroMRTA source: {name}')
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))
    modules = [importlib.import_module(n) for n in ('parameters', 'attention', 'env.task_env', 'worker')]
    for module in modules:
        if not Path(module.__file__).resolve().is_relative_to(UPSTREAM):
            raise RuntimeError(f'Conflicting module {module.__name__}; use a separate native process')
    parameters, attention, environment, worker = modules
    return parameters, attention.AttentionNet, environment.TaskEnv, worker.Worker
