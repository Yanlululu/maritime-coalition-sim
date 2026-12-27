"""Explicit entry point for the thesis protocol; historical foundation.py is unchanged."""
from __future__ import annotations
import argparse
import importlib
import subprocess
import sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['check','diagnose','collect-configurations','audit-upstream','rule-sensitivity','train-control','train-cost','evaluate-configured','export-actor','audit-configurations','validate-numerics'])
    args,remaining=p.parse_known_args()
    if args.command=='check':
        # Use the new configuration, not the historical 55-test scope.
        raise SystemExit(subprocess.call([sys.executable,'-m','pytest','-c',str(Path(__file__).with_name('pytest-thesis.ini')),*remaining]))
    module={'diagnose':'experiments','collect-configurations':'collect','audit-upstream':'upstream','rule-sensitivity':'rule_sensitivity','train-control':'train_control','train-cost':'cost_model','evaluate-configured':'configured_evaluation','export-actor':'checkpoints','audit-configurations':'configuration_audit','validate-numerics':'numerical_validation'}[args.command]
    sys.argv=[f'thesis_foundation.py {args.command}',*remaining]
    importlib.import_module('thesis.'+module).main()

if __name__=='__main__':main()
