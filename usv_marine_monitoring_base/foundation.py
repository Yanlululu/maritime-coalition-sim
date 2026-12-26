"""Unified v1.2-foundation CLI. No upper-RL training entry is exposed."""
import argparse
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parent
COMMANDS={
    'smoke':['scripts/smoke_foundation.py'],
    'check':['scripts/check_foundation.py'],
    'train':['scripts/train_foundation.py'],
    'train-one':['-m','control.train'],
    'evaluate':['evaluate_foundation.py'],
    'collect-ch4':['scripts/collect_ch4_rollout_data.py'],
    'diagnose-thesis':['scripts/diagnose_thesis.py'],
    'collect-ch5':['scripts/collect_ch5_efficacy_data.py'],
    'report':['scripts/build_foundation_report.py'],
    'full':['scripts/full_foundation.py'],
}


def main():
    p=argparse.ArgumentParser(description=__doc__,epilog='Use COMMAND --help for all options; full executes training, evaluation, data collection and gates.')
    p.add_argument('command',choices=COMMANDS)
    p.add_argument('arguments',nargs=argparse.REMAINDER)
    a=p.parse_args()
    return subprocess.call([sys.executable,'-X','utf8',*COMMANDS[a.command],*a.arguments],cwd=ROOT)


if __name__=='__main__': raise SystemExit(main())
