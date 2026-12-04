"""One-command physical training, frozen regression, data and acceptance report."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'results/reproduction')
    p.add_argument('--workers',type=int,default=16)
    p.add_argument('--training-workers',type=int,default=8)
    p.add_argument('--skip-training',action='store_true',help='Use completed training artifacts already under --out')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    def execute(name,command):
        command=[sys.executable,'-X','utf8',*map(str,command)]
        print('Running '+name,flush=True)
        with (a.out/(name+'.console.log')).open('w',encoding='utf8') as log:
            result=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode: raise SystemExit(f'{name} failed (exit {result.returncode}); see its actual console log')
    execute('checks',['scripts/check_foundation.py','--out',a.out/'checks'])
    if not a.skip_training:
        execute('training',['scripts/train_foundation.py','--out',a.out/'training','--workers',a.training_workers])
    weights={}
    for mode in ('fusion','sac'):
        for seed in (41,73,109):
            directory=a.out/'training'/f'{mode}_seed_{seed}'
            alternative=a.out/'training_sac'/f'{mode}_seed_{seed}'
            if mode=='sac' and (alternative/'summary.json').exists(): directory=alternative
            summary=json.loads((directory/'summary.json').read_text())
            weights[mode,seed]=directory/summary['selected_checkpoint']
    single=['evaluate_foundation.py','single','--out',a.out/'single','--workers',a.workers]
    for seed in (41,73,109):
        single+=['--checkpoint',f'{seed}={weights["fusion",seed]}','--checkpoint',f'SAC:{seed}={weights["sac",seed]}']
    execute('single',single)
    execute('multi',['evaluate_foundation.py','multi','--out',a.out/'multi','--workers',a.workers,
                     '--checkpoint',f'41={weights["fusion",41]}'])
    for chapter in ('ch4','ch5'):
        script='collect_ch4_rollout_data.py' if chapter=='ch4' else 'collect_ch5_efficacy_data.py'
        execute(chapter,['scripts/'+script,'--out',a.out/chapter,'--checkpoint',weights['fusion',41],
                         '--states','48','--workers',a.workers])
    report=['scripts/build_foundation_report.py','--evaluation',a.out/'single','--evaluation',a.out/'multi',
            '--ch4',a.out/'ch4','--ch5',a.out/'ch5','--checks',a.out/'checks/actual_checks.json',
            '--out',a.out/'report','--hash-all-evidence','--fail-on-incomplete']
    for mode in ('fusion','sac'):
        for seed in (41,73,109): report+=['--training',weights[mode,seed].parent]
    execute('report',report)
    print('Foundation acceptance passed; see '+str(a.out/'report/FOUNDATION_REPORT.md'),flush=True)


if __name__=='__main__': main()
