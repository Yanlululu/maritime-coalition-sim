"""Prepared dev diagnostic. Default prints CLI only; root must explicitly execute."""
from pathlib import Path
from datetime import datetime,timezone
from collections import Counter
import argparse,hashlib,json,os,shlex,subprocess,sys,time

PROJECT=Path('/root/autodl-tmp/usv_foundation_v12')
PYTHON='/root/autodl-tmp/usv_marine_monitoring/usv_marine_monitoring_base/.venv/bin/python'
MAIN=PROJECT/'results/v12/main_training_attempt002/fusion_seed_73'
PARENT=MAIN/'lower.pt'
CHECKPOINT=MAIN/'checkpoints/validation_000400000.pt'
PARENT_SHA='539907c9186ae826260dd41e8df00ef9a0c285f0800ab7100fd543e96f77eebe'
CHECKPOINT_SHA='c27da63f61fbbd7687f684acba42e52d0a1a5265ed79290e341f890580828d90'
DEV=PROJECT/'data/benchmarks_v12/dev'
MANIFEST_SHA='d371e270e3c482cf8d5e5678cf82b2f317c175832058d9da2bda298233fccd55'
OUT=PROJECT/'results/v12/dev/multi_fusion73_400k_mechanism001'
METHODS=['NearestDistance','Fixed3Parallel','NoReinforcement','GenericALNS']
COMMAND=[PYTHON,'-u',str(PROJECT/'scripts/evaluate_foundation.py'),'multi',
    '--dataset',str(DEV),'--out',str(OUT),'--checkpoint',f'ARBoids:73={CHECKPOINT}',
    '--trained-seeds','73','--groups','6_3','9_4','--methods',*METHODS,
    '--controller-baseline','ARBoids','--workers','1','--device','cpu',
    '--limit','4','--alns-iterations','16','--allow-partial']

def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b''): digest.update(chunk)
    return digest.hexdigest()

def audit_evidence():
    # Reuse the existing evidence implementation; no release/main registry claim.
    from scripts.audit_release_evidence import (
        EvidenceReader,audit_trajectory,audit_events,audit_idle_execution,audit_fusion)
    from data.records import validate_execution_policy
    reader=EvidenceReader()
    manifest=json.loads((OUT/'evaluation_manifest.json').read_text())
    assert manifest['definition']['partial'] is True
    assert not manifest['definition']['efficacy_calibrations']
    records=[]; failures=[]; checked=[]
    for path in sorted((OUT/'episodes').rglob('*.json')):
        record=reader.json(OUT,str(path.relative_to(OUT)),'fixed_dev_diagnostic')
        records.append(record)
        try:
            assert record['checkpoint_sha256']==CHECKPOINT_SHA
            validate_execution_policy(record,manifest['definition'])
            arrays=reader.npz(OUT,record['trajectory'],'fixed_dev_diagnostic')
            events=reader.jsonl(OUT,record['events'],'fixed_dev_diagnostic')
            audit_trajectory(record,arrays)
            assignments,reinforcements=audit_events(record,arrays,events)
            idle_steps=audit_idle_execution(record,arrays,assignments)
            fusion_samples,safety_changes=audit_fusion(record,arrays,assignments)
            checked.append(dict(scene=record['scene_id'],method=record['method'],
                real_reinforcements=reinforcements,idle_vessel_steps=idle_steps,
                fusion_samples=fusion_samples,safety_changes=safety_changes))
        except Exception as exc:
            failures.append(dict(scene=record['scene_id'],method=record['method'],
                                 error=f'{type(exc).__name__}: {exc}'))
    if len(records)!=32: failures.append(dict(error=f'Expected exactly 32 physical episodes, found {len(records)}'))
    result=dict(schema='v12-partial-execution-evidence-audit-v1',formal_evaluation=False,
        main_registry_acceptance=False,episodes=len(records),checks_passed=not failures,
        failures=failures,checks=checked,terminal_counts=dict(Counter(r['reason'] for r in records)),
        input_files=list(reader.files.values()))
    (OUT/'execution_chain_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    if failures: raise RuntimeError('Recorded evidence reconciliation failed; retain all diagnostic outputs')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true',
        help='Only after root has reviewed current resources and the actor-LR comparison has finished')
    args=parser.parse_args()
    print(json.dumps(dict(status='PREPARED_NOT_RUN' if not args.execute else 'EXPLICIT_EXECUTION_REQUEST',
        planned_episodes=32,workers=1,device='cpu',command=shlex.join(COMMAND),out=str(OUT)),indent=2),flush=True)
    if not args.execute: return
    if OUT.exists(): raise FileExistsError('Output already exists: inspect/reuse its evidence; do not silently repeat the diagnostic')
    for path,expected in ((PARENT,PARENT_SHA),(CHECKPOINT,CHECKPOINT_SHA),(DEV/'manifest.json',MANIFEST_SHA)):
        if sha(path)!=expected: raise RuntimeError(f'Fixed input identity changed: {path}')
    manifest=json.loads((DEV/'manifest.json').read_text())
    assert manifest['split']=='dev'
    selected=[]
    for group in manifest['groups']:
        if group['group'] in ('6_3','9_4'):
            for entry in group['scenes'][:4]:
                if sha(DEV/entry['path'])!=entry['sha256']: raise RuntimeError('Frozen dev scene changed')
                selected.append(dict(group=group['group'],**entry))
    assert len(selected)==8
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[key]='1'
    sys.path.insert(0,str(PROJECT))
    OUT.mkdir()
    protocol=dict(schema='v12-fixed-endpoint-multi-mechanism-v1',split='dev',partial=True,
        formal_evaluation=False,main_acceptance_eligible=False,mechanism_comparison_only=True,
        controller_origin='original main attempt002 fusion73 terminal 400000-step inference snapshot; not best or diagnostic fork',
        expected_checkpoint_sha256=CHECKPOINT_SHA,parent_full_checkpoint_sha256=PARENT_SHA,
        parent_full_checkpoint_deserialized=False,checkpoint_kind='inference_only',
        dev_manifest_sha256=MANIFEST_SHA,selected_scenes=selected,methods=METHODS,
        efficacy_calibration=None,planning_estimator='uncalibrated placeholder; no calibration is performed',
        comparator='results/v12/dev/multi_interface_attempt002: different seed/checkpoint and historical execution layer; not a causal training-step ablation',
        command=COMMAND,started_at_utc=datetime.now(timezone.utc).isoformat())
    (OUT/'diagnostic_protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    began=time.monotonic()
    with (OUT/'evaluate_cli.log').open('w') as log:
        result=subprocess.run(COMMAND,cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT,check=False)
    (OUT/'cli_exit.json').write_text(json.dumps(dict(returncode=result.returncode,
        wall_seconds=time.monotonic()-began,ended_at_utc=datetime.now(timezone.utc).isoformat()),indent=2)+'\n')
    if result.returncode: raise SystemExit(result.returncode)
    audit_evidence()

if __name__=='__main__': main()
