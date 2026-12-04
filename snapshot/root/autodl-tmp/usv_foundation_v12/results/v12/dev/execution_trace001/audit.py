"""Read-only source/evidence helpers; explicitly not a main release audit."""
from pathlib import Path
import hashlib,json,sys,traceback
import numpy as np
project=Path('/root/autodl-tmp/usv_foundation_v12');sys.path.insert(0,str(project))
from scripts.audit_release_evidence import EvidenceReader,audit_trajectory,audit_events,audit_idle_execution,audit_fusion
from data.records import validate_execution_policy
out=project/'results/v12/dev/execution_trace001'
protocol=json.loads((out/'diagnostic_protocol.json').read_text())
manifest=json.loads((out/'evaluation_manifest.json').read_text())
assert protocol['split']=='dev' and protocol['main_acceptance_eligible'] is False
assert manifest['definition']['partial'] is True
paths=list((out/'episodes').rglob('*.json'))
assert len(paths)==1
reader=EvidenceReader()
record=reader.json(out,str(paths[0].relative_to(out)),'actual_cli_diagnostic')
arrays=reader.npz(out,record['trajectory'],'actual_cli_diagnostic')
events=reader.jsonl(out,record['events'],'actual_cli_diagnostic')
assert record['scene_id']=='dev-9_4-29150000' and record['method']=='GenericALNS'
assert record['checkpoint_sha256']==protocol['expected_checkpoint_sha256']
baseline=project/'results/v12/dev/idle_standby_three_arm_v1/dev-9_4-29150000/idle_relative_velocity'
prior=json.loads((baseline/'result.json').read_text())
with np.load(baseline/'trajectory.npz',allow_pickle=False) as archive:
    original={k:archive[k] for k in archive.files}
comparisons={key:dict(shape_equal=arrays[key].shape==value.shape,dtype_equal=arrays[key].dtype==value.dtype,
                      bytes_equal=arrays[key].tobytes()==value.tobytes()) for key,value in original.items()}
physics_identical=all(all(v.values()) for v in comparisons.values())
terminals=dict(reason=record['reason']==prior['reason'],elapsed_s=record['elapsed_s']==prior['elapsed_s'],
               confirmed=record['confirmed_count']==prior['confirmed'],completion_times=record['completion_times']==prior['completion_times'],
               minimum_separation=record['minimum_separation']==prior['minimum_global_distance_m'],physics_steps=record['physics_steps']==prior['physics_steps'])
checks={};values={}
for name,callback in [('execution_policy_identity',lambda:validate_execution_policy(record,manifest['definition'])),
                      ('audit_trajectory',lambda:audit_trajectory(record,arrays))]:
    try:values[name]=callback();checks[name]={'passed':True}
    except Exception as exc:checks[name]={'passed':False,'error':f'{type(exc).__name__}: {exc}'}
post_dispatch=None
try:
    post_dispatch,reinforcements=audit_events(record,arrays,events)
    values['real_reinforcements']=reinforcements;checks['audit_events']={'passed':True}
except Exception as exc:checks['audit_events']={'passed':False,'error':f'{type(exc).__name__}: {exc}'}
if post_dispatch is not None:
    for name,callback in [('audit_idle_execution',lambda:audit_idle_execution(record,arrays,post_dispatch)),
                          ('audit_fusion',lambda:audit_fusion(record,arrays,post_dispatch))]:
        try:values[name]=callback();checks[name]={'passed':True}
        except Exception as exc:checks[name]={'passed':False,'error':f'{type(exc).__name__}: {exc}'}
    active=post_dispatch>=0
    before=arrays['policy_action'].astype(arrays['raw_action'].dtype)[active]
    submitted=arrays['raw_action'][1:][active]
    values['active_action_values']=int(active.sum())
    values['active_policy_to_raw_bytes_equal_after_dtype_promotion']=before.tobytes()==submitted.tobytes()
    values['idle_action_values']=int(arrays['idle_override'].sum())
    values['idle_raw_action_changed']=int(np.any(arrays['policy_action']!=arrays['raw_action'][1:],axis=2)[~active].sum())
source_unchanged=all(hashlib.sha256((project/k).read_bytes()).hexdigest()==v for k,v in protocol['source_sha256'].items())
receipt=dict(schema='v12-execution-cli-chain-audit-v1',scope='single old-checkpoint dev partial diagnostic',
             main_registry_acceptance='NOT_RUN: old aborted attempt001 checkpoint is not a selected main registry policy',
             formal_evaluation=False,source_unchanged=source_unchanged,source_sha256=protocol['source_sha256'],
             manifest_partial=manifest['definition']['partial'],execution_policy=record.get('execution_policy'),
             checkpoint_sha256=record['checkpoint_sha256'],physical_common_array_count=len(comparisons),
             physical_arrays_bitidentical=physics_identical,per_array_comparison=comparisons,
             terminal_fields_identical=terminals,checks=checks,values=values,
             result={k:record[k] for k in ('reason','elapsed_s','confirmed_count','n_targets','physics_steps','control_calls','minimum_separation','constraint_violations','idle_override_vessel_steps')},
             input_files=list(reader.files.values()),
             comparison_npz_sha256=hashlib.sha256((baseline/'trajectory.npz').read_bytes()).hexdigest())
(out/'execution_chain_audit.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps({k:v for k,v in receipt.items() if k not in ('per_array_comparison','input_files','source_sha256')},indent=2))
if not physics_identical or not all(terminals.values()) or not all(c['passed'] for c in checks.values()) or not source_unchanged:
    raise SystemExit(1)
