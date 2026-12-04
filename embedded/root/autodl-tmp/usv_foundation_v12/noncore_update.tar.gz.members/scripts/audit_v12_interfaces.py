"""Reconcile measured lean-test, smoke and main-training interface evidence.

This audit does not simulate new performance outcomes. Missing/stale evidence
is FAIL, and every scientific performance/data gate remains independently required.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse,ast,hashlib,json
from datetime import datetime,timezone
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def current_sources():
    values={p.relative_to(ROOT).as_posix():sha(p)
            for name in ('env','control','scheduling','data','tests','scripts')
            for p in sorted((ROOT/name).rglob('*.py'))}
    upstream=ROOT/'baselines/attention_upstream'
    for path in [*sorted(upstream.rglob('*.py')),upstream/'provenance.json']:
        values[path.relative_to(ROOT).as_posix()]=sha(path)
    return values


def audit(checks,training_root):
    checks=Path(checks).resolve(); directory=checks.parent
    document=read(checks); records={r['name']:r for r in document['checks']}
    errors=[]
    source=current_sources()
    if document.get('tested_source_sha256')!=source or document.get('source_unchanged_during_checks') is not True:
        errors.append('checks: executed source hashes do not bind the current unchanged source')
    for name in ('pytest','smoke'):
        r=records.get(name,{})
        path=directory/r.get('log','MISSING')
        if not (r.get('executed') is True and r.get('exit_code')==0 and path.is_file() and sha(path)==r.get('log_sha256')):
            errors.append(f'{name}: missing or unverified successful execution')
    test_record=records.get('pytest',{}); path=directory/test_record.get('junit','MISSING')
    passed=set();cases=[]
    if path.is_file() and sha(path)==test_record.get('junit_sha256'):
        cases=list(ET.parse(path).getroot().iter('testcase'))
        passed={r.get('name') for r in cases if not any(r.find(k) is not None for k in ('failure','error','skipped'))}
    if not (40<=len(cases)<=60 and len(passed)==len(cases)):
        errors.append('lean suite: require 40..60 unique all-passed runtime cases')
    def tested(*names):return all(name in passed for name in names)
    tree=ast.parse((ROOT/'env/safety.py').read_text())
    imports=[n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)]
    names={n.attr for n in ast.walk(tree) if isinstance(n,ast.Attribute)}
    names|={n.id for n in ast.walk(tree) if isinstance(n,ast.Name)}
    forbidden={'target_specs','advance_targets','advance_hulls','predict_actions','_screen'}
    decoupled=(imports==['dynamics'] and not (forbidden&names) and tested(
        'test_reactive_safety_code_has_no_target_dynamics_or_search',
        'test_safety_is_independent_of_hidden_target_parameters',
        'test_safety_does_not_solve_distant_future_encounters'))
    from env.safety import SafetyFilter
    horizon=SafetyFilter({}).horizon
    confirmed=tested('test_confirmed_target_exits_obstacles_and_task_set_immediately',
                     'test_completion_releases_all_members_at_same_physical_state_time',
                     'test_exited_target_is_absent_from_both_control_observations')
    purity=tested('test_pure_sac_observation_and_controller_never_call_boids',
                  'test_pure_sac_rejects_bc_and_updates_full_physical_network',
                  'test_small_real_sac_training_records_zero_bc_and_versioned_checkpoint',
                  'test_common_reward_has_no_hidden_slot_teacher')
    smoke_path=directory/'smoke/smoke.json'
    smoke=read(smoke_path) if smoke_path.exists() else {}
    smoke_record=records.get('smoke',{})
    if not (smoke_path.is_file() and smoke_record.get('smoke_json')=='smoke/smoke.json' and
            smoke_record.get('smoke_sha256')==sha(smoke_path)):
        errors.append('smoke: structured runtime receipt is not bound to successful execution')
    wrappers=smoke.get('attention_wrappers',{})
    receipts=wrappers.get('receipts',[])
    pins=read(ROOT/'baselines/attention_upstream/provenance.json')['sources']
    parameter_counts={'HeteroMRTA':2580480,'SADCHER':3298099}
    primary_files={'HeteroMRTA':'attention.py','SADCHER':'models/scheduler_network.py'}
    def published_network(receipt):
        family=receipt.get('family');backend=receipt.get('backend',{});pin=pins.get(family,{})
        return (family in pins and backend.get('source_revision')==pin.get('source_revision') and
            backend.get('source_url')==pin.get('source_url') and backend.get('files')==pin.get('files') and
            backend.get('published_configuration')==pin.get('published_configuration') and
            backend.get('width_configuration')==pin.get('published_configuration') and
            backend.get('parameter_count')==parameter_counts.get(family) and
            backend.get('backend_source_sha256')==pin.get('files',{}).get(primary_files.get(family),{}).get('sha256') and
            backend.get('execution')=='original_upstream_full_network_forward' and backend.get('training_steps')==0)
    wrapper_ok=(wrappers.get('passed') is True and wrappers.get('trained_policy_claim') is False and
                len(receipts)==2 and {r.get('family') for r in receipts}=={'HeteroMRTA','SADCHER'} and all(
                    r.get('full_network_forward_executed') is True and r.get('shared_validator')=='PASS' and
                    r.get('hard_constraint_violations')==0 and r.get('physical_steps',0)>0 and
                    published_network(r) and
                    r.get('training_status')=='untrained_smoke' for r in receipts))
    interfaces={
        'confirmed_target_exit':confirmed,
        'role_alignment':tested('test_role_zero_is_forward_clockwise_and_rotation_equivariant',
                                'test_role_frame_inverse_weights_and_previous_two_opt_candidates'),
        'complete_initial_wait_and_no_reinforcement':tested(
            'test_complete_initial_coalitions_wait_for_real_release_with_idle_triple',
            'test_no_reinforcement_differs_from_fixed_triples_and_keeps_active_members',
            'test_wait_events_measure_physical_time_and_dispatch_after_observed_release'),
        'nominal_state_deadlines_and_epsilon':tested(
            'test_nominal_cv_at_dispatch_and_active_deadline_reference_never_rolls_physics',
            'test_epsilon_lexical_tolerance_and_sa_use_same_preregistered_rule',
            'test_incremental_decode_matches_full_with_shared_members_and_reinforcement'),
        'attention_adapters_and_sensitivity':wrapper_ok and tested(
            'test_attention_full_upstream_networks_execute_physical_smoke_and_shared_masks',
            'test_sensitivity_freezing_is_immutable_and_records_parameters'),
        'actual_rollout_and_natural_data':(smoke.get('status')=='PASS' and
            smoke.get('exact_snapshot_repeated_rollout') is True and
            all(smoke.get('labels',{}).get(k,0)>0 for k in ('ch4','ch5'))),
    }
    training=[];pure_ok=True
    from control.sac import read_checkpoint,CHECKPOINT_FORMAT
    from control.observations import PURE_SAC_SCHEMA,FUSION_SCHEMA
    for mode in ('fusion','sac'):
        for seed in (41,73,109):
            folder=Path(training_root)/f'{mode}_seed_{seed}'
            try:
                summary=read(folder/'summary.json');config=read(folder/'config.json');provenance=read(folder/'provenance.json')
                selected=folder/summary['selected_checkpoint'];state=read_checkpoint(selected,memory_map=False)
                logs=[json.loads(line) for line in (folder/'train.jsonl').read_text().splitlines()]
                expected_schema=PURE_SAC_SCHEMA if mode=='sac' else FUSION_SCHEMA
                initial=[r for r in logs if r.get('event')=='initial_validation' and r.get('step')==0]
                assert provenance['run_role']=='main' and config['experiment_role']=='main'
                assert provenance['seed']==config['seed']==state['config']['seed']==seed
                assert provenance['mode']==config['policy_mode']==state['config']['policy_mode']==mode
                assert summary['foundation_version']=='v1.2-foundation' and summary['policy_mode']==mode
                assert state['format']==CHECKPOINT_FORMAT and state['width']==512
                assert state['observation_contract']['schema']==expected_schema
                assert state['training']['updates']>0 and summary['SAC_updates']>0
                assert initial and initial[0]['SAC_updates']==0
                expected_core={name:digest for name,digest in source.items()
                               if name.split('/')[0] in ('env','control')}
                assert config['training_source_sha256']==expected_core, 'stale or incomplete training core'
                assert state['config']['training_source_sha256']==expected_core, 'checkpoint/config core disagreement'
                origin=state['run_origin']
                assert origin['schema']=='usv-training-origin-v1' and origin['core_source_sha256']==expected_core
                assert origin['initial_settings']==config and origin['seed']==seed
                assert origin['policy_mode']==mode and origin['experiment_role']=='main'
                origin_digest=hashlib.sha256(json.dumps(origin,sort_keys=True,separators=(',',':'),
                    ensure_ascii=False,allow_nan=False).encode('utf-8')).hexdigest()
                assert summary['run_origin_sha256']==origin_digest, 'checkpoint and summary origins differ'
                manifests={split:sha(ROOT/f'data/benchmarks_v12/{split}/manifest.json')
                           for split in ('train','dev','eval')}
                assert provenance['library_digests']==origin['library_digests']==manifests
                if mode=='sac':
                    assert all(config.get(k,0)==0 for k in ('imitation_steps','imitation_updates','bc_updates'))
                    assert summary['bc_updates']==summary['bc_env_steps']==0
                    assert state['imitation_updates']==state['imitation_env_steps']==0
                    assert initial[0]['initialization_phase']=='random_initialization'
                    assert not any(r.get('event')=='rule_imitation' for r in logs)
                training.append(dict(mode=mode,seed=seed,checkpoint_sha256=sha(selected),
                    summary_sha256=sha(folder/'summary.json'),config_sha256=sha(folder/'config.json'),
                    actual_bc_updates=summary['bc_updates'],actual_rl_updates=summary['SAC_updates'],
                    observation_schema=expected_schema,source_matches=True))
            except (OSError,ValueError,KeyError,AssertionError) as exc:
                errors.append(f'{mode}/{seed}: {type(exc).__name__}: {exc}')
                if mode=='sac':pure_ok=False
    if len(training)!=6:errors.append('require all six independent main-training receipts')
    if len({r['checkpoint_sha256'] for r in training})!=len(training):
        errors.append('independent main runs cannot share a checkpoint identity')
    pure_ok=pure_ok and purity and len([r for r in training if r['mode']=='sac'])==3
    if not all(interfaces.values()):errors.append('one or more final interface contracts lack runtime evidence')
    if not (decoupled and horizon<=.5 and confirmed and pure_ok and purity):errors.append('anti-shortcut contract failed')
    return dict(schema='usv-v12-interface-audit-v1',passed=not errors,
        audited_at_utc=datetime.now(timezone.utc).isoformat(),safety_horizon=horizon,
        target_model_decoupled=decoupled,confirmed_exit=confirmed,pure_sac_zero_bc=pure_ok,
        feature_purity=purity,six_interfaces=interfaces,wrapper_smoke=wrapper_ok,
        actual_checks_sha256=sha(checks),training_receipts=training,errors=errors,
        source_sha256=source,
        scope='runtime interface/anti-shortcut evidence; no substitute for full empirical acceptance')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checks',type=Path,required=True);p.add_argument('--training-root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();result=audit(a.checks,a.training_root)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'passed':result['passed'],'errors':result['errors'],'out':str(a.out)}),flush=True)
    return int(not result['passed'])


if __name__=='__main__':raise SystemExit(main())
