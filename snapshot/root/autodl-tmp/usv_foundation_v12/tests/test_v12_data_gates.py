"""Ten bounded evidence-contract checks; synthetic rows are never experiment data."""
import copy
import json
from pathlib import Path
import numpy as np
import pytest
from data.acquisition import (natural_contexts, select_natural_design,
                              validate_sampling_weight, unchanged_natural_scene)
from data.scenarios import benchmark_scenes
from data.records import validate_cost_record, validate_efficacy_record

ROOT = Path(__file__).resolve().parents[1]


def sources():
    return list(benchmark_scenes(ROOT / "data/benchmarks_v12/train", ["6_1"]))


def test_exact_population_and_outcome_blind_sampling(tmp_path, monkeypatch):
    selected = select_natural_design(sources())
    assert len(selected) == 4000
    assert len({(r['source_scene']['id'], r['sampling_design']['final_count'], r['sampling_design']['context_id']) for r in selected}) == 4000
    assert sum(r['sampling_design']['planned_reinforcement'] for r in selected) == 1500
    for row in selected:
        validate_sampling_weight(dict(sampling_design=row['sampling_design'], sampling_weight=1.))
    partial = select_natural_design(sources(), states=240, tier_proposal={'low': .25, 'medium': .25, 'high': .5})
    for row in partial:
        validate_sampling_weight(dict(sampling_design=row['sampling_design'], sampling_weight=row['sampling_design']['sampling_weight']))
    assert any(r['sampling_design']['sampling_weight'] != 1 for r in partial)

    # Only synthetic contract records: no World/controller/physical future.
    # All expected state IDs exist before collection, and each candidate grid
    # exists before outcomes. A marker or candidate cannot disappear at merge.
    from data import collecting
    from data.records import atomic_json, canonical_json, file_sha256
    monkeypatch.setattr(collecting, 'worker_init', lambda: None)
    out = tmp_path/'complete_grid'
    definition = dict(schema='usv-ch4-rollout-v1', states=2, split='train', scenario_dataset=tmp_path/'source')
    fingerprint, _ = collecting.prepare_collection(out, definition, None)
    manifest_time = (out/'manifest.json').stat().st_mtime_ns
    assert collecting.prepare_collection(out, definition, None)[0] == fingerprint
    assert (out/'manifest.json').stat().st_mtime_ns == manifest_time
    candidates = [dict(pi=pi, lambdas=[value]*3, horizon_H_s=20.)
                  for pi, value in [([0,1,2], 0.), ([1,2,0], 1.)]]
    prepared = []
    for index in range(2):
        name = f'state-{index:06d}'
        identity = collecting.declare_candidate_plan(out, name, fingerprint, f'hash-{index}', candidates)
        plan_time = (out/identity['candidate_plan']).stat().st_mtime_ns
        # Interrupted before any complete marker: reuse, never rewrite/trim.
        assert collecting.completed_sample(out, name, fingerprint) is None
        assert collecting.declare_candidate_plan(out, name, fingerprint, f'hash-{index}', candidates) == identity
        assert (out/identity['candidate_plan']).stat().st_mtime_ns == plan_time
        with pytest.raises(ValueError, match='resume candidate plan differs'):
            collecting.declare_candidate_plan(out, name, fingerprint, f'hash-{index}', candidates[:1])
        rows = [dict(state_id=name, run_fingerprint=fingerprint, state_hash_before=f'hash-{index}',
                     **candidate, **identity) for candidate in candidates]
        with pytest.raises(ValueError, match='complete pre-rollout candidate set'):
            collecting.finish_sample(out, name, fingerprint, rows[:1])
        prepared.append((name, rows))
    name, rows = prepared[0]
    collecting.finish_sample(out, name, fingerprint, rows)
    summary = collecting.collect_jobs(None, [], 1, out)
    assert summary['attempt_accounting']['complete'] is False
    with pytest.raises(ValueError, match='collection is incomplete'):
        collecting.collection_integrity(out, require_complete=True)
    name, rows = prepared[1]
    collecting.finish_sample(out, name, fingerprint, rows)
    summary = collecting.collect_jobs(None, [], 1, out)
    assert summary['attempt_accounting']['complete'] is True
    assert collecting.collection_integrity(out, require_complete=True, verify_aggregate=True)[0]['expected_states'] == 2
    # Dropping a whole state and regenerating a consistent aggregate cannot
    # turn missing/low-variance/non-nearby outcomes into completed evidence.
    marker_path = out/'samples/state-000000.complete.json'
    retained_marker = marker_path.read_bytes()
    marker_path.unlink()
    assert not collecting.collect_jobs(None, [], 1, out)['attempt_accounting']['complete']
    with pytest.raises(ValueError, match='collection is incomplete'):
        collecting.collection_integrity(out, require_complete=True, verify_aggregate=True)
    marker_path.write_bytes(retained_marker)
    # Even updating a shortened sample's count/hash cannot defeat its plan.
    sample_path = out/'samples/state-000000.jsonl'
    sample_path.write_bytes(canonical_json(prepared[0][1][0]))
    marker = json.loads(retained_marker)
    marker.update(count=1, sha256=file_sha256(sample_path))
    atomic_json(marker_path, marker)
    with pytest.raises(ValueError, match='complete pre-rollout candidate set'):
        collecting.collection_integrity(out, require_complete=True)
    # Legacy/unbound outcomes are readable elsewhere but cannot be retrofitted
    # with a supposedly prospective plan or manifest for formal acceptance.
    orphan = tmp_path/'orphan'
    orphan_fingerprint, _ = collecting.prepare_collection(orphan, definition, None)
    (orphan/'samples').mkdir()
    (orphan/'samples/state-000000.jsonl').write_text('{}\n')
    with pytest.raises(ValueError, match='cannot reconstruct a missing candidate plan'):
        collecting.declare_candidate_plan(orphan, 'state-000000', orphan_fingerprint, 'hash', candidates)
    (orphan/'manifest.json').unlink()
    with pytest.raises(FileExistsError, match='missing prospective manifest'):
        collecting.prepare_collection(orphan, definition, None)


@pytest.fixture(scope='module')
def measured_ch5(tmp_path_factory):
    from scripts.collect_ch5_efficacy_data import collect_state
    from data.collecting import prepare_collection
    out = tmp_path_factory.mktemp('natural_ch5')
    fingerprint, _ = prepare_collection(out, dict(schema='usv-ch5-efficacy-v1', states=1, split='train'), None)
    item = next(r for r in select_natural_design(sources()) if r['sampling_design']['final_count'] == 4 and r['sampling_design']['context_id'] == 1)
    job = dict(out=str(out), index=0, seed=item['source_scene']['seed'], **item,
               fingerprint=fingerprint, checkpoint=None, checkpoint_sha256=None,
               baseline='Boids', split='train', sampling_protocol='natural-landmarks-v12')
    result = collect_state(job)
    row = json.loads((out/'samples/state-000000.jsonl').read_text().splitlines()[0])
    return out, job, result, row


def test_natural_future_real_midtask_reinforcement(measured_ch5):
    out, job, result, row = measured_ch5
    import jsonschema
    jsonschema.validate(row,json.loads((ROOT/'data/ch5_efficacy.schema.json').read_text()))
    validate_efficacy_record(row)
    assert row['snapshot_time_s'] > 0 and row['midtask_reinforcement']
    assert row['right_censored'] is False and row['source_deadline_s'] == job['source_scene']['targets'][0]['deadline']
    with np.load(out/row['warmup_trajectory']) as warm, np.load(out/row['trajectory']) as future:
        assert np.array_equal(warm['state'][-1], future['state'][0])
        assert future['time'][-1] > future['time'][0]
    assert result['count'] == 1


def test_unavailable_landmark_retains_terminal_evidence(tmp_path, measured_ch5):
    from scripts.collect_ch5_efficacy_data import collect_state
    from data.collecting import prepare_collection
    fingerprint, _ = prepare_collection(tmp_path, dict(schema='usv-ch5-efficacy-v1', states=2, split='train'), None)
    job = copy.deepcopy(measured_ch5[1])
    # Deliberately unreachable registered landmark tests the failure ledger only.
    job.update(out=str(tmp_path), index=1, fingerprint=fingerprint)
    job['sampling_design'].update(stage='early', warmup_s=1000., landmark_cap_s=1000.)
    result = collect_state(job)
    assert result['status'] == 'unavailable' and result['count'] == 0
    assert result['details']['rewound_to_preterminal'] is False
    assert (tmp_path/result['details']['trajectory']).is_file()


def test_role_aligned_external_coalition_rollout(tmp_path):
    from scripts.collect_ch4_rollout_data import collect_state
    from data.collecting import prepare_collection
    fingerprint, _ = prepare_collection(tmp_path, dict(schema='usv-ch4-rollout-v1', states=5, split='train'), None)
    job = dict(out=str(tmp_path), index=4, seed=28150101, split='train', checkpoint=None,
               checkpoint_sha256=None, baseline='Boids', fingerprint=fingerprint,
               warmup_times=[0.], pi_count=2, random_pi_count=1, random_lambda_vectors=0, lambda_grid=[0., 1.], horizon=.4)
    result = collect_state(job)
    rows = [json.loads(line) for line in (tmp_path/'samples/state-000004.jsonl').read_text().splitlines()]
    assert result['count'] >= 4
    for row in rows:
        import jsonschema
        jsonschema.validate(row,json.loads((ROOT/'data/ch4_rollout.schema.json').read_text()))
        validate_cost_record(row)
        assert row['external_context']['active_external_coalitions']
        assert row['state_hash_before'] == row['state_hash_after']
        assert row['physics_steps'] > 0


def test_semantics_reject_deadline_censor_and_incorrect_weights(measured_ch5):
    row = measured_ch5[-1]
    changed = copy.deepcopy(row); changed['source_deadline_s'] += 1
    with pytest.raises(ValueError): validate_efficacy_record(changed)
    changed = copy.deepcopy(row); changed['right_censored'] = True
    with pytest.raises(ValueError): validate_efficacy_record(changed)
    changed = copy.deepcopy(row); changed['sampling_weight'] = 2.
    with pytest.raises(ValueError): validate_efficacy_record(changed)
    configured = copy.deepcopy(measured_ch5[1]['source_scene']); configured['targets'][0]['deadline'] += 1
    with pytest.raises(ValueError): unchanged_natural_scene(measured_ch5[1]['source_scene'], configured)
    from scripts.build_foundation_report import validate_formal_data_controller
    from scheduling.execution import EXECUTION_POLICY_VERSION
    with pytest.raises(ValueError): validate_formal_data_controller({'baseline':'Boids','checkpoint_sha256':'1'*64},{'1'*64})
    with pytest.raises(ValueError): validate_formal_data_controller({'baseline':'ARBoids','checkpoint_sha256':'2'*64},{'1'*64})
    formal={'baseline':'ARBoids','checkpoint_sha256':'1'*64,'execution_policy':EXECUTION_POLICY_VERSION}
    validate_formal_data_controller(formal,{'1'*64})
    from data.records import validate_execution_policy
    with pytest.raises(ValueError): validate_execution_policy(formal,{'execution_policy':'old-unrecorded-layer'})
    missing=copy.deepcopy(row);missing.pop('execution_policy')
    with pytest.raises(ValueError): validate_efficacy_record(missing)
    # A false active override must fail; equal-valued idle actions still count
    # as an actual transfer of execution ownership, not a numerical change.
    from scripts.audit_release_evidence import audit_idle_execution
    assignments=np.array([[0,0,0,-1]])
    policy=np.zeros((1,4,2))
    arrays={'policy_action':policy,'idle_override':np.array([[False,False,False,True]]),'fusion_active':assignments>=0,
            'raw_action':np.zeros((2,4,2)),'status':np.array([['ENGAGED','ENGAGED','ENGAGED','IDLE']]*2)}
    receipt={'execution_policy':EXECUTION_POLICY_VERSION,'idle_override_vessel_steps':1}
    assert audit_idle_execution(receipt,arrays,assignments)==1
    bad=copy.deepcopy(arrays);bad['idle_override'][0,0]=True
    with pytest.raises(ValueError): audit_idle_execution(receipt,bad,assignments)
    bad=copy.deepcopy(arrays);bad['raw_action'][1,0,0]=.01
    with pytest.raises(ValueError): audit_idle_execution(receipt,bad,assignments)


def test_information_checks_reject_constant_state_and_censoring():
    from data.quality import cost_information, efficacy_information
    rows = [dict(run_fingerprint='unit', state_hash_before='same', pi=list(range(3)), lambdas=[i]*3,
                 horizon_H_s=1., J=1., feasible=True, components={'safety': .02}, m=3,
                 external_context={'nearby_active_external_coalition': True}) for i in (0., 1.)]
    assert not cost_information(rows, minimum_count=2)['checks']['within_state_configuration_variance']
    # Nonuniform proposal: raw label balance and reference-conditional risk
    # deliberately answer different questions. Do not move the 12-45% gate.
    selected = select_natural_design(sources(), states=240, tier_proposal={'low': .25, 'medium': .25, 'high': .5})
    low = max((r for r in selected if r['source_scene']['design']['difficulty'] == 'low'),
              key=lambda r: r['sampling_design']['sampling_weight'])
    high = next(r for r in selected if r['source_scene']['design']['difficulty'] == 'high')
    labels = []
    for index, (item, failure) in enumerate([(low, True), (high, False), (high, False)]):
        labels.append(dict(run_fingerprint='unit', state_hash_before=f'synthetic-{index}',
            safe_target_confirmation=not failure, observed_task_failure=failure,
            added_member_ids=[], snapshot_time_s=0., physics_steps=1, members_after=3,
            difficulty=item['source_scene']['design']['difficulty'], hold_fraction=0., future_horizon_s=10.,
            right_censored=False, label_status='deadline_failure' if failure else 'safe_confirmation',
            sampling_protocol='natural-landmarks-v12', source_deadline_s=10., target_spec={'deadline':10.},
            sampling_design=item['sampling_design'], sampling_weight=item['sampling_design']['sampling_weight'],
            source_scene_sha256=item['source_scene_sha256'], future_reason='timeout' if failure else 'safe_success'))
    summary = efficacy_information(labels, minimum_count=1)
    assert summary['right_censored_count'] == 0
    assert summary['status'] == 'FAIL'  # three contract fixtures are not a research dataset
    assert summary['checks']['failure_or_censoring_fraction'] and summary['raw_label_failure_fraction'] == pytest.approx(1/3)
    expected = np.average([1,0,0], weights=[r['sampling_weight'] for r in labels])
    assert expected > .45 and summary['weighted_reference_conditional_failure_fraction'] == pytest.approx(expected)
    assert summary['unique_source_case_count'] == 2
    assert summary['population_risk_is_real_world_prevalence'] is False
    assert 'conditional on an observable' in summary['reference_population']


def test_paired_bootstrap_counts_scene_units_not_repeated_scales():
    from data.foundation_gates import paired_superiority
    rows = []
    for scene in range(30):
        for seed in (41, 73, 109):
            for m in (3,4,5,6):
                for method, elapsed in [('ARBoids', 10.), ('Boids', 20.)]:
                    rows.append(dict(mode='single', scene_seed=scene, scene_sha256=f'{m}-{scene}', trained_seed=seed,
                                     group=f'{m}_1', method=method, reason='safe_success', elapsed_s=elapsed, makespan_s=elapsed, safe_success=True))
    result = paired_superiority(rows, 'ARBoids', 'Boids')
    assert result['passed'] and result['independent_scene_units'] == 30
    assert not paired_superiority(rows, 'ARBoids', 'SAC')['passed']
    # Counterexample: different numbers of successes per training seed make a
    # pooled episode-time comparison falsely look much faster at larger size.
    # These synthetic outcomes use only train-library metadata, never eval.
    from data.foundation_gates import paired_high_capability
    from scripts.build_foundation_report import load_high_subset_library, high_capability_table
    frozen = load_high_subset_library(ROOT/'data/benchmarks_v12/train', set())
    high_ids = sorted(seed for seed, case in frozen['3_1'].items() if case['target_tier']=='high')
    assert len(high_ids) > 10
    synthetic = []
    for m in (3,4,5,6):
        for seed_index, trained_seed in enumerate((41,73,109)):
            successes = ([5,10,len(high_ids)] if m != 5 else [len(high_ids),10,5])[seed_index]
            duration = (10.,20.,30.)[seed_index]
            for scene_seed, case in frozen[f'{m}_1'].items():
                safe = case['target_tier'] != 'high' or high_ids.index(scene_seed) < successes
                synthetic.append(dict(mode='single',method='ARBoids',group=f'{m}_1',trained_seed=trained_seed,
                    scene_seed=scene_seed,scene_sha256=case['sha256'],difficulty=case['target_tier'],
                    target_difficulties=[case['target_tier']],safe_success=safe,
                    reason='safe_success' if safe else 'timeout',makespan_s=duration if safe else None))
    high = paired_high_capability(synthetic, frozen)
    assert high['passed'] and high['paired_subset_audit']['independent_high_case_count'] == len(high_ids)
    assert high['equal_seed_by_size'][3]['success_time_s']['mean'] == high['equal_seed_by_size'][5]['success_time_s']['mean'] == 20.
    assert high['equal_seed_by_size'][3]['success_time_s']['std'] == 10.
    assert high['pooled_episode_appendix']['5_1']['time'] < .85*high['pooled_episode_appendix']['3_1']['time']
    table = '\n'.join(high_capability_table({'status':'FAIL','high_tier':high}))
    assert '|3_1|41|' in table and '20.000 ± 10.000' in table
    inconsistent = copy.deepcopy(synthetic)
    inconsistent[0]['target_difficulties'] = ['incorrect']
    assert not paired_high_capability(inconsistent, frozen)['passed']
    assert not paired_high_capability(synthetic[1:], frozen)['passed']


def test_missing_interfaces_and_evidence_fail_closed(tmp_path):
    from data.foundation_gates import grouped_acceptance, MANDATORY_GROUPS
    gates = grouped_acceptance({}, {}, release_ready=False)
    assert set(gates) == set(MANDATORY_GROUPS) and len(gates) == 7
    assert all(row['status'] != 'PASS' for row in gates.values())
    # Synthetic serialization/contract fixtures, never measured episodes.
    # A saved control interval may hide more than one geometric hold reset.
    from types import SimpleNamespace
    from evaluate_foundation import _terminal_evidence
    from data.records import atomic_npz, canonical_json
    from scripts.audit_release_evidence import audit_terminal_evidence
    source=SimpleNamespace(last_collision=None,hold_resets=np.array([2],dtype=np.int64))
    captured=_terminal_evidence(source)
    source.hold_resets[0]=9
    assert captured=={'terminal_collision':None,'hold_reset_counts':[2]}
    arrays=dict(time=np.array([0.,.2,.4]),hold=np.array([[0.],[.1],[0.]]),
                confirmed=np.zeros((3,1),dtype=bool),state=np.zeros((3,3,6)),
                target_pos=np.full((3,1,2),10.),assignments=np.zeros((3,3),dtype=int),
                r_safe=np.asarray(2.),hold_reset_counts=np.array([[0],[0],[2]],dtype=np.int64),
                terminal_collision=np.asarray('null'))
    arrays['state'][:,1,0]=2.5;arrays['state'][:,2,1]=4.
    record=dict(reason='timeout',minimum_separation=2.5,**captured)
    path=tmp_path/'physical_counter_contract.npz';atomic_npz(path,**arrays)
    with np.load(path,allow_pickle=False) as stored:roundtrip={name:stored[name] for name in stored.files}
    assert audit_terminal_evidence(record,roundtrip,required=True)['visible_zero_reset_lower_bound']==[1]
    legacy_record={k:v for k,v in record.items() if k not in {'terminal_collision','hold_reset_counts'}}
    legacy_arrays={k:v for k,v in arrays.items() if k not in {'terminal_collision','hold_reset_counts'}}
    assert not audit_terminal_evidence(legacy_record,legacy_arrays)['complete']
    with pytest.raises(ValueError,match='missing direct physical evidence'):
        audit_terminal_evidence(legacy_record,legacy_arrays,required=True)
    for incorrect in (np.zeros((3,1),dtype=int),np.array([[0],[0],[-1]]),np.array([[0.],[0.],[2.]])):
        with pytest.raises(ValueError):audit_terminal_evidence(record,{**arrays,'hold_reset_counts':incorrect},required=True)
    with pytest.raises(ValueError):audit_terminal_evidence({**record,'hold_reset_counts':[True]},arrays,required=True)
    collision=dict(time=.4,reason='intra_collision',first=0,second=1,distance=1.5,simultaneous_count=1)
    source.last_collision=copy.deepcopy(collision)
    copied=_terminal_evidence(source)
    source.last_collision['first']=2
    assert copied['terminal_collision']==collision
    import jsonschema
    schema=json.loads((ROOT/'data/evaluation.schema.json').read_text())
    jsonschema.validate(collision,schema['properties']['terminal_collision'])
    with pytest.raises(jsonschema.ValidationError):jsonschema.validate([True],schema['properties']['hold_reset_counts'])
    collision_record=dict(reason='intra_collision',minimum_separation=1.5,terminal_collision=collision,hold_reset_counts=[0])
    collision_arrays={**arrays,'hold_reset_counts':np.zeros((3,1),dtype=int),
                      'terminal_collision':np.asarray(canonical_json(collision).decode().strip())}
    audited=audit_terminal_evidence(collision_record,collision_arrays,required=True)
    assert audited['collision_clear_excluded_targets']==[0] and audited['visible_zero_reset_lower_bound']==[0]
    # Swept collision distance need not equal (or cross the limit at) the
    # saved terminal endpoint; IDs and physical substep evidence remain exact.
    assert arrays['state'][-1,1,0] > float(arrays['r_safe'])
    for field,value in (('time',.3),('second',0),('distance',2.1),('simultaneous_count',0),('reason','target_collision')):
        bad={**collision,field:value}
        with pytest.raises(ValueError):
            audit_terminal_evidence({**collision_record,'terminal_collision':bad},
                {**collision_arrays,'terminal_collision':np.asarray(canonical_json(bad).decode().strip())},required=True)
    with pytest.raises(ValueError):audit_terminal_evidence(collision_record,{**collision_arrays,'terminal_collision':np.asarray('null')},required=True)
    assert audited['full_substep_trajectory'] is False
    # These are in-memory contract fixtures, not measured training evidence.
    # Use the actual trainer's receipt format as an independent reference.
    from control.train import empirical_plateau
    from scripts.build_foundation_report import measured_plateau
    config=dict(plateau_window=5,plateau_min_steps=140000,plateau_min_updates=60000,
                plateau_success_threshold=.6,plateau_max_collision_rate=.06,plateau_success_span=.08,
                plateau_return_rtol=.10,plateau_time_rtol=.12)
    history=[dict(event='validation',step=100000+i*10000,SAC_updates=40000+i*5000,
                  episodes=1,successes=1,collisions=0,timeouts=0,safe_completion_rate=1.,
                  success_mean_completion_s=20.,mean_return=10.,final_curriculum=True) for i in range(5)]
    plateau=empirical_plateau(history,config)
    selection=dict(checkpoint='stable_best.pt',validation=history[0],plateau_window=plateau,
                   criterion='success, fewer collisions, shorter successful time')
    validations=[{**row,'records':[{'reason':'safe_success'}],
                  'empirical_plateau':empirical_plateau(history[:index+1],config)} for index,row in enumerate(history)]
    run=dict(seed=41,config=config,validation=validations,selection=selection,
             selection_checkpoint_identity=dict(step=100000,validation_checkpoint_sha256='1'*64,stable_checkpoint_sha256='1'*64),
             summary=dict(step=140000,SAC_updates=60000,validation_history=history,empirical_plateau=plateau,
                          stable_selection=selection,selected_checkpoint='stable_best.pt',stopping_reason='empirical_plateau_criterion'))
    assert measured_plateau(run)['status']=='PASS'  # winner may precede minima; window endpoint may not
    short=copy.deepcopy(run);short['validation'][-1]['step']=139999
    assert measured_plateau(short)['checks']['minimum_rl_steps'] is False
    undertrained=copy.deepcopy(run);undertrained['validation'][-1]['SAC_updates']=59999
    assert measured_plateau(undertrained)['checks']['minimum_rl_updates'] is False
    inflated=copy.deepcopy(run);inflated['summary']['SAC_updates']=60001
    assert measured_plateau(inflated)['checks']['summary_matches_last_validation'] is False
    changed_selection=copy.deepcopy(run);changed_selection['selection']['criterion']='unrecorded choice'
    assert measured_plateau(changed_selection)['checks']['summary_and_selection_match_replayed_choice'] is False
    changed_snapshot=copy.deepcopy(run);changed_snapshot['selection_checkpoint_identity']['stable_checkpoint_sha256']='2'*64
    assert measured_plateau(changed_snapshot)['checks']['selected_snapshot_matches_validation'] is False


def test_main_origin_binds_event_scheduler_source(tmp_path, monkeypatch):
    """Training and release must bind the same physical/event source universe."""
    import hashlib
    from scripts import full_foundation as pipeline
    monkeypatch.setattr(pipeline, 'ROOT', tmp_path)
    digest = lambda value: hashlib.sha256(json.dumps(value, sort_keys=True,
        separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf8')).hexdigest()
    core = {}
    for folder in ('env', 'control', 'scheduling'):
        path = tmp_path / folder / 'module.py'
        path.parent.mkdir()
        path.write_text('# isolated test source\n', encoding='utf8')
        core[path.relative_to(tmp_path).as_posix()] = pipeline.file_sha256(path)
    libraries = {}
    for split in ('train', 'dev', 'eval'):
        path = tmp_path / f'data/benchmarks_v12/{split}/manifest.json'
        path.parent.mkdir(parents=True)
        path.write_text('{}\n', encoding='utf8')
        libraries[split] = pipeline.file_sha256(path)
    directory = tmp_path / 'run'
    directory.mkdir()
    initial = {'training_source_sha256': core}
    request = {'seed': 41, 'policy_mode': 'fusion'}
    for name, value in (('config', initial), ('requested_config', request)):
        (directory / f'{name}.json').write_text(json.dumps(value), encoding='utf8')
    origin = dict(schema='usv-training-origin-v1', experiment_role='main', policy_mode='fusion',
                  seed=41, core_source_sha256=core, initial_settings=initial, library_digests=libraries,
                  requested_config=request, requested_config_sha256=digest(request))
    saved = {'run_origin': origin, 'config': initial}
    provenance = dict(mode='fusion', seed=41, library_digests=libraries,
                      requested_config_sha256=pipeline.file_sha256(directory / 'requested_config.json'))
    summary = {'run_origin_sha256': digest(origin)}
    assert pipeline.validate_main_origin(directory, saved, provenance, summary) == digest(origin)
    (tmp_path / 'scheduling/module.py').write_text('# changed scheduler\n', encoding='utf8')
    with pytest.raises(ValueError, match='immutable original source'):
        pipeline.validate_main_origin(directory, saved, provenance, summary)


def test_main_checkpoint_path_survives_source_audit(tmp_path, monkeypatch):
    """Synthetic loader fixture: source audit must not overwrite the policy path."""
    from control import sac
    from scripts import averaged_policy_evidence, full_foundation as pipeline
    monkeypatch.setattr(pipeline, 'ROOT', tmp_path)
    source_hashes = {}
    for relative in ('env/dynamics.py', 'control/sac.py', 'control/train.py', 'scheduling/base.py'):
        source = tmp_path / relative
        source.parent.mkdir(exist_ok=True)
        source.write_text('# synthetic source identity\n', encoding='utf8')
        source_hashes[relative] = pipeline.file_sha256(source)
    expected = {}
    for mode, baseline in (('fusion', 'ARBoids'), ('sac', 'SAC')):
        directory = tmp_path / f'{mode}_seed_41'
        directory.mkdir()
        summary = dict(empirical_plateau={'met': True}, stable_selection={'criterion': 'fixture'},
                       selected_checkpoint='stable_best.pt', bc_updates=0, bc_env_steps=0)
        provenance = dict(foundation_version=pipeline.VERSION, run_role='main',
                          source_sha256=source_hashes)
        for name, value in (('summary', summary), ('provenance', provenance), ('config', {})):
            (directory / f'{name}.json').write_text(json.dumps(value), encoding='utf8')
        path = directory / 'stable_best.pt'
        path.write_bytes(b'synthetic isolated loader fixture')
        expected[mode] = path
    loaded = []
    def load(path):
        matches = [mode for mode, selected in expected.items() if path == selected]
        assert len(matches) == 1, 'The loader received source code instead of the selected policy'
        mode = matches[0]
        loaded.append(path)
        return dict(config=dict(seed=41, policy_mode=mode, baseline='ARBoids' if mode == 'fusion' else 'SAC'),
                    training={'updates': 1}, format='marine-foundation-sac-v3', width=512)
    monkeypatch.setattr(sac, 'read_checkpoint', load)
    monkeypatch.setattr(pipeline, 'validate_main_origin', lambda *args: 'synthetic-origin')
    weights, metadata = pipeline.main_checkpoints(tmp_path, [41])
    assert weights == {(mode, 41): path.resolve() for mode, path in expected.items()}
    assert all(row['training_directory'] == str(tmp_path / f"{row['role']}_seed_41") for row in metadata)
    # Cover the distinct, already verified derived-policy path through the same audit.
    for mode in expected:
        directory = tmp_path / f'{mode}_seed_41'
        (directory / 'config.json').write_text(json.dumps({'observer_protocol': {'fixture': True}}))
        derived = directory / 'averaged_checkpoints/final_actor_mean.pt'
        derived.parent.mkdir()
        derived.write_bytes(b'synthetic derived loader fixture')
        expected[mode] = derived
    monkeypatch.setattr(averaged_policy_evidence, 'verify_final_average',
                        lambda directory: {'path': str(expected[directory.name.split('_seed_')[0]])})
    weights, metadata = pipeline.main_checkpoints(tmp_path, [41])
    assert weights == {(mode, 41): path.resolve() for mode, path in expected.items()}
    assert all(row['training_directory'] == str(tmp_path / f"{row['role']}_seed_41") for row in metadata)
    assert len(loaded) == 4


def test_parameter_mean_cannot_hide_tampering_or_an_unfinished_run(tmp_path):
    import torch
    from scripts.averaged_policy_evidence import RULE, verify_parameter_mean, verify_final_average
    from scripts.build_foundation_report import measured_plateau
    sources = [{'weight':torch.tensor([float(i), -float(i)])} for i in range(1,6)]
    verify_parameter_mean(sources, {'weight':torch.tensor([3., -3.])})
    with pytest.raises(ValueError, match='differs from the fixed arithmetic mean'):
        verify_parameter_mean(sources, {'weight':torch.tensor([3.1, -3.])})
    with pytest.raises(ValueError, match='Incomplete five-Actor'):
        verify_parameter_mean(sources[:4], {'weight':torch.tensor([3., -3.])})
    observer = dict(final_selection_rule=RULE, actor_average_window=5, actor_snapshot_every=10000,
                    actor_average_validation_every=20000)
    config = dict(observer_protocol=observer, steps=1200000, early_stop_plateau=False)
    # Explicit synthetic unit fixture, not an experimental artifact: a strong
    # intermediate point must never qualify as the registered final policy.
    for name, value in (('config',config), ('summary',{'step':200000,'SAC_updates':98001}),
                        ('averaged_policy_summary',{'step':200000,'RL_updates':98001,'policy_rule':observer})):
        (tmp_path/f'{name}.json').write_text(json.dumps(value), encoding='utf8')
    with pytest.raises(ValueError, match='Completed original budget'):
        verify_final_average(tmp_path)
    run = dict(config=config, summary={'empirical_plateau':{'met':True}}, seed=41,
               derived_policy_error={'status':'FAIL','error':'unfinished final window'})
    assert measured_plateau(run)['status'] == 'FAIL'


def test_package_requires_all_seven_gates(tmp_path):
    from scripts.package_foundation import REQUIRED_GATES, VERSION
    from data.foundation_gates import MANDATORY_GROUPS
    assert VERSION == 'v1.2-foundation' and REQUIRED_GATES == set(MANDATORY_GROUPS)


def test_junit_counts_enforce_lean_suite_and_zero_skips(tmp_path):
    from scripts.check_foundation import junit_counts
    path = tmp_path/'pytest-junit.xml'
    path.write_text('<testsuite>'+''.join('<testcase name="t%d" />' % i for i in range(50))+'</testsuite>')
    assert junit_counts(path)['lean_gate_passed']
    path.write_text(path.read_text().replace('<testcase name="t0" />', '<testcase name="t0"><skipped/></testcase>'))
    assert not junit_counts(path)['lean_gate_passed']
