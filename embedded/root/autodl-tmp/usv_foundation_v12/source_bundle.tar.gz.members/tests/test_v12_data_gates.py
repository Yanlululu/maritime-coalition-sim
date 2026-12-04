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


def test_exact_population_and_outcome_blind_sampling():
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


@pytest.fixture(scope='module')
def measured_ch5(tmp_path_factory):
    from scripts.collect_ch5_efficacy_data import collect_state
    out = tmp_path_factory.mktemp('natural_ch5')
    item = next(r for r in select_natural_design(sources()) if r['sampling_design']['final_count'] == 4 and r['sampling_design']['context_id'] == 1)
    job = dict(out=str(out), index=0, seed=item['source_scene']['seed'], **item,
               fingerprint='unit-physical-fixture', checkpoint=None, checkpoint_sha256=None,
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
    job = copy.deepcopy(measured_ch5[1])
    # Deliberately unreachable registered landmark tests the failure ledger only.
    job.update(out=str(tmp_path), index=1)
    job['sampling_design'].update(stage='early', warmup_s=1000., landmark_cap_s=1000.)
    result = collect_state(job)
    assert result['status'] == 'unavailable' and result['count'] == 0
    assert result['details']['rewound_to_preterminal'] is False
    assert (tmp_path/result['details']['trajectory']).is_file()


def test_role_aligned_external_coalition_rollout(tmp_path):
    from scripts.collect_ch4_rollout_data import collect_state
    job = dict(out=str(tmp_path), index=4, seed=28150101, split='train', checkpoint=None,
               checkpoint_sha256=None, baseline='Boids', fingerprint='unit-ch4-physical',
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


def test_information_checks_reject_constant_state_and_censoring(measured_ch5):
    from data.quality import cost_information, efficacy_information
    rows = [dict(run_fingerprint='unit', state_hash_before='same', pi=list(range(3)), lambdas=[i]*3,
                 horizon_H_s=1., J=1., feasible=True, components={'safety': .02}, m=3,
                 external_context={'nearby_active_external_coalition': True}) for i in (0., 1.)]
    assert not cost_information(rows, minimum_count=2)['checks']['within_state_configuration_variance']
    summary = efficacy_information([measured_ch5[-1]], minimum_count=1)
    assert summary['right_censored_count'] == 0
    assert summary['status'] == 'FAIL'  # one physical example is not a full research dataset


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


def test_missing_interfaces_and_evidence_fail_closed():
    from data.foundation_gates import grouped_acceptance, MANDATORY_GROUPS
    gates = grouped_acceptance({}, {}, release_ready=False)
    assert set(gates) == set(MANDATORY_GROUPS) and len(gates) == 7
    assert all(row['status'] != 'PASS' for row in gates.values())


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
