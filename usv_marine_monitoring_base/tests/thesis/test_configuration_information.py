"""Same-state interaction diagnostics must not manufacture variable coupling."""
import pytest
from thesis.configuration_audit import audit_group
from thesis.configurations import Candidate


def measured_fixture(costs):
    rows = []
    for i, pi in enumerate(((0, 1, 2), (1, 0, 2))):
        for j, weights in enumerate(((0., 0., 0.), (1., 1., 1.))):
            candidate = Candidate(pi, weights)
            rows.append({'state_id': 'same-state', 'group_key': 'source-seed:1',
                'candidate_id': candidate.identity, **candidate.to_dict(),
                'J': costs[i][j], 'collision_free_future': True,
                'geometric_eta_sum': float(i)})
    return rows


def test_additive_and_flat_grids_do_not_claim_matching_dependent_optima():
    additive = audit_group(measured_fixture([[3., 2.], [2., 1.]]))
    assert additive['interaction_rms'] == 0.
    assert not additive['no_single_lambda_vector_optimal_for_every_matching']
    flat = audit_group(measured_fixture([[1., 1.], [1., 1.]]))
    assert flat['flat_group']
    assert flat['interaction_rms'] == 0.
    assert not flat['no_single_lambda_vector_optimal_for_every_matching']


def test_crossing_preferences_are_distinct_from_sequential_matching_loss():
    report = audit_group(measured_fixture([[2., 4.], [4., 1.]]))
    assert report['no_single_lambda_vector_optimal_for_every_matching']
    assert report['interaction_rms'] > 0.
    assert report['improvement_over_best_all_rule'] == 1.
    assert report['improvement_over_geometric_then_offline_lambda'] == 1.
    assert report['improvement_over_best_uniform'] == 0.
    assert report['finite_grid_best']['lambdas'] == [1., 1., 1.]
    with pytest.raises(ValueError, match='complete'):
        audit_group(measured_fixture([[2., 4.], [4., 1.]])[:-1])
