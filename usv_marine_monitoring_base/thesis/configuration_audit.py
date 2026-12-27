"""Measure whether the *observed candidate grid* supports configuration research.

This is an offline data diagnosis, not an online oracle, an optimization theorem,
or a performance acceptance band. All flat groups and failed futures are retained.
It distinguishes the learned Decision's potential from the autonomous Adapter:
a near-zero autonomous lambda does not imply every nonzero candidate is worse.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from data.records import atomic_json, file_sha256
from .cost_model import load_collection


def audit_group(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compare only configurations run from one identical physical snapshot."""
    if not rows or len({row['state_id'] for row in rows}) != 1:
        raise ValueError('One complete nonempty same-state group is required')
    pairs = {(tuple(row['pi']), tuple(row['lambdas'])): row for row in rows}
    if len(pairs) != len(rows):
        raise ValueError('Duplicate physical candidate labels')
    permutations = sorted({key[0] for key in pairs})
    vectors = sorted({key[1] for key in pairs})
    if len(pairs) != len(permutations) * len(vectors):
        raise ValueError('The declared matching/parameter grid must be complete')
    matrix = np.array([[pairs[(pi, weights)]['J'] for weights in vectors]
                       for pi in permutations], dtype=float)
    if not np.isfinite(matrix).all() or np.any(matrix < 0):
        raise ValueError('Measured costs must be finite and nonnegative')
    m = len(permutations[0])
    if any(len(weights) != m for weights in vectors):
        raise ValueError('Candidate sizes differ')
    zero = tuple([0.] * m)
    if zero not in vectors:
        raise ValueError('The all-rule reference is missing from this grid')
    uniform = [index for index, values in enumerate(vectors) if len(set(values)) == 1]
    if not uniform:
        raise ValueError('Uniform fusion references are missing')
    def choose(candidates):
        return min(candidates, key=lambda row: (float(row['J']), row['candidate_id']))
    best = choose(rows)
    zero_best = choose([pairs[(pi, zero)] for pi in permutations])
    uniform_best = choose([pairs[(pi, weights)] for pi in permutations
                           for weights in vectors if len(set(weights)) == 1])
    eta = {}
    for pi in permutations:
        values = [float(pairs[(pi, weights)]['geometric_eta_sum']) for weights in vectors]
        if not all(math.isfinite(value) for value in values) or not np.allclose(values, values[0], rtol=0, atol=1e-10):
            raise ValueError('The geometric matching reference cannot depend on the future label')
        eta[pi] = values[0]
    geometric_pi = min(permutations, key=lambda pi: (eta[pi], pi))
    # An optimistic sequential reference: its lambda is selected using true
    # offline costs after the geometric matching has been fixed. This is not
    # presented as a deployable baseline or as a learned predictor.
    geometric_then_oracle = choose([pairs[(geometric_pi, weights)] for weights in vectors])
    zero_pi_then_oracle = choose([pairs[(tuple(zero_best['pi']), weights)] for weights in vectors])
    scale = max(1., float(np.max(np.abs(matrix))))
    numerical_tolerance = 1e-10 * scale
    # Non-additivity of J(pi,lambda): row+column effects alone cannot explain it.
    interaction = matrix - matrix.mean(axis=1, keepdims=True) - matrix.mean(axis=0, keepdims=True) + matrix.mean()
    # Tied optimum sets avoid calling arbitrary tie-breaking a coupling effect.
    optimum_sets = [set(np.flatnonzero(row <= row.min() + numerical_tolerance).tolist())
                    for row in matrix]
    no_common_optimal_weights = not bool(set.intersection(*optimum_sets))
    def selected(row):
        return {key: row[key] for key in ('candidate_id', 'pi', 'lambdas', 'J', 'collision_free_future')}
    return {
        'state_id': rows[0]['state_id'], 'source_group': rows[0]['group_key'],
        'm': m, 'candidates': len(rows), 'matchings': len(permutations),
        'lambda_vectors': len(vectors), 'numerical_tolerance': numerical_tolerance,
        'range_J': float(np.ptp(matrix)), 'flat_group': bool(np.ptp(matrix) <= numerical_tolerance),
        'finite_grid_best': selected(best), 'best_all_rule': selected(zero_best),
        'best_uniform': selected(uniform_best),
        'geometric_then_offline_lambda': selected(geometric_then_oracle),
        'all_rule_matching_then_offline_lambda': selected(zero_pi_then_oracle),
        'improvement_over_best_all_rule': float(zero_best['J'] - best['J']),
        'improvement_over_best_uniform': float(uniform_best['J'] - best['J']),
        'improvement_over_geometric_then_offline_lambda': float(geometric_then_oracle['J'] - best['J']),
        'improvement_over_all_rule_matching_then_offline_lambda': float(zero_pi_then_oracle['J'] - best['J']),
        'interaction_rms': float(np.sqrt(np.mean(interaction**2))),
        'interaction_rms_over_range': float(np.sqrt(np.mean(interaction**2)) / max(float(np.ptp(matrix)), 1e-12)),
        'no_single_lambda_vector_optimal_for_every_matching': no_common_optimal_weights,
        'collision_futures': sum(not row['collision_free_future'] for row in rows),
        'interpretation': 'finite predeclared candidates and measured horizon only; not the continuous global optimum',
    }


def audit_collection(collection: Path | str, *, split: str) -> dict[str, Any]:
    collection = Path(collection)
    rows, contract, source_seeds = load_collection(collection, split)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['state_id']].append(row)
    reports = [audit_group(grouped[key]) for key in sorted(grouped)]
    acquisition = json.loads((collection/'collection.json').read_text())
    indicators = {
        'nonzero_weights_improve_over_best_all_rule': 'improvement_over_best_all_rule',
        'heterogeneous_weights_improve_over_best_uniform': 'improvement_over_best_uniform',
        'joint_grid_improves_over_geometric_then_offline_lambda': 'improvement_over_geometric_then_offline_lambda',
        'joint_grid_improves_over_all_rule_matching_then_offline_lambda': 'improvement_over_all_rule_matching_then_offline_lambda',
    }
    summary = {name: sum(item[field] > item['numerical_tolerance'] for item in reports)
               for name, field in indicators.items()}
    summary.update(flat_groups=sum(item['flat_group'] for item in reports),
        matching_dependent_optimal_weights=sum(item['no_single_lambda_vector_optimal_for_every_matching'] for item in reports),
        mean_interaction_rms=float(np.mean([item['interaction_rms'] for item in reports])),
        collision_futures=sum(item['collision_futures'] for item in reports))
    return {
        'schema': 'thesis-configuration-information-v1',
        'collection_sha256': file_sha256(collection/'collection.json'),
        'manifest_sha256': file_sha256(collection/'manifest.json'),
        'contract': contract, 'split': split,
        'declared_attempts': acquisition['declared_attempts'],
        'unavailable_attempts': acquisition['unavailable_states'],
        'labeled_states': len(reports), 'labels': len(rows), 'unique_source_seeds': len(source_seeds),
        'summary': summary, 'states': reports,
        'all_completed_and_failed_futures_retained': True,
        'outcome_filtering': False, 'performance_gate': False,
        'statistical_significance_claim': False, 'full_episode_improvement_claim': False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collection', type=Path, required=True)
    parser.add_argument('--split', choices=('train','dev'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    report = audit_collection(args.collection, split=args.split)
    atomic_json(args.out, report)
    print(json.dumps({key: value for key, value in report.items() if key not in ('states', 'contract')}))


if __name__ == '__main__':
    main()
