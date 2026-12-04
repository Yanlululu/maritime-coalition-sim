"""Measured information-content checks; these functions never change labels.

Thresholds are declared before collection, rather than selected from quantiles
of the collected labels. Counts refer to physical futures, not augmented rows.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import numpy as np


def cost_information(rows, minimum_count=15_000):
    groups = defaultdict(list)
    identities = set()
    duplicates = 0
    for row in rows:
        # The same named state from different shards cannot be accidentally pooled.
        key = (row.get("run_fingerprint"), row["state_hash_before"])
        identity = (key, tuple(row["pi"]), tuple(row["lambdas"]), row["horizon_H_s"])
        duplicates += int(identity in identities)
        identities.add(identity)
        groups[key].append(row)
    deviations, informative = [], 0
    for samples in groups.values():
        values = np.asarray([r["J"] for r in samples], dtype=float)
        deviation = float(np.std(values))
        deviations.append(deviation)
        # A relative 1e-3 separation exceeds numerical integration roundoff.
        informative += int(len(values) >= 2 and deviation > 1e-3 * max(1., float(np.mean(np.abs(values)))))
    feasible = sum(bool(row["feasible"]) for row in rows)
    # With the documented safety component, .01 corresponds to spending a
    # nonzero fraction of the future close to the common eight-metre guard.
    unsafe_or_high_cost = sum(not row["feasible"] or row["components"]["safety"] >= .01 for row in rows)
    coverage = Counter(int(row["m"]) for row in rows)
    checks = {"minimum_real_futures": len(rows) >= minimum_count,
              "no_duplicate_configurations": duplicates == 0,
              "all_coalition_sizes": set(coverage) == {3, 4, 5, 6},
              "within_state_configuration_variance": bool(groups) and informative == len(groups),
              "same_state_pi_and_lambda_diversity": bool(groups) and all(len({tuple(r['pi']) for r in samples}) > 1 and len({tuple(r['lambdas']) for r in samples}) > 1 for samples in groups.values()),
              "nearby_active_external_coalition_fraction": bool(rows) and sum(r.get("external_context", {}).get("nearby_active_external_coalition", False) for r in rows)/len(rows) >= .25,
              "feasible_and_risky_examples": feasible > 0 and unsafe_or_high_cost > 0}
    return {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks,
            "count": len(rows), "states": len(groups), "duplicates": duplicates,
            "informative_state_fraction": informative / len(groups) if groups else 0.,
            "within_state_J_std_min": min(deviations) if deviations else None,
            "within_state_J_std_median": float(np.median(deviations)) if deviations else None,
            "feasible_count": feasible, "infeasible_or_high_safety_cost_count": unsafe_or_high_cost,
            "nearby_external_records": sum(r.get("external_context", {}).get("nearby_active_external_coalition", False) for r in rows),
            "nearby_external_record_fraction": sum(r.get("external_context", {}).get("nearby_active_external_coalition", False) for r in rows)/len(rows) if rows else 0.,
            "size_counts": {str(k): v for k, v in sorted(coverage.items())},
            "declared_relative_std_threshold": .001, "declared_safety_cost_threshold": .01}


def efficacy_information(rows, minimum_count=3_000):
    n = len(rows)
    success = sum(bool(r["safe_target_confirmation"]) for r in rows)
    # Adding at t=0 is a larger initial coalition, not mid-task reinforcement.
    reinforcements = sum(bool(r["added_member_ids"]) and r["snapshot_time_s"] > 0 and
                         r["physics_steps"] > 0 for r in rows)
    failed = sum(bool(r.get("observed_task_failure")) for r in rows)
    negative = failed / n if n else 0.
    # The gate below concerns raw label balance. P/Q instead estimates the
    # declared reference experiment conditional on an observable landmark;
    # normalize over labeled attempts, never treat unavailable rows as zeros.
    exact_weights = n > 0 and all(_valid_sampling_weight(r) for r in rows)
    try:
        weights = np.asarray([r.get("sampling_weight", np.nan) for r in rows], dtype=float)
        valid_weights = exact_weights and np.isfinite(weights).all() and bool(np.all(weights > 0))
    except (TypeError, ValueError):
        weights, valid_weights = np.empty(0), False
    weight_mass = float(weights.sum()) if valid_weights else None
    failure_mass = float(np.dot(weights, [bool(r.get("observed_task_failure")) for r in rows])) if valid_weights else None
    sizes = Counter(int(r["members_after"]) for r in rows)
    difficulties = Counter(r["difficulty"] for r in rows)
    positive_hold = sum(r["hold_fraction"] > 0 for r in rows)
    approaching = sum(r["hold_fraction"] == 0 for r in rows)
    identities = [(r.get("run_fingerprint"), r["state_hash_before"], tuple(r["added_member_ids"]),
                   r["future_horizon_s"]) for r in rows]
    checks = {"minimum_real_futures": n >= minimum_count,
              "no_duplicate_futures": len(set(identities)) == n,
              "all_sizes_with_substantial_coverage": set(sizes) == {3, 4, 5, 6} and min(sizes.values(), default=0) >= .1*n,
              "all_difficulty_tiers": set(difficulties) == {"low", "medium", "high"},
              "approach_and_observed_holding_phases": positive_hold > 0 and approaching > 0,
              "midtask_reinforcement_fraction": n > 0 and reinforcements / n >= .25,
              "failure_or_censoring_fraction": .12 <= negative <= .45,
              "zero_window_censoring": n > 0 and all(r.get("right_censored") is False and r.get("label_status") in {"safe_confirmation", "observed_collision", "deadline_failure"} for r in rows),
              "natural_unchanged_deadlines": n > 0 and all(r.get("sampling_protocol") == "natural-landmarks-v12" and r.get("source_deadline_s") == r.get("target_spec", {}).get("deadline") for r in rows),
              "exact_sampling_weights": exact_weights}
    return {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks,
            "count": n, "safe_count": success, "failure_or_censoring_fraction": negative,
            "observed_failure_fraction": negative,
            "raw_label_failure_fraction": negative,
            "weighted_reference_conditional_failure_fraction": failure_mass / weight_mass if valid_weights else None,
            "reference_weight_mass": weight_mass, "reference_failure_weight_mass": failure_mass,
            "reference_population": "uniform_frozen_cases_x_uniform_size_x_declared_contexts, conditional on an observable registered landmark",
            "population_risk_is_real_world_prevalence": False,
            "unique_source_case_count": len({r.get("source_scene_sha256", r.get("scene_id")) for r in rows} - {None}),
            "sampling_unit": "landmark/reinforcement context; repeated contexts from one source are not independent tasks",
            "midtask_reinforcement_count": reinforcements,
            "midtask_reinforcement_fraction": reinforcements / n if n else 0.,
            "positive_hold_count": positive_hold, "approach_count": approaching,
            "right_censored_count": sum(bool(r.get("right_censored")) for r in rows),
            "observed_failure_count": sum(bool(r.get("observed_task_failure")) for r in rows),
            "label_status_counts": dict(Counter(r.get("label_status", "legacy_unspecified") for r in rows)),
            "size_counts": {str(k): v for k, v in sorted(sizes.items())},
            "difficulty_counts": dict(sorted(difficulties.items())),
            "terminal_counts": dict(Counter(r["future_reason"] or r["stopped_on"] for r in rows))}


def _valid_sampling_weight(row):
    from .acquisition import validate_sampling_weight
    try:
        validate_sampling_weight(row)
        return True
    except (KeyError, TypeError, ValueError):
        return False
