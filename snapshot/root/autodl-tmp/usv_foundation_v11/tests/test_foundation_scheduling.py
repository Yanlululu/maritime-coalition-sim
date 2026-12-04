"""v1.1 adaptive scheduling and development-calibration acceptance tests.

Contract fixtures are confined to unit tests. They are never saved as measured
research records or used to produce a released calibration artifact.
"""
from copy import deepcopy
import json

import numpy as np
import pytest

from scheduling import (
    AnalyticEfficacyEstimator, BaseEfficacyEstimator, CalibratedEfficacyEstimator,
    EfficacyEstimate, Fixed3Parallel, GenericALNS, LexicographicObjective,
    NearestDistance, NoReinforcement, ScheduleDecision, decode_plan,
    fit_efficacy_calibration, validate_decision,
)
from scheduling.engine import _risk_details
from scheduling.baselines import coalition_candidates


def state_fixture(n=6, tasks=3, active=False):
    state = {"time": 0.0, "n_usv": n, "n_targets": tasks,
             "config": {"p_min": 0.8, "usv_max_speed": 1.0, "phi_gap_max": 2.8},
             "usvs": [{"id": i, "position": [0.0, 0.0], "velocity": [0.0, 0.0],
                       "status": "IDLE", "target_id": -1} for i in range(n)],
             "targets": [{"id": j, "position": [float(j), 0.0], "velocity": [0.0, 0.0],
                          "max_speed": 0.0, "agility": 0.0, "deadline": 500.0,
                          "confirmed": False, "members": [], "effective": [], "hold": 0.0,
                          "max_gap": 6.28, "radius": 0.0, "T_hold": 8.0, "hold_resets": 0,
                          "started_at": None} for j in range(tasks)]}
    if active:
        state["targets"][0].update(members=[0, 1, 2], effective=[0, 1, 2], max_gap=2.1, started_at=0.0)
        for uid in range(3):
            state["usvs"][uid].update(status="ENGAGED", target_id=0)
    return state


class FlatEstimator(BaseEfficacyEstimator):
    def __init__(self, probability=0.9):
        self.probability = probability

    def estimate(self, global_state, target_id, members, *, start_time, arrival_times):
        return EfficacyEstimate(self.probability, 10.0)


class DeadlineEstimator(BaseEfficacyEstimator):
    def estimate(self, global_state, target_id, members, *, start_time, arrival_times):
        return EfficacyEstimate(0.9 if target_id != 1 or start_time <= 3.0 else 0.1, 10.0)


def test_actual_adaptive_operator_pool_logs_scores_sa_and_weights():
    state = state_fixture(n=3, tasks=2)
    state["targets"][0]["position"] = [1.0, 0.0]
    state["targets"][1]["position"] = [2.0, 0.0]
    before = deepcopy(state)
    scheduler = GenericALNS(DeadlineEstimator(), iterations=32, seed=21)
    decision = scheduler.schedule(state)
    history = decision.metadata["alns_operator_history"]
    assert len(history) == 32
    assert {row["destroy"] for row in history} == {"random_remove", "worst_remove", "related_remove"}
    assert {row["repair"] for row in history} == {"greedy_repair", "regret2_repair"}
    assert any(row["weights_before"] != row["weights_after"] for row in history)
    assert any(row["outcome"] == "global_best" for row in history)
    assert all(0.0 <= row["sa_probability"] <= 1.0 for row in history)
    assert history[-1]["temperature"] < history[0]["temperature"]
    assert sum(row.uses for row in scheduler.destroy_stats.values()) == 32
    assert sum(row.uses for row in scheduler.repair_stats.values()) == 32
    assert decision.new_coalitions[0]["target_id"] == 1  # Search changes physical action, not just metadata.
    assert decode_plan(state, decision, scheduler.estimator).objective.shortfall == 0.0
    assert state == before
    json.dumps(decision.to_dict(), allow_nan=False)


def test_operator_weight_history_survives_next_scheduling_event():
    state = state_fixture(n=3, tasks=2)
    scheduler = GenericALNS(FlatEstimator(), iterations=5, seed=3)
    first = scheduler.schedule(state)
    second = scheduler.schedule(state)
    assert second.metadata["initial_operator_weights"] == first.metadata["final_operator_weights"]
    assert second.metadata["alns_operator_history"][0]["event_index"] == 2
    assert sum(row.uses for row in scheduler.destroy_stats.values()) == 10


def test_sa_can_accept_worse_current_but_cold_sa_rejects_it():
    scheduler = GenericALNS(seed=0, minimum_temperature=1e-9)
    current = LexicographicObjective(0.0, 10.0)
    worse = LexicographicObjective(0.2, 1.0)
    accepted, probability, draw, delta, component = scheduler._sa_accept(current, worse, 100.0, 1.0, 10.0)
    assert accepted and probability > 0.99 and draw < probability
    assert delta == pytest.approx(0.2) and component == "shortfall"
    accepted, probability, _, _, _ = scheduler._sa_accept(current, worse, 1e-9, 1.0, 10.0)
    assert not accepted and probability < 1e-100
    safer = LexicographicObjective(0.0, 10000.0)
    assert scheduler._sa_accept(worse, safer, 1e-9, 1.0, 10.0)[0]


def test_worst_removal_uses_actual_marginal_objective_contribution():
    class RiskyTask(FlatEstimator):
        def estimate(self, global_state, target_id, members, *, start_time, arrival_times):
            return EfficacyEstimate(0.2 if target_id == 1 else 0.9, 10.0)

    state = state_fixture(n=3)
    plan = ScheduleDecision(pending_order=[0, 1, 2], pending_coalitions={j: [0, 1, 2] for j in range(3)})
    untouched = deepcopy(plan)
    partial, removed = GenericALNS(RiskyTask(), max_removal=1).worst_remove(plan, state)
    assert removed == [1]
    assert partial.pending_order == [0, 2]
    assert plan == untouched


def test_related_removal_uses_generic_spatial_temporal_proximity():
    state = state_fixture(n=3)
    state["targets"][2]["position"] = [100.0, 0.0]
    plan = ScheduleDecision(pending_order=[0, 1, 2], pending_coalitions={j: [0, 1, 2] for j in range(3)})
    partial, removed = GenericALNS(FlatEstimator(), max_removal=2, seed=0).related_remove(plan, state)
    assert len(removed) == 2
    assert removed[1] == ({0: 1, 1: 0, 2: 1}[removed[0]])
    assert set(partial.pending_order) == set(plan.pending_order) - set(removed)


def test_regret2_prioritizes_lost_insertion_opportunity_unlike_greedy():
    class RepairEstimator(FlatEstimator):
        def estimate(self, global_state, target_id, members, *, start_time, arrival_times):
            probability = 0.1 if target_id == 1 and start_time > 20.0 else 0.9
            return EfficacyEstimate(probability, 20.0 if target_id == 2 else 5.0)

    state = state_fixture(n=3)
    state["targets"][1]["position"] = state["targets"][2]["position"] = [10.0, 0.0]
    partial = ScheduleDecision(pending_order=[2], pending_coalitions={2: [0, 1, 2]})
    scheduler = GenericALNS(RepairEstimator())
    greedy = scheduler.greedy_repair(state, partial, [0, 1])
    regret = scheduler.regret2_repair(state, partial, [0, 1])
    assert greedy.metadata["repair_trace"][0]["target_id"] == 0
    assert regret.metadata["repair_trace"][0]["target_id"] == 1
    assert regret.metadata["repair_trace"][0]["regret_shortfall"] > 0.0
    validate_decision(state, greedy, require_complete_plan=True)
    validate_decision(state, regret, require_complete_plan=True)


def test_generic_candidates_keep_ready_sizes_when_busy_members_are_nearer():
    state = state_fixture(n=9, tasks=2, active=True)
    for uid in range(3, 9):
        state["usvs"][uid]["position"] = [100.0 + uid, 0.0]
    decoded = decode_plan(state, ScheduleDecision(), FlatEstimator(), require_complete_plan=False)
    candidates = coalition_candidates(state, 1, decoded=decoded)
    for size in range(3, 7):
        assert list(range(3, 3 + size)) in candidates
    assert [0, 1, 2] in candidates  # Waiting remains a valid competing choice.


def test_insertion_candidates_use_prefix_not_later_task_release_state():
    state = state_fixture(n=9, tasks=3)
    for uid in range(9):
        state["usvs"][uid]["position"] = [0.0 if uid < 3 else 2.0 if uid < 6 else 3.0, 0.0]
    state["targets"][0]["position"] = [0.0, 0.0]
    state["targets"][1]["position"] = [50.0, 0.0]
    state["targets"][2]["position"] = [0.0, 0.0]
    partial = ScheduleDecision(pending_order=[0, 1], pending_coalitions={0: [0, 1, 2], 1: [3, 4, 5]})
    untouched = deepcopy(partial)
    scheduler = GenericALNS(FlatEstimator())
    options = scheduler._insertion_options(state, partial, 2)
    option = next(row for row in options if row[1] == 1 and row[2] == (3, 4, 5))
    decoded = decode_plan(state, option[3], scheduler.estimator)
    assert decoded.timings[2].dispatch_time == 0.0
    assert decoded.timings[2].start_time == 2.0
    assert decoded.timings[1].dispatch_time == decoded.timings[2].release_time
    assert partial == untouched
    validate_decision(state, option[3], require_complete_plan=True)


@pytest.mark.parametrize("scheduler_class", [NearestDistance, GenericALNS])
def test_observed_service_failure_proposes_help_then_alns_compares_global_cost(scheduler_class):
    state = state_fixture(active=True)
    state["time"] = 40.0
    state["targets"][0].update(effective=[0, 1], max_gap=3.5, hold_resets=3, hold=0.0)
    state["usvs"][3]["position"] = [1.0, 0.0]
    state["usvs"][4]["position"] = [100.0, 0.0]
    state["usvs"][5]["position"] = [120.0, 0.0]
    original = deepcopy(state)
    scheduler = scheduler_class(FlatEstimator(), **({"iterations": 4} if scheduler_class is GenericALNS else {}))
    decision = scheduler.schedule(state)
    expected = [] if scheduler_class is GenericALNS else [{"target_id": 0, "members": [3]}]
    assert decision.reinforcements == expected
    assessment = decision.metadata["reinforcement_assessments"][0]
    assert "observed_hold_resets" in assessment["reasons"]
    assert assessment["candidates"][0]["estimated_arrival_delay_s"] == pytest.approx(1.0)
    assert state == original
    validate_decision(state, decision, require_complete_plan=True)
    active = decode_plan(state, decision, scheduler.estimator).timings[0]
    assert set(active.members) == ({0, 1, 2} if scheduler_class is GenericALNS else {0, 1, 2, 3})
    risks, _ = _risk_details(state, scheduler.estimator, scheduler)
    assert risks[0]["probability"] > state["config"]["p_min"] and risks[0]["reasons"]


@pytest.mark.parametrize("reinforced_probability, expected_choice", [(0.2, "deferred"), (0.95, "proposed")])
def test_alns_can_defer_harmful_or_execute_beneficial_uncommitted_reinforcement(reinforced_probability, expected_choice):
    class MarginalEstimator(FlatEstimator):
        def estimate(self, global_state, target_id, members, *, start_time, arrival_times):
            return EfficacyEstimate(0.6 if len(members) == 3 else reinforced_probability, 10.0)

    state = state_fixture(n=4, tasks=1, active=True)
    state["time"] = 40.0
    state["targets"][0].update(effective=[0, 1], max_gap=6.0, hold_resets=2)
    state["usvs"][3]["position"] = [1.0, 0.0]
    original = deepcopy(state)
    estimator = MarginalEstimator()
    assert NearestDistance(estimator).schedule(state).reinforcements
    decision = GenericALNS(estimator, iterations=0).schedule(state)
    selection = decision.metadata["reinforcement_seed_selection"]
    assert selection["selected"] == expected_choice
    choices = {row["choice"]: row for row in selection["candidates"]}
    assert choices[expected_choice]["objective"] < choices["proposed" if expected_choice == "deferred" else "deferred"]["objective"]
    assert bool(decision.reinforcements) == (expected_choice == "proposed")
    assert state == original
    assert set(decode_plan(state, decision, estimator).timings[0].members) >= {0, 1, 2}
    validate_decision(state, decision, require_complete_plan=True)


def test_reinforcement_rejects_help_that_cannot_arrive_before_deadline():
    state = state_fixture(active=True)
    state["time"] = 40.0
    state["targets"][0].update(effective=[0], max_gap=6.2, hold_resets=2, deadline=50.0)
    for uid in [3, 4, 5]:
        state["usvs"][uid]["position"] = [100.0, 0.0]
    decision = NearestDistance(FlatEstimator()).schedule(state)
    assert decision.reinforcements == []
    log = decision.metadata["reinforcement_assessments"][0]
    assert all(row["reason"] == "arrives_too_late_for_deadline" for row in log["candidates"])


def test_reinforcement_does_not_interrupt_already_finishing_hold():
    state = state_fixture(active=True)
    state["time"] = 40.0
    state["targets"][0].update(hold=7.5, hold_resets=4)
    for uid in [3, 4, 5]:
        state["usvs"][uid]["position"] = [2.0, 0.0]
    decision = NearestDistance(FlatEstimator(0.5)).schedule(state)
    assert decision.reinforcements == []
    assert any(row["reason"] == "arrives_after_current_hold_would_finish" for row in decision.metadata["reinforcement_assessments"][0]["candidates"])


@pytest.mark.parametrize("scheduler_class", [Fixed3Parallel, NoReinforcement])
def test_fixed_and_no_reinforcement_baselines_keep_their_declared_ablation(scheduler_class):
    state = state_fixture(active=True)
    state["time"] = 40.0
    state["targets"][0].update(effective=[0], hold_resets=3, max_gap=6.2)
    assert scheduler_class(FlatEstimator()).schedule(state).reinforcements == []


def calibration_contract_records():
    """In-memory format fixtures, not claimed or persisted as measured data."""
    rows = []
    for index in range(16):
        state = state_fixture(n=3 + index % 4, tasks=1, active=False)
        members = list(range(state["n_usv"]))
        state["targets"][0].update(members=members, effective=members, max_gap=2.1)
        for uid in members:
            state["usvs"][uid].update(status="ENGAGED", target_id=0)
        state["targets"][0]["max_speed"] = 0.2 if index % 2 else 2.5
        success = bool(index % 2)
        rows.append({"split": "dev", "planning_global_state": state, "target_id": 0, "members": members,
                     "target_confirmed": success, "remaining_confirmation_time_s": 10.0 if success else None,
                     "future_elapsed_s": 10.0 if success else 30.0, "future_horizon_s": 30.0,
                     "physics_steps": 200 if success else 600, "scene_id": f"unit-contract-fixture-{index}",
                     "checkpoint_sha256": "a" * 64, "state_hash_before": f"{index:064x}", "state_hash_after": f"{index:064x}"})
    return rows


def test_development_calibration_records_provenance_and_has_pure_inference(tmp_path):
    records = calibration_contract_records()
    original = deepcopy(records)
    artifact = fit_efficacy_calibration(records)
    assert artifact["provenance"]["samples"] == 16
    assert artifact["artifact_version"] == 2
    assert artifact["method"] == "size_motion_beta_shrinkage"
    assert len(artifact["parameters"]["bins"]) == 12
    assert sum(cell["n"] for cell in artifact["parameters"]["bins"].values()) == 16
    assert artifact["provenance"]["splits"] == ["dev"]
    assert artifact["development_fit_diagnostics"]["heldout_validation_performed"] is False
    estimator = CalibratedEfficacyEstimator(artifact)
    state = records[1]["planning_global_state"]
    members = records[1]["members"]
    estimate = estimator.estimate(state, 0, members, start_time=state["time"], arrival_times={uid: state["time"] for uid in members})
    assert 0.0 < estimate.probability < 1.0
    assert estimate.service_time >= state["targets"][0]["T_hold"]
    assert estimate.diagnostics["planning_only"] is True
    path = tmp_path / "unit-contract-calibration.json"
    estimator.save(path)
    reloaded = CalibratedEfficacyEstimator.from_json(path)
    assert reloaded.cache_key() == estimator.cache_key()
    assert records == original
    for scheduler_class in (NearestDistance, Fixed3Parallel, NoReinforcement, GenericALNS):
        scheduler = scheduler_class(estimator, **({"iterations": 1} if scheduler_class is GenericALNS else {}))
        decision = scheduler.schedule(state)
        validate_decision(state, decision, require_complete_plan=True)
        assert state["time"] == 0.0


@pytest.mark.parametrize("bad_split", ["eval", "test", "train", ""])
def test_calibration_rejects_non_development_sources(bad_split):
    rows = calibration_contract_records()
    rows[0]["split"] = bad_split
    with pytest.raises(ValueError, match="development-only"):
        fit_efficacy_calibration(rows)


@pytest.mark.parametrize("flags", [
    {"sampling_protocol": "pressure-v1"},
    {"natural_distribution_calibration_eligible": False},
    {"sampling_protocol": "pressure-v1", "natural_distribution_calibration_eligible": True},
    {"sampling_protocol": "pressure-v2", "natural_distribution_calibration_eligible": True},
    {"sampling_protocol": "natural", "natural_distribution_calibration_eligible": False},
])
def test_calibration_rejects_any_pressure_or_ineligible_dev_record(flags):
    rows = calibration_contract_records()
    rows[-1].update(split="dev", **flags)
    with pytest.raises(ValueError, match="natural-distribution calibration"):
        CalibratedEfficacyEstimator.fit(rows)


def test_calibration_keeps_legacy_and_explicit_natural_records_compatible():
    rows = calibration_contract_records()
    legacy = fit_efficacy_calibration(rows)
    for row in rows:
        row.update(sampling_protocol="natural", natural_distribution_calibration_eligible=True)
    natural = fit_efficacy_calibration(rows)
    assert natural["parameters"] == legacy["parameters"]
    assert natural["motion_classifier"] == legacy["motion_classifier"]
    assert natural["provenance"]["samples"] == legacy["provenance"]["samples"]


@pytest.mark.parametrize("failure", ["unrestored", "zero_physics", "mixed_horizon", "missing_snapshot", "no_successful_time"])
def test_calibration_cannot_turn_missing_or_censored_evidence_into_parameters(failure):
    rows = calibration_contract_records()
    if failure == "unrestored":
        rows[0]["state_hash_after"] = "b" * 64
    elif failure == "zero_physics":
        rows[0]["physics_steps"] = 0
    elif failure == "mixed_horizon":
        rows[0]["future_horizon_s"] = 31.0
    elif failure == "missing_snapshot":
        del rows[0]["planning_global_state"]
    else:
        for row in rows:
            row["target_confirmed"] = False
            row["remaining_confirmation_time_s"] = None
    with pytest.raises(ValueError):
        fit_efficacy_calibration(rows)


def test_beta_calibration_accepts_all_success_without_inventing_failures():
    rows = calibration_contract_records()
    for row in rows:
        row["target_confirmed"] = True
        row["remaining_confirmation_time_s"] = row["future_elapsed_s"]
    estimator = CalibratedEfficacyEstimator.fit(rows)
    artifact = estimator.to_dict()
    assert artifact["provenance"]["successes"] == len(rows)
    assert artifact["provenance"]["failures"] == 0
    assert all(cell["fail"] == 0 for cell in artifact["parameters"]["bins"].values())
    assert all(0 < cell["probability"] < 1 for cell in artifact["parameters"]["bins"].values())


def test_incremental_decode_still_matches_full_with_calibrated_estimator():
    estimator = CalibratedEfficacyEstimator.fit(calibration_contract_records())
    state = state_fixture(n=6, tasks=3)
    plan = ScheduleDecision(pending_order=[0, 1, 2], pending_coalitions={0: [0, 1, 2], 1: [3, 4, 5], 2: [0, 3, 4]})
    previous = decode_plan(state, plan, estimator)
    plan.pending_coalitions[2] = [1, 3, 5]
    incremental = decode_plan(state, plan, estimator, previous=previous, changed_from=2)
    full = decode_plan(state, plan, estimator)
    assert incremental.timings == full.timings
    assert incremental.objective == full.objective
    assert incremental.reused_prefix == 2


def test_incremental_cache_does_not_reuse_another_calibration_provenance():
    artifact = fit_efficacy_calibration(calibration_contract_records())
    first = CalibratedEfficacyEstimator(artifact)
    changed_source = deepcopy(artifact)
    changed_source["provenance"]["samples_sha256"] = "f" * 64
    second = CalibratedEfficacyEstimator(changed_source)
    assert first.cache_key() != second.cache_key()
    state = state_fixture(n=3, tasks=1)
    plan = ScheduleDecision(pending_order=[0], pending_coalitions={0: [0, 1, 2]})
    previous = decode_plan(state, plan, first)
    updated = decode_plan(state, plan, second, previous=previous, changed_from=1)
    assert updated.reused_prefix == 0
    assert updated.timings[0].diagnostics["calibration_samples_sha256"] == "f" * 64


def stratified_contract_records():
    """Hypothetical format/estimator fixtures, not an experimental dataset."""
    outcomes = {"low": {3: 20, 4: 18, 5: 10, 6: 4},
                "medium": {3: 10, 4: 13, 5: 15, 6: 12},
                "high": {3: 2, 4: 8, 5: 14, 6: 20}}
    rows = []
    for tier, successes in outcomes.items():
        for size, count in successes.items():
            for repeat in range(20):
                index = len(rows)
                state = state_fixture(n=6, tasks=1)
                members = list(range(size))
                speed, turn = {"low": (0.4, 0.05), "medium": (1.2, 0.15), "high": (2.0, 0.3)}[tier]
                state["targets"][0].update(members=members, effective=members, max_gap=2.1,
                                            difficulty=tier, agility=1.0, max_speed=speed, max_turn_rate=turn)
                for uid in members:
                    state["usvs"][uid].update(status="ENGAGED", target_id=0)
                success = repeat < count
                duration = {(3, "low"): 10.0, (6, "low"): 35.0, (3, "high"): 70.0, (6, "high"): 20.0}.get((size, tier), 20.0 + size)
                rows.append({"split": "dev", "planning_global_state": state, "target_id": 0, "members": members,
                             "target_confirmed": success, "remaining_confirmation_time_s": duration if success else None,
                             "future_elapsed_s": duration if success else 100.0, "future_horizon_s": 100.0,
                             "physics_steps": int((duration if success else 100.0) / 0.05),
                             "scene_id": f"unit-stratified-contract-{index}", "checkpoint_sha256": "b" * 64,
                             "state_hash_before": f"{index:064x}", "state_hash_after": f"{index:064x}"})
    return rows


def query_stratum(estimator, records, size, motion, *, remove_label=False):
    row = next(row for row in records if len(row["members"]) == size and row["planning_global_state"]["targets"][0]["difficulty"] == motion)
    state = deepcopy(row["planning_global_state"])
    if remove_label:
        del state["targets"][0]["difficulty"]
    result = estimator.estimate(state, 0, row["members"], start_time=0.0,
                                arrival_times={uid: 0.0 for uid in row["members"]})
    return result


def test_size_motion_calibration_can_reverse_proxy_size_ranking_from_observations():
    rows = stratified_contract_records()
    estimator = CalibratedEfficacyEstimator.fit(rows)
    low_three, low_six = (query_stratum(estimator, rows, size, "low") for size in (3, 6))
    high_three, high_six = (query_stratum(estimator, rows, size, "high") for size in (3, 6))
    assert low_three.probability >= 0.8
    assert low_three.probability > low_six.probability
    assert high_six.probability >= 0.8 > high_three.probability
    assert low_three.service_time < low_six.service_time
    assert high_six.service_time < high_three.service_time
    assert low_three.diagnostics["stratum"] == "3:low"
    assert low_three.diagnostics["n"] == 20
    assert estimator.to_dict()["development_fit_diagnostics"]["observed_bins"] == 12


def test_size_winner_is_not_hardcoded_and_flips_when_observed_outcomes_flip():
    rows = stratified_contract_records()
    for row in rows:
        size = len(row["members"])
        if row["planning_global_state"]["targets"][0]["difficulty"] == "low" and size in {3, 6}:
            success = size == 6
            row.update(target_confirmed=success, remaining_confirmation_time_s=12.0 if success else None,
                       future_elapsed_s=12.0 if success else 100.0)
    estimator = CalibratedEfficacyEstimator.fit(rows)
    assert query_stratum(estimator, rows, 6, "low").probability > query_stratum(estimator, rows, 3, "low").probability


def test_missing_stratum_reports_measured_fallback_and_full_shrinkage():
    rows = [row for row in stratified_contract_records() if not (len(row["members"]) == 5 and row["planning_global_state"]["targets"][0]["difficulty"] == "high")]
    artifact = fit_efficacy_calibration(rows)
    missing = artifact["parameters"]["bins"]["5:high"]
    assert missing["n"] == missing["success"] == missing["fail"] == missing["time_n"] == 0
    assert missing["shrinkage_weight"] == missing["time_shrinkage_weight"] == 1.0
    assert missing["fallback"] == missing["time_fallback"] == "motion_pool"
    assert missing["probability"] == artifact["parameters"]["motion"]["high"]["probability"]
    assert missing["time_mean_s"] is None and missing["time_median_s"] is None
    assert artifact["development_fit_diagnostics"]["observed_bins"] == 11
    assert CalibratedEfficacyEstimator(artifact).calibration_identity["bin_counts"]["5:high"] == 0


def test_missing_difficulty_uses_observed_physical_motion_centroids():
    rows = stratified_contract_records()
    estimator = CalibratedEfficacyEstimator.fit(rows)
    for tier in ("low", "medium", "high"):
        direct = query_stratum(estimator, rows, 3, tier)
        fallback = query_stratum(estimator, rows, 3, tier, remove_label=True)
        assert fallback.probability == direct.probability
        assert fallback.diagnostics["motion"] == tier
        assert fallback.diagnostics["motion_source"] == "physical_development_centroid"


def test_analytic_fallback_uses_effective_speed_and_turn_without_agility_clamp():
    from scheduling.model_core import target_motion_features

    state = state_fixture(n=3, tasks=1)
    target = state["targets"][0]
    target.update(max_speed=0.4, max_turn_rate=0.05, agility=1.0)
    base = AnalyticEfficacyEstimator()
    low = base.estimate(state, 0, [0, 1, 2], start_time=0.0, arrival_times={0: 0.0, 1: 0.0, 2: 0.0})
    target.update(max_speed=1.2, max_turn_rate=0.2)
    high = base.estimate(state, 0, [0, 1, 2], start_time=0.0, arrival_times={0: 0.0, 1: 0.0, 2: 0.0})
    assert high.probability < low.probability
    state["config"]["L_agi"] = 1.5
    target["agility"] = 1.2
    features = target_motion_features(state, target, [0, 1, 2])
    assert features["effective_max_speed"] == pytest.approx(1.2 * 1.5 * 1.2)
    assert features["effective_max_turn_rate"] == pytest.approx(0.2 * 1.5 * 1.2)


def test_posterior_probability_cannot_be_edited_independently_of_recorded_counts():
    artifact = fit_efficacy_calibration(stratified_contract_records())
    artifact["parameters"]["bins"]["3:low"]["probability"] = 0.1
    with pytest.raises(ValueError, match="recorded empirical counts"):
        CalibratedEfficacyEstimator(artifact)


def test_global_legacy_calibration_remains_readable_but_is_identified_as_legacy():
    artifact = fit_efficacy_calibration(calibration_contract_records())
    artifact.update(method="monotone_platt_and_duration_scale", artifact_version=1,
                    parameters={"intercept": 0.0, "slope": 1.0, "duration_scale": 1.0})
    estimator = CalibratedEfficacyEstimator(artifact)
    assert estimator.calibration_identity["legacy_global_calibration"] is True
    assert estimator.calibration_identity["bin_counts"] == {}
