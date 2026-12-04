"""v1.2 anti-degeneration gates computed from retained measured evidence.

These gates cannot optimize scenarios, alter outcomes, or invent a missing
run. Inferential resampling resamples observed paired differences only.
"""
from __future__ import annotations

from collections import defaultdict
import itertools
import json
from pathlib import Path
import numpy as np

from .quality import cost_information, efficacy_information


def gate(passed, details, **evidence):
    return {"status": "PASS" if passed else "FAIL", "mandatory": True, "details": details, **evidence}


def _mean(values):
    values = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(values)) if values else None


def _outcomes(rows):
    return {"episodes": len(rows), "success": _mean(r["safe_success"] for r in rows),
            "time": _mean(r.get("makespan_s") for r in rows),
            "collision": _mean(r["reason"].endswith("collision") for r in rows)}


def paired_high_capability(rows, frozen_cases):
    """Equal training-seed summaries on the same verified high-tier cases.

    Successful times are first averaged within each training seed. A seed with
    no successful observation has no estimable successful time; it cannot be
    silently dropped from the three-seed time branch. Pooled episode statistics
    remain descriptive only and never replace the equal-seed gate estimand.
    """
    groups = tuple(f'{m}_1' for m in (3, 4, 5, 6))
    selected = [r for r in rows if r.get('mode') == 'single' and r.get('method') == 'ARBoids' and r.get('group') in groups]
    seeds = sorted({r['trained_seed'] for r in selected})
    errors = list(frozen_cases.get('__errors__', []))
    library_sets = {g: set(frozen_cases.get(g, {})) for g in groups}
    library_high = {g: {seed for seed, value in frozen_cases.get(g, {}).items() if value['target_tier'] == 'high'} for g in groups}
    reference = library_sets[groups[0]]
    high_reference = library_high[groups[0]]
    if len(seeds) != 3:
        errors.append('Exactly three independent trained seeds are required')
    if any(len(values) != 100 or values != reference for values in library_sets.values()):
        errors.append('The four frozen scales do not contain the same 100 paired scene seeds')
    if not high_reference or any(values != high_reference for values in library_high.values()):
        errors.append('Frozen physical target tiers do not define one shared nonempty high subset')
    cells = defaultdict(dict)
    for row in selected:
        cell = (row['group'], row['trained_seed'])
        scene = row['scene_seed']
        if scene in cells[cell]:
            errors.append(f'Duplicate high-subset input identity: {cell}/{scene}')
        cells[cell][scene] = row
        expected = frozen_cases.get(row['group'], {}).get(scene)
        if (expected is None or row.get('scene_sha256') != expected['sha256'] or
            row.get('target_difficulties') != [expected['target_tier']] or row.get('difficulty') != expected['target_tier']):
            errors.append(f'Actual target tier/scene identity disagrees with the frozen case: {cell}/{scene}')
        if row.get('safe_success') and (row.get('makespan_s') is None or not np.isfinite(row['makespan_s']) or row['makespan_s'] <= 0):
            errors.append(f'Safe episode lacks a finite positive observed completion time: {cell}/{scene}')
    per_seed, cell_audit, pooled = [], [], {}
    for group in groups:
        pooled_rows = []
        for seed in seeds:
            entries = cells[group, seed]
            observed_high = {scene for scene, row in entries.items() if row.get('target_difficulties') == ['high'] and row.get('difficulty') == 'high'}
            aligned = set(entries) == reference and observed_high == high_reference
            if not aligned:
                errors.append(f'Frozen/high paired scene set incomplete or inconsistent: {group}/seed-{seed}')
            actual = [row for scene, row in entries.items() if scene in observed_high]
            pooled_rows.extend(actual)
            times = [r['makespan_s'] for r in actual if r.get('safe_success') and r.get('makespan_s') is not None and np.isfinite(r['makespan_s'])]
            safe = sum(bool(r['safe_success']) for r in actual)
            collisions = sum(r['reason'].endswith('collision') for r in actual)
            per_seed.append(dict(group=group, seed=seed, n=len(actual), safe=safe, collisions=collisions,
                                 safe_rate=safe/len(actual) if actual else None,
                                 collision_rate=collisions/len(actual) if actual else None,
                                 success_time_n=len(times), success_time_mean_s=_mean(times),
                                 success_time_median_s=float(np.median(times)) if times else None,
                                 success_time_std_s=float(np.std(times, ddof=1)) if len(times)>1 else 0. if times else None))
            cell_audit.append(dict(group=group, seed=seed, all_scene_count=len(entries), high_scene_count=len(observed_high),
                                   paired_subset_matches=aligned, high_scene_seeds=sorted(observed_high)))
        pooled[group] = _outcomes(pooled_rows)
    def equal_seed_stats(values):
        present = [float(value) for value in values if value is not None and np.isfinite(value)]
        complete = len(values) == len(present) == 3
        return dict(mean=float(np.mean(present)) if complete else None,
                    std=float(np.std(present, ddof=1)) if complete else None,
                    observed_seed_count=len(present), complete_three_seed=complete)
    by_size = {}
    for m in (3, 4, 5, 6):
        entries = [r for r in per_seed if r['group'] == f'{m}_1']
        by_size[m] = dict(n=sum(r['n'] for r in entries), independent_high_cases=len(high_reference),
                          safe_rate=equal_seed_stats([r['safe_rate'] for r in entries]),
                          collision_rate=equal_seed_stats([r['collision_rate'] for r in entries]),
                          success_time_s=equal_seed_stats([r['success_time_mean_s'] for r in entries]))
    return dict(passed=not errors, errors=errors, seeds=seeds, per_seed=per_seed, equal_seed_by_size=by_size,
                paired_subset_audit=dict(frozen_case_count=len(reference), independent_high_case_count=len(high_reference),
                                        high_scene_seeds=sorted(high_reference), cells=cell_audit),
                pooled_episode_appendix=pooled,
                aggregation='Within-seed success-conditioned time mean, then equally weighted three-seed mean and sample SD; pooled appendix is not used by the gate')


def learning_improvement(runs):
    evidence = []
    for run in runs:
        points = sorted([r for r in run["validation"] if r.get("event") == "validation"], key=lambda r: r["step"])
        early, late = points[:3], [r for r in points if r.get("final_curriculum")][-5:]
        e_success = _mean(r.get("safe_completion_rate") for r in early)
        l_success = _mean(r.get("safe_completion_rate") for r in late)
        e_time = _mean(r.get("success_mean_completion_s") for r in early)
        l_time = _mean(r.get("success_mean_completion_s") for r in late)
        success_rise = e_success is not None and l_success is not None and l_success >= e_success + .05 - 1e-10
        time_rise = (all(v is not None for v in (e_success, l_success, e_time, l_time)) and
                     l_success >= e_success - .01 and l_time <= .95 * e_time)
        passed = len(points) >= 6 and len(late) == 5 and (success_rise or time_rise)
        evidence.append({"seed": run["seed"], "baseline": run["baseline"], "passed": bool(passed),
                         "early_steps": [r["step"] for r in early], "late_steps": [r["step"] for r in late],
                         "early_success": e_success, "late_success": l_success,
                         "early_time": e_time, "late_time": l_time,
                         "definition": "first three recorded validations versus final five full-curriculum validations"})
    return evidence


def _event_rows(record):
    path = Path(record.get("_root", ".")) / record.get("events", "__missing__")
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


MANDATORY_GROUPS = (
    "lean_core_tests_and_smoke", "anti_cheating_safety_and_sac", "single_target_goldilocks_zone",
    "arboids_own_capability_gradient", "multi_target_goldilocks_and_separation",
    "final_spec_interfaces_and_natural_data", "release_integrity")


def paired_superiority(rows, method, comparator, *, group=None, resamples=4000, seed=120217):
    """Preregistered paired target-scene bootstrap, never cherry-pick a scale.

    Average training seeds within each scale, then average the four paired
    scales within the same target scene_seed. Bootstrap these independent
    target-scene units. Time comparisons require common-safe pairs for every
    included seed and scale; timeouts remain in the success comparison.
    """
    selected = [r for r in rows if r["method"] in {method, comparator} and (group is None or r["group"] == group)]
    expected_groups = sorted({r["group"] for r in selected})
    seeds = sorted({r["trained_seed"] for r in selected})
    paired = defaultdict(dict)
    duplicate = False
    for row in selected:
        key = (row["group"], row["trained_seed"], row["method"])
        duplicate |= key in paired[row["scene_seed"]]
        paired[row["scene_seed"]][key] = row
    success, collisions, times = [], [], []
    expected = {(g, s, m) for g in expected_groups for s in seeds for m in (method, comparator)}
    missing = 0
    for entries in paired.values():
        if set(entries) != expected:
            missing += 1
            continue
        differences, safety, duration = [], [], []
        all_safe = True
        for g in expected_groups:
            success_by_seed, collision_by_seed, time_by_seed = [], [], []
            for s in seeds:
                proposed, reference = entries[g, s, method], entries[g, s, comparator]
                success_by_seed.append(float(proposed["safe_success"])-float(reference["safe_success"]))
                collision_by_seed.append(float(str(proposed["reason"]).endswith("collision"))-float(str(reference["reason"]).endswith("collision")))
                if proposed["safe_success"] and reference["safe_success"]:
                    time_by_seed.append(reference["makespan_s"]-proposed["makespan_s"])
                else:
                    all_safe = False
            differences.append(float(np.mean(success_by_seed)))
            safety.append(float(np.mean(collision_by_seed)))
            if len(time_by_seed) == len(seeds):
                duration.append(float(np.mean(time_by_seed)))
        success.append(float(np.mean(differences)))
        collisions.append(float(np.mean(safety)))
        if all_safe and len(duration) == len(expected_groups):
            times.append(float(np.mean(duration)))
    def interval(values):
        if len(values) < 20:
            return None
        rng = np.random.default_rng(seed)
        values = np.asarray(values, dtype=float)
        draws = values[rng.integers(0, len(values), (resamples, len(values)))].mean(axis=1)
        return np.quantile(draws, [.025, .975]).tolist()
    success_ci, time_ci = interval(success), interval(times)
    difference = float(np.mean(success)) if success else None
    collision_difference = float(np.mean(collisions)) if collisions else None
    higher = success_ci is not None and success_ci[0] > 0
    faster = (time_ci is not None and time_ci[0] > 0 and difference >= 0 and collision_difference <= 0)
    passed = len(seeds) == 3 and not duplicate and missing == 0 and (higher or faster)
    return dict(method=method, comparator=comparator, group=group, passed=bool(passed),
                safe_completion_difference=difference, safe_completion_difference_95ci=success_ci,
                collision_difference=collision_difference, common_safe_time_improvement_95ci=time_ci,
                independent_scene_units=len(success), common_safe_scene_units=len(times), seeds=seeds, groups=expected_groups,
                missing_paired_units=missing, duplicate_record_identity=duplicate, resamples=resamples,
                bootstrap_unit="target scene_seed; seed average within scale, then paired-scale average",
                test="positive success-difference lower95CI OR noninferior point success, collision not worse and positive common-safe-time lower95CI")


def anti_degeneracy_gates(records, per_seed, runs, mechanical, ch4_rows, ch5_rows, frozen_cases=None):
    single = [r for r in records if r["mode"] == "single"]
    multi = [r for r in records if r["mode"] == "multi"]
    single_complete = mechanical.get("single_complete_grid", {}).get("status") == "PASS" and len(single) == 4800
    multi_complete = mechanical.get("multi_complete_grid", {}).get("status") == "PASS" and len(multi) == 2400
    boids3 = _outcomes([r for r in single if r["method"] == "Boids" and r["group"] == "3_1"])
    ar3 = _outcomes([r for r in single if r["method"] == "ARBoids" and r["group"] == "3_1"])
    weights, collisions, identical = {}, [], []
    ar_seeds = sorted({r["trained_seed"] for r in single if r["method"] == "ARBoids"})
    for seed in ar_seeds:
        rows = [r for r in single if r["method"] == "ARBoids" and r["trained_seed"] == seed]
        complete_weight_fields = all(r.get("fusion_weight_mean") is not None and np.isfinite(r["fusion_weight_mean"]) and
                                    r.get("fusion_weight_temporal_std_mean") is not None and np.isfinite(r["fusion_weight_temporal_std_mean"]) for r in rows)
        mean_weight = _mean(r.get("fusion_weight_mean") for r in rows)
        temporal = _mean(r.get("fusion_weight_temporal_std_mean") for r in rows)
        weights[str(seed)] = dict(episode_mean_lambda=mean_weight, within_episode_lambda_std=temporal,
                                 statistic="episode mean of each active member's temporal standard deviation; no between-member substitution",
                                 episodes=len(rows), complete_weight_fields=complete_weight_fields,
                                 interventions=sum(r.get("safety_interventions", 0) for r in rows),
                                 passed=bool(complete_weight_fields and mean_weight is not None and .15 <= mean_weight <= .85 and temporal is not None and temporal > .05))
    for row in per_seed:
        if row["mode"] == "single" and row["method"] == "ARBoids":
            ceiling = .04 if row["group"] in {"3_1", "4_1"} else .06
            if row["collision_rate"] > ceiling + 1e-12:
                collisions.append(dict(group=row["group"], seed=row["seed"], observed=row["collision_rate"], maximum=ceiling))
    for group in ("3_1", "4_1", "5_1", "6_1"):
        outcomes = {method: _outcomes([r for r in single if r["group"] == group and r["method"] == method])
                    for method in ("Boids", "SAC", "ARBoids", "ArrivalCost+Fusion")}
        for a, b in itertools.combinations(outcomes, 2):
            if outcomes[a]["episodes"] and all(outcomes[a][key] == outcomes[b][key] for key in ("success", "time")):
                identical.append(dict(group=group, methods=[a,b]))
    comparisons = [paired_superiority(single, "ARBoids", baseline) for baseline in ("Boids", "SAC")]
    per_scale = [paired_superiority(single, "ARBoids", baseline, group=group) for group in ("3_1", "4_1", "5_1", "6_1") for baseline in ("Boids", "SAC")]
    weight_ok = len(weights) == 3 and all(row["passed"] for row in weights.values())
    single_pass = (single_complete and boids3["success"] is not None and .45 <= boids3["success"] <= .72 and
                   ar3["success"] is not None and .70 <= ar3["success"] <= .88 and weight_ok and not collisions and not identical and all(c["passed"] for c in comparisons))
    result = {"single_target_goldilocks_zone": gate(single_pass,
              "Full4800; Boids3/1 [.45,.72], AR3/1 [.70,.88]; per-seed collision caps4/4/6/6%; genuine temporal lambda variability and preregistered superiority to BOTH Boids and independently trained pure SAC.",
              boids3=boids3, arboids3=ar3, per_seed_weights=weights, collision_failures=collisions,
              identical_baselines=identical, primary_comparisons=comparisons, per_scale_comparisons=per_scale)}
    high = paired_high_capability(single, frozen_cases or {})
    summary = high['equal_seed_by_size']
    s3, s5 = summary[3]['safe_rate']['mean'], summary[5]['safe_rate']['mean']
    t3, t5 = summary[3]['success_time_s']['mean'], summary[5]['success_time_s']['mean']
    gradient = (s3 is not None and s5 is not None and
                (s5 >= s3 + .10 - 1e-12 or (s5 >= s3 and t3 is not None and t5 is not None and t5 <= .85*t3)))
    result["arboids_own_capability_gradient"] = gate(single_complete and high['passed'] and gradient,
        "Verified common high-tier cases: ARBoids three-seed equal-weight3→5 success gain>=10pp OR nondecreasing success and>=15% shorter seed-mean successful time;4/6 retained.", high_tier=high)
    failures, activities, wait_rows, operator_rows = [], [], [], []
    for row in per_seed:
        if row["mode"] == "multi" and row["method"] in {"NearestDistance", "GenericALNS"} and row["collision_rate"] > .06 + 1e-12:
            failures.append(dict(group=row["group"], method=row["method"], seed=row["seed"], collision=row["collision_rate"]))
    multi_outcomes = {}
    for group in ("6_3", "9_4"):
        outcome = {m: _outcomes([r for r in multi if r["group"] == group and r["method"] == m]) for m in ("NearestDistance", "Fixed3Parallel", "NoReinforcement", "GenericALNS")}
        multi_outcomes[group] = outcome
        for method, low, high_bound in (("Fixed3Parallel", .55, .82), ("GenericALNS", .72, .91)):
            rate = outcome[method]["success"]
            if rate is None or not low <= rate <= high_bound:
                failures.append(dict(group=group, method=method, safe_rate=rate, interval=[low,high_bound]))
        proposed = outcome["GenericALNS"]
        for comparator in ("Fixed3Parallel", "NearestDistance"):
            reference = outcome[comparator]
            better = (proposed["success"] is not None and reference["success"] is not None and proposed["collision"] <= reference["collision"] and
                      (proposed["success"] > reference["success"] or (proposed["success"] >= reference["success"] and proposed["time"] is not None and reference["time"] is not None and proposed["time"] < reference["time"])))
            if not better:
                failures.append(dict(group=group, method="GenericALNS", not_better_than=comparator))
        fixed = {(r["scene_sha256"], r["trained_seed"]): (r["reason"], r["elapsed_s"]) for r in multi if r["group"] == group and r["method"] == "Fixed3Parallel"}
        none = {(r["scene_sha256"], r["trained_seed"]): (r["reason"], r["elapsed_s"]) for r in multi if r["group"] == group and r["method"] == "NoReinforcement"}
        if not fixed or fixed == none:
            failures.append(dict(group=group, coincidence="Fixed3Parallel/NoReinforcement"))
        actual = sum(r.get("reinforcement_count", 0) for r in multi if r["group"] == group and r["method"] == "GenericALNS")
        activities.append(dict(group=group, method="GenericALNS", reinforcement_count=actual))
        if actual <= 0:
            failures.append(dict(group=group, missing="actual ALNS reinforcement"))
    for row in multi:
        wait_rows.append(dict(group=row["group"], method=row["method"], seed=row["trained_seed"], wait_for_crew_count=row.get("wait_for_crew_count")))
        if row["method"] == "GenericALNS":
            for event in _event_rows(row):
                if event["kind"] == "schedule":
                    operator_rows.extend(event["decision"].get("metadata", {}).get("alns_operator_history", []))
    adaptive = dict(iterations=len(operator_rows), destroy_operators=sorted({r.get("destroy") for r in operator_rows}),
                    repair_operators=sorted({r.get("repair") for r in operator_rows}),
                    observed_weight_updates=sum(bool(r.get("weights_before")) and r.get("weights_before") != r.get("weights_after") for r in operator_rows))
    adaptive_ok = len(adaptive["destroy_operators"]) >= 3 and len(adaptive["repair_operators"]) >= 2 and adaptive["observed_weight_updates"] > 0
    result["multi_target_goldilocks_and_separation"] = gate(multi_complete and not failures and adaptive_ok and all(row['wait_for_crew_count'] is not None for row in wait_rows) and
        mechanical.get("zero_constraint_violations", {}).get("status") == "PASS" and mechanical.get("shared_multi_controller", {}).get("status") == "PASS",
        "Full2400; Fixed3 [.55,.82], ALNS [.72,.91] on BOTH ratios, actual constrained waiting/reinforcement and multi-operator adaptation; primary collisions<=6% eachseed.",
        failures=failures, outcomes=multi_outcomes, activity=activities, adaptive=adaptive,
        actual_wait_count=sum(row["wait_for_crew_count"] or 0 for row in wait_rows), wait_logs_complete=all(row["wait_for_crew_count"] is not None for row in wait_rows))
    ch4, ch5 = cost_information(ch4_rows), efficacy_information(ch5_rows)
    result["data_volume_and_informativeness"] = gate(ch4["status"] == ch5["status"] == "PASS",
        "Ch4>=15000, every state informative,>=25% nearby active external-crew records; Ch5>=3000 natural unchanged deadlines,>=25% genuine reinforcement,12–45% observed failure and zero window censor; exact P/Q.", ch4=ch4, ch5=ch5)
    result["fusion_weight_non_collapse"] = gate(weight_ok, "Actual active-member temporal variance, not replay-state or between-member variation", per_seed=weights)
    return result


def grouped_acceptance(details, interface_audit, *, release_ready=False):
    """Only these seven groups are mandatory; all component failures survive."""
    def passed(name):
        return details.get(name, {}).get("status") == "PASS"
    def combine(names):
        return all(passed(name) for name in names)
    result = {name: details.get(name, gate(False, "Required measured evidence is missing")) for name in MANDATORY_GROUPS}
    result["lean_core_tests_and_smoke"] = gate(combine(("pytest", "smoke")), "40–60 actual passing core tests, zero skips, plus weight-loaded functional smoke.", checks={name: details.get(name) for name in ("pytest", "smoke")})
    anti = (interface_audit.get("passed") is True and 0 < interface_audit.get("safety_horizon", float("inf")) <= .5 and
            all(interface_audit.get(key) is True for key in ("target_model_decoupled", "confirmed_exit", "pure_sac_zero_bc", "feature_purity")))
    result["anti_cheating_safety_and_sac"] = gate(anti and combine(("evaluation_provenance", "empirical_training_plateau")), "Source plus real-runtime evidence: bounded CV-only emergency projection; removed confirmed targets; independent zero-BC pure SAC; complete training identity.", interface_audit=interface_audit)
    interfaces = interface_audit.get("six_interfaces", {})
    interface_ok = len(interfaces) == 6 and all(value is True for value in interfaces.values()) and interface_audit.get("wrapper_smoke") is True
    result["final_spec_interfaces_and_natural_data"] = gate(interface_ok and combine(("data_volume_and_informativeness", "ch4_schema_and_real_labels", "ch5_schema_and_real_labels", "no_dead_scenario_parameters")), "All six interface contracts, honest attention wrapper smoke, frozen three-split protocol and actual natural-deadline datasets.", interfaces=interfaces, data=details.get("data_volume_and_informativeness"))
    required = ("evaluation_records", "categorical_partition", "physical_holding_duration", "evaluation_provenance", "single_complete_grid", "multi_complete_grid", "zero_constraint_violations", "shared_multi_controller", "frozen_dataset_manifest", "release_evidence_integrity", "measured_report_figures")
    result["release_integrity"] = gate(release_ready and combine(required), "All raw evidence reconciled, source/results SHA-bound, credential scan passed; publication remains forbidden until every mandatory group passes.", component_status={name: details.get(name, {}).get("status", "MISSING") for name in required})
    return result
