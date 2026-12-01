"""v1.1 anti-degeneration gates computed from retained measured evidence.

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


def anti_degeneracy_gates(records, per_seed, runs, mechanical, ch4_rows, ch5_rows):
    result = {}
    single = [r for r in records if r["mode"] == "single"]
    multi = [r for r in records if r["mode"] == "multi"]
    single_complete = mechanical["single_complete_grid"]["status"] == "PASS"
    multi_complete = mechanical["multi_complete_grid"]["status"] == "PASS"
    boids3 = _outcomes([r for r in single if r["method"] == "Boids" and r["group"] == "3_1"])
    high = {m: _outcomes([r for r in single if r["method"] == "Boids" and r["group"] == f"{m}_1" and r.get("difficulty") == "high"]) for m in (3, 4, 5, 6)}
    gradient = any(high[m]["success"] is not None and high[3]["success"] is not None and
                   (high[m]["success"] >= high[3]["success"] + .05 - 1e-10 or
                    (high[m]["success"] >= high[3]["success"] and high[m]["time"] is not None and high[3]["time"] is not None and high[m]["time"] <= .9 * high[3]["time"])) for m in (5, 6))
    result["nontrivial_difficulty_and_capability_gradient"] = gate(
        single_complete and boids3["success"] is not None and .55 <= boids3["success"] <= .85 and gradient,
        "Boids 3/1 success in [.55,.85]; high-tier 5/6 improves >=5 percentage points or >=10% time without lower success.",
        boids3=boids3, high_tier_by_size=high, capability_gradient=gradient)
    fusion = [r for r in single if r["method"] == "ARBoids"]
    weights = {}
    for seed in sorted({r["trained_seed"] for r in fusion}):
        rows = [r for r in fusion if r["trained_seed"] == seed]
        weights[str(seed)] = {"episode_mean_lambda": _mean(r.get("fusion_weight_mean") for r in rows),
                              "within_episode_lambda_std": _mean(r.get("fusion_weight_std") for r in rows),
                              "interventions": sum(r.get("safety_interventions", 0) for r in rows),
                              "safety_enabled_every_episode": all(r.get("effective_world_config", {}).get("safety_enabled", True) for r in rows)}
    weight_ok = len(weights) >= 3 and all(v["episode_mean_lambda"] is not None and .15 <= v["episode_mean_lambda"] <= .85 and
                                         v["within_episode_lambda_std"] is not None and v["within_episode_lambda_std"] > 1e-5 and
                                         v["interventions"] > 0 and v["safety_enabled_every_episode"] for v in weights.values())
    result["fusion_weight_non_collapse"] = gate(single_complete and weight_ok,
        "Each fusion seed has active-vessel episode-mean lambda in [.15,.85], nonconstant state-dependent weights, and observed common safety interventions.", per_seed=weights)

    identical, improvements = [], []
    methods = ("Boids", "SAC", "ARBoids", "ArrivalCost+Fusion")
    for group in ("3_1", "4_1", "5_1", "6_1"):
        outcomes = {m: _outcomes([r for r in single if r["group"] == group and r["method"] == m]) for m in methods}
        for a, b in itertools.combinations(methods, 2):
            if outcomes[a]["success"] is not None and all(outcomes[a][k] == outcomes[b][k] for k in ("success", "time")):
                identical.append({"group": group, "methods": [a, b]})
        for method in ("ARBoids", "ArrivalCost+Fusion"):
            b, f = outcomes["Boids"], outcomes[method]
            by_seed = defaultdict(list)
            for r in single:
                if r["group"] == group and r["method"] in ("Boids", method):
                    by_seed[r["scene_sha256"]].append(r)
            paired = []
            for rows in by_seed.values():
                a = [r["makespan_s"] for r in rows if r["method"] == "Boids" and r["safe_success"]]
                z = [r["makespan_s"] for r in rows if r["method"] == method and r["safe_success"]]
                # Require all seed repetitions to succeed for matched-time inference.
                if len(a) == len(z) == len(weights):
                    paired.append(float(np.mean(a) - np.mean(z)))
            ci = None
            if len(paired) >= 20:
                rng = np.random.default_rng(9817)
                samples = np.asarray(paired)
                means = samples[rng.integers(0, len(samples), (2000, len(samples)))].mean(axis=1)
                ci = np.quantile(means, [.025, .975]).tolist()
            higher_success = f["success"] is not None and b["success"] is not None and f["success"] >= b["success"] + .03 - 1e-10
            faster_safe = (ci is not None and ci[0] > 0 and f["success"] >= b["success"] and f["collision"] <= b["collision"] + .01)
            improvements.append({"group": group, "method": method, "success_gain": None if f["success"] is None or b["success"] is None else f["success"]-b["success"],
                                 "paired_safe_scene_count": len(paired), "paired_Boids_minus_fusion_time_95ci": ci,
                                 "clear_improvement": bool(higher_success or faster_safe)})
    result["baseline_statistical_separation"] = gate(single_complete and not identical and any(r["clear_improvement"] for r in improvements),
        "No two method success/time summaries coincide at any scale; fusion improves >=3 percentage points or has positive paired safe-time 95% CI with preserved safety.",
        identical_pairs=identical, comparisons=improvements, bootstrap_unit="scene; seed outcomes averaged within each scene")

    performance_failures = []
    for row in per_seed:
        if row["mode"] != "single" or row["method"] != "ARBoids":
            continue
        limit = {"3_1": .8, "4_1": .85, "5_1": .88, "6_1": .88}[row["group"]]
        collision_limit = .03 if row["group"] in ("3_1", "4_1") else .05
        if row["safe_completion_rate"] < limit - 1e-10 or row["collision_rate"] > collision_limit + 1e-10:
            performance_failures.append({"group": row["group"], "seed": row["seed"], "success": row["safe_completion_rate"], "collision": row["collision_rate"]})
    learning = learning_improvement(runs)
    result["control_safety_and_performance"] = gate(single_complete and not performance_failures and len(learning) >= 6 and all(r["passed"] for r in learning),
        "Every fusion seed meets 80/85/88/88% success and 3/3/5/5% collision ceilings; both learned roles show a measured rise followed by their separately checked plateau.",
        failures=performance_failures, learning=learning)

    multi_failures, activities, logs = [], [], []
    single_seeds = set(weights)
    multi_seeds = {str(r["trained_seed"]) for r in multi}
    if single_seeds != multi_seeds or len(multi_seeds) < 3:
        multi_failures.append("multi-target evaluations must use every fusion training seed")
    for row in per_seed:
        if row["mode"] == "multi" and row["method"] in ("NearestDistance", "GenericALNS"):
            if row["collision_rate"] > .05 + 1e-10 or (row["method"] == "GenericALNS" and row["group"] == "9_4" and row["safe_completion_rate"] < .9 - 1e-10):
                multi_failures.append({"group": row["group"], "method": row["method"], "seed": row["seed"], "success": row["safe_completion_rate"], "collision": row["collision_rate"]})
    for group in ("6_3", "9_4"):
        for method in ("NearestDistance", "GenericALNS"):
            rows = [r for r in multi if r["group"] == group and r["method"] == method]
            count = sum(r.get("reinforcement_count", 0) for r in rows)
            activities.append({"group": group, "method": method, "reinforcement_count": count})
            if count <= 0:
                multi_failures.append(f"{group}/{method}: no observed reinforcement")
        near = _outcomes([r for r in multi if r["group"] == group and r["method"] == "NearestDistance"])
        none = _outcomes([r for r in multi if r["group"] == group and r["method"] == "NoReinforcement"])
        if near["success"] == none["success"] and near["time"] == none["time"]:
            multi_failures.append(f"{group}: nearest and no-reinforcement outcomes coincide")
    for r in multi:
        if r["method"] != "GenericALNS":
            continue
        for event in _event_rows(r):
            if event["kind"] == "schedule":
                logs.extend(event["decision"].get("metadata", {}).get("alns_operator_history", []))
    adaptive = {"iterations": len(logs), "destroy_operators": sorted({r.get("destroy") for r in logs}),
                "repair_operators": sorted({r.get("repair") for r in logs}),
                "weighted_iterations": sum(bool(r.get("weights_after")) and bool(r.get("weights_before")) for r in logs),
                "observed_weight_updates": sum(r.get("weights_after") != r.get("weights_before") for r in logs)}
    adaptive_ok = (len(adaptive["destroy_operators"]) >= 3 and len(adaptive["repair_operators"]) >= 2 and
                   adaptive["weighted_iterations"] > 0 and adaptive["observed_weight_updates"] > 0)
    result["multi_target_3seed_and_reinforcement_activity"] = gate(multi_complete and len(multi) >= 2400 and not multi_failures and adaptive_ok and mechanical["zero_constraint_violations"]["status"] == "PASS" and mechanical.get("shared_multi_controller", {}).get("status") == "PASS",
        "All four schedulers × two groups × every fusion seed × 100 scenarios, meaningful reinforcement, calibrated planning and actual adaptive ALNS histories.",
        episodes=len(multi), failures=multi_failures, activity=activities, adaptive=adaptive)
    ch4 = cost_information(ch4_rows)
    ch5 = efficacy_information(ch5_rows)
    result["data_volume_and_informativeness"] = gate(ch4["status"] == ch5["status"] == "PASS",
        "At least 10,000 informative real configuration futures and 2,000 balanced task futures; no label fabrication or outcome-based deletion.", ch4=ch4, ch5=ch5)
    return result
