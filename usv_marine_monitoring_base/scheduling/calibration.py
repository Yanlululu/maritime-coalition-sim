"""Development-only calibration of an analytic planning surrogate.

Version 2 estimates separate success frequencies and duration ratios for every
coalition size (3..6) and motion tier (low/medium/high), shrinking sparse cells
towards their motion pool and the measured overall pool. Size effects need not
be monotone. This is an interpretable empirical estimator, not a learned set
encoder or a replacement for physical rollout. Inference never advances time.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from math import exp, isfinite, log, pi
from pathlib import Path
from typing import Any, Mapping

from .model_core import (
    AnalyticEfficacyEstimator, BaseEfficacyEstimator, EfficacyEstimate,
    estimated_travel_time, state_maps, target_motion_features,
)

CALIBRATION_SCHEMA = "usv-planning-efficacy-calibration-v1"
CALIBRATION_METHOD = "size_motion_beta_shrinkage"
LEGACY_METHOD = "monotone_platt_and_duration_scale"
MOTION_TIERS = ("low", "medium", "high")
MOTION_FEATURES = ("speed_ratio", "turn_over_hold")
DEVELOPMENT_SPLITS = {"dev", "development", "validation"}


def _sigmoid(value):
    value = max(-40.0, min(40.0, float(value)))
    return 1.0 / (1.0 + exp(-value))


def _logit(value):
    value = max(1e-6, min(1.0 - 1e-6, float(value)))
    return log(value / (1.0 - value))


def _horizon_view(state, target_id, horizon):
    """Temporary planning view; preserve every physical value in the input."""
    now = float(state.get("time", 0.0))
    targets = []
    for target in state.get("targets", []):
        if int(target["id"]) != int(target_id):
            targets.append(target)
            continue
        deadline = target.get("deadline")
        limit = now + horizon
        if deadline is not None and isfinite(float(deadline)):
            limit = min(limit, float(deadline))
        targets.append({**target, "deadline": limit})
    return {**state, "targets": targets}


def _base_prediction(state, target_id, members, horizon):
    view = _horizon_view(state, target_id, horizon)
    usvs, targets = state_maps(view)
    target = targets[int(target_id)]
    effective = set(int(uid) for uid in target.get("effective", []))
    now = float(state.get("time", 0.0))
    arrivals = {uid: now if uid in effective else now + estimated_travel_time(
        view, usvs[uid], target, usvs[uid].get("position", [0.0, 0.0]), now) for uid in members}
    start = max(arrivals.values(), default=now)
    base = AnalyticEfficacyEstimator().estimate(view, target_id, members, start_time=start, arrival_times=arrivals)
    return base, max(0.0, start - now)


def _motion_classifier(observations):
    import numpy as np

    vectors = np.asarray([[row["motion_features"][key] for key in MOTION_FEATURES] for row in observations])
    centroids = {}
    for tier in MOTION_TIERS:
        selected = [vectors[index] for index, row in enumerate(observations) if row["declared_motion"] == tier]
        if selected:
            centroids[tier] = np.mean(selected, axis=0).tolist()
    severity = vectors[:, 0] + vectors[:, 1] / pi
    return {"preferred_source": "target.difficulty", "feature_names": list(MOTION_FEATURES),
            "physical_scaling": "effective bounds = nominal bounds * config.L_agi * target.agility",
            "fallback": "nearest_development_motion_centroid" if centroids else "development_severity_quantiles",
            "centroids": centroids, "feature_scales": np.maximum(np.std(vectors, axis=0), 1e-6).tolist(),
            "feature_min": np.min(vectors, axis=0).tolist(), "feature_max": np.max(vectors, axis=0).tolist(),
            "severity_formula": "speed_ratio + turn_over_hold / pi",
            "severity_quantile_edges": np.quantile(severity, [1 / 3, 2 / 3]).tolist()}


def _classify_motion(target, features, classifier):
    declared = str(target.get("difficulty", "")).lower()
    if declared in MOTION_TIERS:
        return declared, "target.difficulty"
    centroids = classifier["centroids"]
    if centroids:
        values = [features[key] for key in MOTION_FEATURES]
        tier = min(centroids, key=lambda name: (
            sum(((value - center) / scale) ** 2 for value, center, scale in zip(values, centroids[name], classifier["feature_scales"])),
            MOTION_TIERS.index(name)))
        return tier, "physical_development_centroid"
    severity = features["speed_ratio"] + features["turn_over_hold"] / pi
    lower, upper = classifier["severity_quantile_edges"]
    return ("low" if severity <= lower else "medium" if severity <= upper else "high"), "physical_development_quantile"


def _pool_summary(rows, *, prior_probability, probability_strength, prior_log_ratio,
                  time_strength, probability_fallback, time_fallback):
    import numpy as np

    n = len(rows)
    successes = sum(int(row["success"]) for row in rows)
    failures = n - successes
    weights = [row.get("sampling_weight", 1.0) for row in rows]
    weight_sum, weight_sq = sum(weights), sum(w * w for w in weights)
    effective_n = weight_sum * weight_sum / weight_sq if weight_sq else 0.0
    success_sum = sum(w * row["success"] for w, row in zip(weights, rows))
    success_mass = effective_n * success_sum / weight_sum if weight_sum else 0.0
    alpha = success_mass + probability_strength * prior_probability
    beta = effective_n - success_mass + probability_strength * (1.0 - prior_probability)
    times = [row["measured_time"] for row in rows if row["success"]]
    ratios = [row["log_duration_ratio"] for row in rows if row["success"]]
    time_weights = [row.get("sampling_weight", 1.0) for row in rows if row["success"]]
    time_weight_sum = sum(time_weights)
    time_effective_n = time_weight_sum ** 2 / sum(w * w for w in time_weights) if time_weights else 0.0
    count = len(times)
    if count + time_strength <= 0:
        raise ValueError("A duration pool needs measured successful times or an explicit measured fallback.")
    weighted_log_mean = sum(w * ratio for w, ratio in zip(time_weights, ratios)) / time_weight_sum if time_weight_sum else 0.0
    log_ratio = (time_effective_n * weighted_log_mean + time_strength * prior_log_ratio) / (time_effective_n + time_strength)
    return {
        "n": n, "success": successes, "fail": failures, "unique_state_count": len({row["state_id"] for row in rows}),
        "sampling_weight_sum": weight_sum, "sampling_weight_sum_sq": weight_sq,
        "weighted_success_sum": success_sum, "weighted_fail_sum": weight_sum - success_sum,
        "effective_n": effective_n, "probability_likelihood_success": success_mass,
        "probability": alpha / (alpha + beta), "beta_alpha": alpha, "beta_beta": beta,
        "prior_probability": prior_probability, "prior_strength": probability_strength,
        "shrinkage_weight": probability_strength / (effective_n + probability_strength),
        "fallback": "none" if n else probability_fallback,
        "time_n": count, "time_sum_s": float(sum(times)),
        "time_mean_s": float(np.mean(times)) if count else None,
        "time_median_s": float(np.median(times)) if count else None,
        "time_min_s": float(min(times)) if count else None, "time_max_s": float(max(times)) if count else None,
        "log_duration_ratio_sum": float(sum(ratios)), "log_duration_ratio": log_ratio,
        "duration_scale": exp(log_ratio), "duration_prior_scale": exp(prior_log_ratio),
        "time_prior_strength": time_strength, "time_shrinkage_weight": time_strength / (time_effective_n + time_strength),
        "time_effective_n": time_effective_n, "time_sampling_weight_sum": time_weight_sum,
        "weighted_time_mean_s": sum(w * value for w, value in zip(time_weights, times)) / time_weight_sum if time_weight_sum else None,
        "time_fallback": "none" if count else time_fallback,
        "motion_feature_mean": {key: float(np.mean([row["motion_features"][key] for row in rows])) if n else None for key in MOTION_FEATURES},
    }


def fit_efficacy_calibration(records, *, min_samples=12, probability_strength=4.0,
                            motion_strength=4.0, time_strength=4.0, ridge=None, max_iterations=None):
    """Fit from measured Ch5-style development samples, returning an artifact.

    Required fields: split, planning_global_state, target_id, members,
    target_confirmed, remaining_confirmation_time_s, future_elapsed_s,
    future_horizon_s, physics_steps, scene_id, checkpoint_sha256, and equal
    state_hash_before/state_hash_after. Failed/censored outcomes keep null times.
    Legacy samples need a common observation horizon. Natural-landmarks-v12
    samples instead run to their own unchanged natural deadline, without window
    censoring. Measured safe-success times are required. There
    are no size-monotonicity constraints. Each of the twelve cells reports its
    actual counts, successful-time statistics, shrinkage and fallback. Success
    frequencies use Beta pseudo-counts explicitly separate from observed n.
    The time ratio uses observed time / (estimated approach + remaining hold).
    Pressure-protocol records are excluded even on the dev split: their
    designed deadline frequencies do not estimate natural-distribution risk.
    Legacy optimizer keywords remain accepted but are recorded as unused.
    """
    import numpy as np

    records = list(records)
    if len(records) < max(2, int(min_samples)):
        raise ValueError(f"Need at least {max(2, int(min_samples))} measured development samples.")
    if not all(isfinite(float(value)) and float(value) > 0 for value in (probability_strength, motion_strength, time_strength)):
        raise ValueError("Shrinkage strengths must be finite positive pseudo-counts.")
    natural_deadline = all(row.get("sampling_protocol") == "natural-landmarks-v12" for row in records)
    if not natural_deadline and any(row.get("sampling_protocol") == "natural-landmarks-v12" for row in records):
        raise ValueError("Do not mix natural-deadline and legacy fixed-window calibration protocols.")
    probabilities, labels, measured_times, raw_times, observations = [], [], [], [], []
    horizons, splits, scenes, controllers, state_ids = set(), set(), set(), set(), set()
    for index, row in enumerate(records):
        if str(row.get("sampling_protocol", "")).startswith("pressure-") or row.get("natural_distribution_calibration_eligible") is False:
            raise ValueError(f"Sample {index}: pressure or explicitly ineligible records cannot be used for natural-distribution calibration, including on the dev split.")
        weight = float(row.get("sampling_weight", 1.0))
        if not isfinite(weight) or weight <= 0:
            raise ValueError(f"Sample {index}: sampling_weight must be finite and positive.")
        if "reference_joint_probability" in row and "proposal_joint_probability" in row:
            reference, proposal = float(row["reference_joint_probability"]), float(row["proposal_joint_probability"])
            if not (0 < reference <= 1 and 0 < proposal <= 1) or abs(weight - reference / proposal) > 1e-8 * max(1.0, weight):
                raise ValueError(f"Sample {index}: sampling_weight must equal the declared reference/proposal probability ratio.")
        split = str(row.get("split", ""))
        if split not in DEVELOPMENT_SPLITS:
            raise ValueError(f"Sample {index}: calibration is development-only, never eval/test/train by implicit reuse.")
        if row.get("physics_steps", 0) <= 0 or not isfinite(float(row.get("future_elapsed_s", 0.0))) or float(row.get("future_elapsed_s", 0.0)) <= 0.0:
            raise ValueError(f"Sample {index}: a positive measured physical future is required.")
        before, after = row.get("state_hash_before"), row.get("state_hash_after")
        if not isinstance(before, str) or len(before) != 64 or before != after:
            raise ValueError(f"Sample {index}: exact state-restoration identity is missing.")
        controller = row.get("checkpoint_sha256")
        if not isinstance(controller, str) or len(controller) != 64 or not row.get("scene_id"):
            raise ValueError(f"Sample {index}: scene and controller checkpoint provenance are required.")
        horizon = float(row.get("future_horizon_s", 0.0))
        if not isfinite(horizon) or horizon <= 0 or float(row["future_elapsed_s"]) > horizon + 1e-6:
            raise ValueError(f"Sample {index}: invalid declared physical observation horizon.")
        state = row.get("planning_global_state")
        if not isinstance(state, Mapping):
            raise ValueError(f"Sample {index}: the measured planning_global_state is required.")
        tid, members = int(row["target_id"]), [int(i) for i in row["members"]]
        usvs, targets = state_maps(state)
        if tid not in targets or targets[tid].get("confirmed", False) or not 3 <= len(set(members)) == len(members) <= 6 or any(uid not in usvs for uid in members):
            raise ValueError(f"Sample {index}: invalid unconfirmed target/coalition snapshot.")
        confirmed = row.get("target_confirmed")
        if not isinstance(confirmed, bool):
            raise ValueError(f"Sample {index}: target_confirmed must be a measured boolean.")
        success = row.get("safe_target_confirmation", confirmed and not row.get("collision", False))
        if not isinstance(success, bool) or (success and (not confirmed or row.get("collision", False))):
            raise ValueError(f"Sample {index}: safe confirmation must be collision-free observed confirmation.")
        measured = row.get("remaining_confirmation_time_s")
        if confirmed != (measured is not None):
            raise ValueError(f"Sample {index}: unsuccessful/censored durations must remain null.")
        if confirmed and (not isfinite(float(measured)) or measured <= 0 or measured > float(row["future_elapsed_s"]) + 1e-6):
            raise ValueError(f"Sample {index}: inconsistent measured confirmation time.")
        if natural_deadline:
            deadline = targets[tid].get("deadline")
            if deadline is None or not isfinite(float(deadline)) or abs(horizon - (float(deadline) - float(state.get("time", 0.0)))) > 1e-6:
                raise ValueError(f"Sample {index}: natural observation horizon must equal deadline minus snapshot time.")
            if row.get("right_censored") is not False:
                raise ValueError(f"Sample {index}: natural-deadline calibration requires an observed terminal outcome, not window censoring.")
            observed_time = float(state.get("time", 0.0))
            identities = ((row.get("source_deadline_s"), float(deadline)),
                          (row.get("snapshot_time_s"), observed_time),
                          (row.get("target_spec", {}).get("deadline"), float(deadline)))
            if any(value is not None and (not isfinite(float(value)) or abs(float(value) - expected) > 1e-6)
                   for value, expected in identities):
                raise ValueError(f"Sample {index}: source deadline/snapshot identity disagrees with the measured planning state.")
        base, arrival_delay = _base_prediction(state, tid, members, horizon)
        target = targets[tid]
        required_hold = max(0.0, float(target.get("T_hold", state.get("config", {}).get("T_hold", 10.0))) - float(target.get("hold", 0.0)))
        reference_time = arrival_delay + max(required_hold, float(state.get("config", {}).get("dt_sim", 0.05)))
        observation = {"size": len(members), "declared_motion": str(target.get("difficulty", "")).lower(),
                       "motion_features": target_motion_features(state, target, members), "success": success, "sampling_weight": weight,
                       "measured_time": float(measured) if success else None, "state_id": before,
                       "arrival_delay": arrival_delay, "remaining_hold": required_hold,
                       "reference_time": reference_time, "log_duration_ratio": log(float(measured) / reference_time) if success else None}
        observations.append(observation)
        probabilities.append(float(base.probability))
        labels.append(float(success))
        if success:
            raw = arrival_delay + float(base.service_time)
            if raw <= 0.0 or float(measured) <= 0.0:
                raise ValueError("Positive remaining durations are required for duration calibration.")
            measured_times.append(float(measured))
            raw_times.append(raw)
        horizons.add(horizon)
        splits.add(split)
        scenes.add(str(row["scene_id"]))
        controllers.add(controller)
        state_ids.add(before)
    if len(horizons) != 1 and not natural_deadline:
        raise ValueError("Use a single declared future_horizon_s per calibration; do not mix observation windows.")
    if not measured_times:
        raise ValueError("Duration calibration needs at least one measured successful development outcome.")
    y = np.asarray(labels)
    classifier = _motion_classifier(observations)
    for row in observations:
        row["motion"], row["motion_source"] = _classify_motion({"difficulty": row["declared_motion"]}, row["motion_features"], classifier)
    overall = _pool_summary(observations, prior_probability=0.5, probability_strength=1.0,
                            prior_log_ratio=0.0, time_strength=0.0,
                            probability_fallback="beta_half_half_prior", time_fallback="unavailable")
    motion_pools, bins = {}, {}
    for tier in MOTION_TIERS:
        rows = [row for row in observations if row["motion"] == tier]
        pool = _pool_summary(rows, prior_probability=overall["probability"], probability_strength=motion_strength,
                             prior_log_ratio=overall["log_duration_ratio"], time_strength=time_strength,
                             probability_fallback="global_pool", time_fallback="global_pool")
        motion_pools[tier] = pool
        for size in range(3, 7):
            cell = _pool_summary([row for row in rows if row["size"] == size],
                                 prior_probability=pool["probability"], probability_strength=probability_strength,
                                 prior_log_ratio=pool["log_duration_ratio"], time_strength=time_strength,
                                 probability_fallback="motion_pool" if pool["n"] else "global_pool",
                                 time_fallback="motion_pool" if pool["time_n"] else "global_pool")
            bins[f"{size}:{tier}"] = {"size": size, "motion": tier, **cell}
    calibrated = np.asarray([bins[f"{row['size']}:{row['motion']}"]["probability"] for row in observations])
    fitted_times = [max(row["arrival_delay"] + row["remaining_hold"],
                        bins[f"{row['size']}:{row['motion']}"]["duration_scale"] * row["reference_time"])
                    for row in observations if row["success"]]
    canonical = json.dumps(records, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return {
        "schema": CALIBRATION_SCHEMA, "artifact_version": 2, "method": CALIBRATION_METHOD,
        "weighting": {"method": "self_normalized_importance_with_kish_effective_sample_size",
                      "field": "sampling_weight", "missing_weight": 1.0,
                      "reference": "declared experimental reference distribution, not real mission prevalence",
                      "conditioned_on_reached_natural_landmarks": natural_deadline},
        "parameters": {"global": overall, "motion": motion_pools, "bins": bins,
                       "shrinkage": {"global_beta_prior": [0.5, 0.5], "probability_strength": float(probability_strength),
                                     "motion_strength": float(motion_strength), "time_strength": float(time_strength)}},
        "motion_classifier": classifier,
        "prediction_horizon_s": max(horizons),
        "prediction_horizon_policy": "natural_task_deadline" if natural_deadline else "fixed_observation_window",
        "observation_horizon_summary": {"minimum_s": min(horizons), "maximum_s": max(horizons),
                                        "distinct_values": len(horizons),
                                        "maximum_is_prediction_cap": not natural_deadline},
        "provenance": {"splits": sorted(splits), "samples": len(records), "successes": int(sum(labels)),
                       "sampling_protocols": sorted({str(row.get("sampling_protocol", "legacy_natural")) for row in records}),
                       "success_definition": "collision-free observed target confirmation",
                       "failures": int(len(labels) - sum(labels)), "scene_ids": sorted(scenes),
                       "checkpoint_sha256": sorted(controllers), "unique_state_count": len(state_ids),
                       "samples_sha256": hashlib.sha256(canonical).hexdigest()},
        "development_fit_diagnostics": {
            "brier_before": float(np.average((np.asarray(probabilities) - y) ** 2, weights=[row["sampling_weight"] for row in observations])),
            "brier_after": float(np.average((calibrated - y) ** 2, weights=[row["sampling_weight"] for row in observations])),
            "brier_weighting": "sampling_weight",
            "duration_error_weighting": "unweighted descriptive median of successful records",
            "brier_after_scope": "in-sample cell probabilities before future time-budget adjustment",
            "duration_median_absolute_error_before_s": float(np.median(np.abs(np.asarray(raw_times) - measured_times))),
            "duration_median_absolute_error_after_scale_s": float(np.median(np.abs(np.asarray(fitted_times) - measured_times))),
            "observed_bins": sum(cell["n"] > 0 for cell in bins.values()), "total_bins": 12,
            "motion_label_sources": {source: sum(row["motion_source"] == source for row in observations) for source in sorted({row["motion_source"] for row in observations})},
            "legacy_optimizer_arguments_ignored": {"ridge": ridge, "max_iterations": max_iterations},
            "diagnostics_are_in_sample": True, "heldout_validation_performed": False,
        },
        "interpretation": "Development-only size x motion empirical calibration with explicit pooled shrinkage. Size ranking is learned from each cell's observed outcomes, with no monotonicity assumption. Durations are success-conditioned planning estimates; failures remain censored. Not a holdout result or physical clock.",
    }


class CalibratedEfficacyEstimator(BaseEfficacyEstimator):
    def __init__(self, artifact):
        artifact = deepcopy(dict(artifact))
        self._method = artifact.get("method")
        if artifact.get("schema") != CALIBRATION_SCHEMA or self._method not in {CALIBRATION_METHOD, LEGACY_METHOD}:
            raise ValueError("Unsupported efficacy calibration artifact.")
        parameters = artifact.get("parameters", {})
        self.horizon = float(artifact["prediction_horizon_s"])
        self.horizon_policy = artifact.get("prediction_horizon_policy", "fixed_observation_window")
        if self.horizon_policy not in {"fixed_observation_window", "natural_task_deadline"}:
            raise ValueError("Unknown calibration observation-horizon policy.")
        if not isfinite(self.horizon) or self.horizon <= 0:
            raise ValueError("The declared calibration horizon must be finite and positive.")
        provenance = artifact.get("provenance", {})
        splits = set(provenance.get("splits", []))
        if not splits or not splits <= DEVELOPMENT_SPLITS or provenance.get("samples", 0) < 2 or provenance.get("successes", 0) < 1 or provenance.get("failures", -1) < 0:
            raise ValueError("Calibration must have measured development provenance and successful duration evidence.")
        if provenance["successes"] + provenance["failures"] != provenance["samples"]:
            raise ValueError("Calibration outcome counts must partition the actual samples.")
        if not provenance.get("scene_ids") or not provenance.get("checkpoint_sha256"):
            raise ValueError("Calibration needs scene and controller identities.")
        if not isinstance(provenance.get("samples_sha256"), str) or len(provenance["samples_sha256"]) != 64:
            raise ValueError("Calibration sample content identity is required.")
        if self._method == LEGACY_METHOD:
            if provenance["failures"] < 1:
                raise ValueError("Legacy Platt calibration requires both outcome classes.")
            self.intercept, self.slope, self.duration_scale = (float(parameters[k]) for k in ("intercept", "slope", "duration_scale"))
            if not all(isfinite(x) for x in (self.intercept, self.slope, self.duration_scale)) or self.slope < 0.0 or self.duration_scale <= 0.0:
                raise ValueError("Invalid legacy monotone calibration parameters.")
        else:
            if artifact.get("artifact_version", 0) < 2:
                raise ValueError("Size/motion calibration requires artifact_version >= 2.")
            self._bins = parameters.get("bins", {})
            expected = {f"{size}:{tier}" for size in range(3, 7) for tier in MOTION_TIERS}
            if set(self._bins) != expected:
                raise ValueError("Every one of the twelve size/motion bins must be explicit, including missing bins.")
            for key, cell in self._bins.items():
                if key != f"{cell.get('size')}:{cell.get('motion')}":
                    raise ValueError(f"{key}: stratum identity does not match its key.")
                if any(not isinstance(cell.get(field), int) or cell[field] < 0 for field in ("n", "success", "fail", "time_n")):
                    raise ValueError(f"{key}: actual counts must be nonnegative integers.")
                if cell["success"] + cell["fail"] != cell["n"] or cell["time_n"] != cell["success"]:
                    raise ValueError(f"{key}: outcomes and observed successful durations must partition actual samples.")
                for field in ("probability", "shrinkage_weight", "time_shrinkage_weight"):
                    if not isfinite(float(cell.get(field, float("nan")))) or not 0 <= cell[field] <= 1:
                        raise ValueError(f"{key}: invalid probability or explicit shrinkage weight.")
                if not isfinite(float(cell.get("duration_scale", 0.0))) or cell["duration_scale"] <= 0:
                    raise ValueError(f"{key}: a positive measured/fallback duration scale is required.")
                if cell.get("fallback") not in {"none", "motion_pool", "global_pool"} or cell.get("time_fallback") not in {"none", "motion_pool", "global_pool"}:
                    raise ValueError(f"{key}: missing explicit fallback provenance.")
                strength, prior = float(cell["prior_strength"]), float(cell["prior_probability"])
                if not isfinite(strength) or strength <= 0 or not isfinite(prior) or not 0 <= prior <= 1:
                    raise ValueError(f"{key}: invalid explicit Beta prior.")
                effective_n = float(cell.get("effective_n", cell["n"]))
                success_mass = float(cell.get("probability_likelihood_success", cell["success"]))
                if not (isfinite(effective_n) and 0 <= success_mass <= effective_n <= cell["n"] + 1e-8):
                    raise ValueError(f"{key}: invalid effective sample mass.")
                expected_probability = (success_mass + strength * prior) / (effective_n + strength)
                if abs(cell["probability"] - expected_probability) > 1e-10 or abs(cell["shrinkage_weight"] - strength / (effective_n + strength)) > 1e-10:
                    raise ValueError(f"{key}: probability/shrinkage does not follow its recorded empirical counts.")
            if sum(cell["n"] for cell in self._bins.values()) != provenance["samples"] or sum(cell["success"] for cell in self._bins.values()) != provenance["successes"]:
                raise ValueError("Stratum counts must agree with the recorded calibration sample totals.")
            self._classifier = artifact["motion_classifier"]
            if self._classifier.get("feature_names") != list(MOTION_FEATURES) or any(not isfinite(float(value)) or value <= 0 for value in self._classifier["feature_scales"]):
                raise ValueError("Invalid physical motion classifier.")
        self._artifact = artifact
        self._base = AnalyticEfficacyEstimator()
        self._parameter_digest = hashlib.sha256(json.dumps(
            {"method": self._method, "parameters": parameters, "motion_classifier": artifact.get("motion_classifier")},
            sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()

    @classmethod
    def from_json(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8-sig")))

    @classmethod
    def fit(cls, records, **kwargs):
        return cls(fit_efficacy_calibration(records, **kwargs))

    def to_dict(self):
        return deepcopy(self._artifact)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self._artifact, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    def cache_key(self):
        return (type(self).__qualname__, self._parameter_digest, self.horizon, self.horizon_policy,
                self._artifact["provenance"]["samples_sha256"])

    @property
    def calibration_identity(self):
        return {"schema": CALIBRATION_SCHEMA, "method": self._method,
                "artifact_version": self._artifact.get("artifact_version", 1),
                "legacy_global_calibration": self._method == LEGACY_METHOD,
                "bin_counts": {key: cell["n"] for key, cell in getattr(self, "_bins", {}).items()},
                "samples_sha256": self._artifact["provenance"]["samples_sha256"],
                "prediction_horizon_s": self.horizon,
                "prediction_horizon_policy": self.horizon_policy,
                "checkpoint_sha256": list(self._artifact["provenance"]["checkpoint_sha256"])}

    def estimate(self, global_state, target_id, members, *, start_time, arrival_times):
        _, targets = state_maps(global_state)
        target = targets[int(target_id)]
        horizon = self.horizon
        if self.horizon_policy == "natural_task_deadline":
            if target.get("deadline") is None or not isfinite(float(target["deadline"])):
                raise ValueError("Natural-deadline calibration requires a finite observable target deadline.")
            horizon = max(0.0, float(target["deadline"]) - float(global_state.get("time", 0.0)))
        view = _horizon_view(global_state, target_id, horizon)
        base = self._base.estimate(view, target_id, members, start_time=start_time, arrival_times=arrival_times)
        delay = max(0.0, start_time - float(global_state.get("time", 0.0)))
        remaining_hold = max(0.0, float(target.get("T_hold", global_state.get("config", {}).get("T_hold", 10.0))) - float(target.get("hold", 0.0)))
        diagnostics = {
            "kind": self._method, "calibrated": True, "planning_only": True,
            "prediction_horizon_s": horizon, "prediction_horizon_policy": self.horizon_policy,
            "raw_probability": base.probability,
            "raw_service_time_s": base.service_time,
            "calibration_samples_sha256": self._artifact["provenance"]["samples_sha256"],
        }
        if self._method == LEGACY_METHOD:
            probability = _sigmoid(self.intercept + self.slope * _logit(base.probability))
            service_time = max(remaining_hold, self.duration_scale * (delay + base.service_time) - delay)
            diagnostics["legacy_global_calibration"] = True
        else:
            if not 3 <= len(members) <= 6:
                raise ValueError("Size/motion calibration covers coalitions of size 3..6.")
            features = target_motion_features(global_state, target, members)
            motion, motion_source = _classify_motion(target, features, self._classifier)
            key = f"{len(members)}:{motion}"
            cell = self._bins[key]
            reference_time = delay + max(remaining_hold, float(global_state.get("config", {}).get("dt_sim", 0.05)))
            service_time = max(remaining_hold, cell["duration_scale"] * reference_time - delay)
            available = horizon
            deadline = target.get("deadline")
            if deadline is not None and isfinite(float(deadline)):
                available = min(available, max(0.0, float(deadline) - float(global_state.get("time", 0.0))))
            time_factor = min(1.0, available / max(1e-9, delay + service_time))
            probability = cell["probability"] * time_factor
            out_of_range = any(features[name] < lower - 1e-9 or features[name] > upper + 1e-9
                               for name, lower, upper in zip(MOTION_FEATURES, self._classifier["feature_min"], self._classifier["feature_max"]))
            diagnostics.update(
                stratum=key, motion=motion, motion_source=motion_source, motion_features=features,
                physical_features_outside_development_range=out_of_range,
                n=cell["n"], success=cell["success"], fail=cell["fail"],
                bin_probability=cell["probability"], probability_time_budget_factor=time_factor,
                probability_fallback=cell["fallback"], shrinkage_weight=cell["shrinkage_weight"],
                time_n=cell["time_n"], duration_scale=cell["duration_scale"],
                time_fallback=cell["time_fallback"], time_shrinkage_weight=cell["time_shrinkage_weight"],
            )
        return EfficacyEstimate(float(probability), float(service_time), diagnostics)
