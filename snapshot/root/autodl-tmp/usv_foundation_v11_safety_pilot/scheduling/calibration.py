"""Development-only calibration of an analytic planning surrogate.

This is ordinary monotone probability calibration plus a duration scale, not a
learned set encoder or a replacement for physical rollout. No outcome, label,
or parameter file is generated without caller-supplied measured development
records. Inference is pure and never advances the world's clock.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from math import exp, isfinite, log
from pathlib import Path
from typing import Any, Mapping

from .model_core import (
    AnalyticEfficacyEstimator, BaseEfficacyEstimator, EfficacyEstimate,
    estimated_travel_time, state_maps,
)

CALIBRATION_SCHEMA = "usv-planning-efficacy-calibration-v1"
CALIBRATION_METHOD = "monotone_platt_and_duration_scale"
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


def fit_efficacy_calibration(records, *, min_samples=12, ridge=1e-3, max_iterations=100):
    """Fit from measured Ch5-style development samples, returning an artifact.

    Required fields: split, planning_global_state, target_id, members,
    target_confirmed, remaining_confirmation_time_s, future_elapsed_s,
    future_horizon_s, physics_steps, scene_id, checkpoint_sha256, and equal
    state_hash_before/state_hash_after. Failed/censored outcomes keep null times.
    A common observation horizon and both outcome classes are required. The
    duration scale is fitted only to actually confirmed, noncensored samples.
    """
    import numpy as np

    records = list(records)
    if len(records) < max(2, int(min_samples)):
        raise ValueError(f"Need at least {max(2, int(min_samples))} measured development samples.")
    if not isfinite(float(ridge)) or ridge <= 0 or max_iterations < 1:
        raise ValueError("Positive regularization and iteration limit are required.")
    probabilities, labels, duration_ratios, measured_times, raw_times = [], [], [], [], []
    horizons, splits, scenes, controllers, state_ids = set(), set(), set(), set(), set()
    for index, row in enumerate(records):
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
        success = row.get("target_confirmed")
        if not isinstance(success, bool):
            raise ValueError(f"Sample {index}: target_confirmed must be a measured boolean.")
        measured = row.get("remaining_confirmation_time_s")
        if success != (measured is not None):
            raise ValueError(f"Sample {index}: unsuccessful/censored durations must remain null.")
        if success and (not isfinite(float(measured)) or measured < 0 or measured > float(row["future_elapsed_s"]) + 1e-6):
            raise ValueError(f"Sample {index}: inconsistent measured confirmation time.")
        base, arrival_delay = _base_prediction(state, tid, members, horizon)
        probabilities.append(float(base.probability))
        labels.append(float(success))
        if success:
            raw = arrival_delay + float(base.service_time)
            if raw <= 0.0 or float(measured) <= 0.0:
                raise ValueError("Positive remaining durations are required for duration calibration.")
            duration_ratios.append(float(measured) / raw)
            measured_times.append(float(measured))
            raw_times.append(raw)
        horizons.add(horizon)
        splits.add(split)
        scenes.add(str(row["scene_id"]))
        controllers.add(controller)
        state_ids.add(before)
    if len(horizons) != 1:
        raise ValueError("Use a single declared future_horizon_s per calibration; do not mix observation windows.")
    if len(set(labels)) != 2:
        raise ValueError("Probability calibration needs both successful and unsuccessful development outcomes.")
    x = np.column_stack((np.ones(len(records)), np.asarray([_logit(p) for p in probabilities])))
    y = np.asarray(labels)
    weights = np.array([0.0, 1.0])
    penalty = np.diag([ridge * 0.01, ridge])
    prior = np.array([0.0, 1.0])

    def loss(w):
        z = x @ w
        return float(np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * (w - prior) @ penalty @ (w - prior))

    for _ in range(int(max_iterations)):
        probability = np.asarray([_sigmoid(value) for value in x @ weights])
        gradient = x.T @ (probability - y) / len(y) + penalty @ (weights - prior)
        hessian = (x.T * (probability * (1.0 - probability))) @ x / len(y) + penalty
        step = np.linalg.solve(hessian, gradient)
        old_loss, multiplier = loss(weights), 1.0
        proposal = weights.copy()
        for _ in range(24):
            proposal = weights - multiplier * step
            proposal[1] = max(0.0, proposal[1])  # Monotone calibration preserves analytic ranking.
            if loss(proposal) <= old_loss + 1e-12:
                break
            multiplier *= 0.5
        if loss(proposal) > old_loss + 1e-12:
            break
        movement = float(np.max(np.abs(proposal - weights)))
        weights = proposal
        if movement < 1e-8:
            break
    duration_scale = float(np.median(duration_ratios))
    calibrated = np.asarray([_sigmoid(value) for value in x @ weights])
    canonical = json.dumps(records, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return {
        "schema": CALIBRATION_SCHEMA, "method": CALIBRATION_METHOD,
        "parameters": {"intercept": float(weights[0]), "slope": float(weights[1]), "duration_scale": duration_scale},
        "prediction_horizon_s": horizons.pop(),
        "provenance": {"splits": sorted(splits), "samples": len(records), "successes": int(sum(labels)),
                       "failures": int(len(labels) - sum(labels)), "scene_ids": sorted(scenes),
                       "checkpoint_sha256": sorted(controllers), "unique_state_count": len(state_ids),
                       "samples_sha256": hashlib.sha256(canonical).hexdigest()},
        "development_fit_diagnostics": {
            "brier_before": float(np.mean((np.asarray(probabilities) - y) ** 2)),
            "brier_after": float(np.mean((calibrated - y) ** 2)),
            "duration_median_absolute_error_before_s": float(np.median(np.abs(np.asarray(raw_times) - measured_times))),
            "duration_median_absolute_error_after_scale_s": float(np.median(np.abs(np.asarray(raw_times) * duration_scale - measured_times))),
            "diagnostics_are_in_sample": True, "heldout_validation_performed": False,
        },
        "interpretation": "Planning-only analytic calibration on measured development futures; not a physical completion model or a claimed holdout result.",
    }


class CalibratedEfficacyEstimator(BaseEfficacyEstimator):
    def __init__(self, artifact):
        artifact = deepcopy(dict(artifact))
        if artifact.get("schema") != CALIBRATION_SCHEMA or artifact.get("method") != CALIBRATION_METHOD:
            raise ValueError("Unsupported efficacy calibration artifact.")
        parameters = artifact.get("parameters", {})
        self.intercept, self.slope, self.duration_scale = (float(parameters[k]) for k in ("intercept", "slope", "duration_scale"))
        self.horizon = float(artifact["prediction_horizon_s"])
        if not all(isfinite(x) for x in (self.intercept, self.slope, self.duration_scale, self.horizon)) or self.slope < 0.0 or self.duration_scale <= 0.0 or self.horizon <= 0.0:
            raise ValueError("Invalid finite monotone calibration parameters.")
        provenance = artifact.get("provenance", {})
        splits = set(provenance.get("splits", []))
        if not splits or not splits <= DEVELOPMENT_SPLITS or provenance.get("samples", 0) < 2 or provenance.get("successes", 0) < 1 or provenance.get("failures", 0) < 1:
            raise ValueError("Calibration must have measured development provenance and both outcome classes.")
        if provenance["successes"] + provenance["failures"] != provenance["samples"]:
            raise ValueError("Calibration outcome counts must partition the actual samples.")
        if not provenance.get("scene_ids") or not provenance.get("checkpoint_sha256"):
            raise ValueError("Calibration needs scene and controller identities.")
        if not isinstance(provenance.get("samples_sha256"), str) or len(provenance["samples_sha256"]) != 64:
            raise ValueError("Calibration sample content identity is required.")
        self._artifact = artifact
        self._base = AnalyticEfficacyEstimator()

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
        return (type(self).__qualname__, self.intercept, self.slope, self.duration_scale, self.horizon,
                self._artifact["provenance"]["samples_sha256"])

    @property
    def calibration_identity(self):
        return {"schema": CALIBRATION_SCHEMA, "method": CALIBRATION_METHOD,
                "samples_sha256": self._artifact["provenance"]["samples_sha256"],
                "prediction_horizon_s": self.horizon,
                "checkpoint_sha256": list(self._artifact["provenance"]["checkpoint_sha256"])}

    def estimate(self, global_state, target_id, members, *, start_time, arrival_times):
        view = _horizon_view(global_state, target_id, self.horizon)
        base = self._base.estimate(view, target_id, members, start_time=start_time, arrival_times=arrival_times)
        probability = _sigmoid(self.intercept + self.slope * _logit(base.probability))
        delay = max(0.0, start_time - float(global_state.get("time", 0.0)))
        _, targets = state_maps(global_state)
        target = targets[int(target_id)]
        remaining_hold = max(0.0, float(target.get("T_hold", global_state.get("config", {}).get("T_hold", 10.0))) - float(target.get("hold", 0.0)))
        service_time = max(remaining_hold, self.duration_scale * (delay + base.service_time) - delay)
        return EfficacyEstimate(probability, service_time, {
            "kind": CALIBRATION_METHOD, "calibrated": True, "planning_only": True,
            "prediction_horizon_s": self.horizon, "raw_probability": base.probability,
            "raw_service_time_s": base.service_time,
            "calibration_samples_sha256": self._artifact["provenance"]["samples_sha256"],
        })
