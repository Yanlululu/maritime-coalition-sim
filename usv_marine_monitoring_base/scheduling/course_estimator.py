"""Grouped, controller-specific empirical baseline for dispatch-time decoding.

The predictor only needs NumPy and the application. No model object is
unpickled. Training uses shallow randomized regression trees on observable
summaries. A separate set of source groups calibrates the binary head.
"""
from __future__ import annotations

from hashlib import sha256
import json
from math import atan2, cos, exp, fsum, hypot, isfinite, log, sin
from pathlib import Path

import numpy as np

from .dispatch_baseline import _eta
from .model_core import BaseEfficacyEstimator, EfficacyEstimate, state_maps

SCHEMA = "course-observable-trees-v1"
NAMES = (
    "size", "budget", "hold_left", "hold_fraction", "age", "resets", "effective",
    "gap", "speed", "turn", "heading_drift", "net_speed_fraction",
    "mean_range", "third_range", "long_range", "spread", "range_std",
    "mean_closing", "third_eta", "mean_eta", "long_eta", "slack",
    "mean_toward", "mean_speed", "released", "reinforcing", "mean_alignment",
    "abs_turn", "abs_drift", "travel_scale", "fractional_slack",
)


def features(view, target_id, members):
    """Bounded, ID-independent input, shared by fitting and online planning."""
    boats, targets = state_maps(view)
    task = targets[target_id]
    cfg, now = view["config"], view["time"]
    x, y = task["position"]
    vx, vy = task["velocity"]
    speed = hypot(vx, vy)
    scale = max(1.e-8, speed)
    phi = atan2(vy, vx) if speed > 1.e-8 else task["heading"]
    # Historical track features. No target mode, future samples, seed,
    # capability tier or hidden cruise parameters enter this calculation.
    ax, ay = task.get("observed_acceleration", (0., 0.))
    turn = (vx*ay-vy*ax)/(scale*scale)
    ux, uy = task.get("initial_velocity", (vx, vy))
    drift = atan2(ux*vy-uy*vx, ux*vx+uy*vy)
    ix, iy = task.get("initial_position", (x, y))
    net = min(1., hypot(x-ix, y-iy)/(now*scale)) if now > .01 else 1.
    n = len(members)
    budget = task["remaining_deadline_s"]
    hold_left = task["T_hold"]-task["hold"]
    started = task.get("started_at")
    age = max(0., now-started) if started is not None else 0.
    ranges, etas, closing, facing, speeds, bearings, aligned = [], [], [], [], [], [], []
    released = reinforcing = 0
    for i in members:
        b = boats[i]
        dx, dy = x-b["position"][0], y-b["position"][1]
        length, yaw = hypot(dx, dy), b["heading"]
        distance = max(length, 1.e-8)
        bx, by = b["velocity"]
        ranges.append(length)
        bearings.append((dx/distance, dy/distance))
        closing.append(((bx-vx)*dx + (by-vy)*dy)/distance)
        facing.append((cos(yaw)*dx + sin(yaw)*dy)/distance)
        aligned.append(cos(yaw-phi))
        speeds.append(hypot(bx, by))
        etas.append(min(300., _eta(b, task, cfg)))
        released += b.get("release_time", -1.) >= 0.
        reinforcing += bool(b.get("reinforcement"))
    ranges.sort()
    etas.sort()
    mean = fsum(ranges)/n
    spread = 1.-hypot(fsum(s[0] for s in bearings), fsum(s[1] for s in bearings))/n
    std = (fsum((r-mean)**2 for r in ranges)/n)**.5
    nominal = etas[2]+hold_left
    values = [n, budget, hold_left, task["hold"]/task["T_hold"], age, task["hold_resets"],
              len(task["effective"])/n, task["max_gap"], speed, turn, drift, net,
              mean, ranges[2], ranges[-1], spread, std, fsum(closing)/n, etas[2], fsum(etas)/n,
              etas[-1], budget-nominal, fsum(facing)/n, fsum(speeds)/n,
              released/n, reinforcing/n, fsum(aligned)/n, abs(turn), abs(drift),
              mean/max(.5, cfg.get("usv_max_speed", 3.1)-speed), budget/max(1., nominal)]
    if len(values) != len(NAMES) or not all(map(isfinite, values)):
        raise ValueError("Malformed observable state")
    return np.asarray(values, dtype=np.float32)


def calibrate(p, coefficients):
    p = min(.999, max(.001, p))
    z = coefficients[0]*log(p/(1.-p))+coefficients[1]
    return 1./(1.+exp(-min(40., max(-40., z))))


def predict(trees, x):
    """Portable inference using exactly the training tree's float32 inputs."""
    values = []
    x = x.tolist()
    for nodes in trees:
        i = 0
        while len(nodes[i]) == 4:
            feature, threshold, left, right = nodes[i]
            i = left if x[feature] <= threshold else right
        values.append(nodes[i])
    return np.mean(values, axis=0)


def check_trees(trees, outputs, n_features=len(NAMES)):
    if not trees:
        raise ValueError("Empty estimator")
    for nodes in trees:
        if not nodes:
            raise ValueError("Empty estimator tree")
        for i, row in enumerate(nodes):
            if not all(map(isfinite, row)):
                raise ValueError("Invalid node")
            if len(row) == outputs:
                if not 0. <= row[0] <= 1. and outputs == 1:
                    raise ValueError("Invalid leaf probability")
                if outputs == 3 and row[0] < 0:
                    raise ValueError("Invalid time residual")
                continue
            if (len(row) != 4 or type(row[0]) is not int or not 0 <= row[0] < n_features
                    or any(type(k) is not int or not i < k < len(nodes) for k in row[2:])):
                raise ValueError("Invalid tree structure")


class CourseEstimator(BaseEfficacyEstimator):
    time_origin = "dispatch"

    @classmethod
    def load(cls, path, *, controller_hash, controller, actor_weight):
        raw = Path(path).read_bytes()
        obj = cls(json.loads(raw), controller_hash=controller_hash)
        if (obj.controller, obj.actor_weight) != (controller, actor_weight):
            raise ValueError("Estimator requires its own controller and fusion policy")
        obj.digest = sha256(raw).hexdigest()
        return obj

    def __init__(self, record, *, controller_hash):
        if (record["schema"] != SCHEMA or record["features"] != list(NAMES)
                or record["checkpoint_sha256"] != controller_hash):
            raise ValueError("Estimator, features and controller must match")
        self.controller, self.actor_weight = record["controller"], record["actor_weight"]
        self.source_groups = frozenset(record["fit_groups"]+record["calibration_groups"])
        if (not record["fit_groups"] or not record["calibration_groups"]
                or len(self.source_groups) != len(record["fit_groups"])+len(record["calibration_groups"])):
            raise ValueError("Fit and calibration must use disjoint source groups")
        self.binary = record["binary"]
        self.success = record["success"]
        self.platt = record["platt"]
        self.contract = record["contract"]
        self.digest = None
        if len(self.platt) != 2 or self.platt[0] < 0. or not all(map(isfinite, self.platt)):
            raise ValueError("Invalid calibration")
        check_trees(self.binary, 1)
        check_trees(self.success, 3)

    def cache_key(self):
        return (SCHEMA, self.digest or id(self))

    def estimate(self, global_state, target_id, members, *, start_time, arrival_times):
        cfg = global_state["config"]
        if (cfg.get("safety_projection", "reactive") != self.contract.get("safety_projection", "reactive")
                or any(cfg.get(k) != v for k, v in self.contract.items())):
            raise ValueError("Incompatible control frame, geometry or integration protocol")
        task = state_maps(global_state)[1][target_id]
        x = features(global_state, target_id, members)
        p = float(predict(self.binary, x)[0])
        probability = calibrate(p, self.platt)
        overhead, along, across = map(float, predict(self.success, x))
        duration = task["T_hold"]-task["hold"] + overhead
        info = dict(kind=SCHEMA, uncalibrated=p, probability_calibration="held-source-logistic",
                    nominal_pose="mean_displacement", conditional_time_defined=True)
        if not 0. < duration <= task["remaining_deadline_s"]:
            # Reject, never clip a prediction to a deadline or invent a duration.
            return EfficacyEstimate(probability, None, dict(info, conditional_time_defined=False,
                                    invalid_reason="unsupported_duration_within_budget"))
        vx, vy = task["velocity"]
        # Each training response is the centre displacement divided by the
        # measured remaining time and speed, expressed in target coordinates.
        norm = max(1., hypot(along, across))
        info["nominal_mean_velocity"] = [(along*vx-across*vy)/norm, (along*vy+across*vx)/norm]
        return EfficacyEstimate(probability, duration, info)
