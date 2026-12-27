"""A grouped empirical time distribution for the fixed course controller.

Estimate P(safe confirmation) on all labelled observations. Estimate remaining
time and displacement from *observed successes* within the available window
in the reached leaves. This is descriptive, not a survival or causal model.
"""
from __future__ import annotations

from bisect import bisect_right
from hashlib import sha256
import json
from math import atan2, cos, fsum, hypot, isfinite, sin, sqrt
from pathlib import Path

import numpy as np

from . import course_estimator as legacy
from .model_core import BaseEfficacyEstimator, EfficacyEstimate, state_maps
from .nominal_release import predict_releases

SCHEMA = "course-conditional-window-v2"
NAMES = legacy.NAMES + ("third_slot_error", "mean_slot_error", "third_slot_eta",
                        "mean_slot_eta", "slot_bypass", "third_slot_slack")
MIN_GROUPS = 3


def features(view, tid, members):
    """Derive current/initial slots with the same permutation as release planning."""
    ids = sorted(members)
    base = legacy.features(view, tid, ids)
    boats, targets = state_maps(view)
    task, cfg = targets[tid], view["config"]
    slots = predict_releases(boats, task, ids, 0., cfg)
    vx, vy = task["velocity"]
    limits = cfg.get("usv_max_speed", 3.1), cfg.get("matching_yaw_rate", .55)
    lengths, times = [], []
    bypass = 0
    for i in ids:
        b = boats[i]
        x, y = b["position"]
        sx, sy = slots[i]["reference_position"]
        dx, dy = sx-x, sy-y
        d = hypot(dx, dy)
        lengths.append(d)
        if d < 1.e-8:
            times.append(0.)
            continue
        ux, uy = dx/d, dy/d
        rx, ry = task["position"][0]-x, task["position"][1]-y
        bypass += 0 < rx*ux+ry*uy < d and abs(rx*uy-ry*ux) < cfg["r_min"]
        along = ux*vx+uy*vy
        closing = sqrt(max(0., limits[0]**2-vx*vx-vy*vy+along**2))-along
        turn = atan2(dy, dx)-b["heading"]
        times.append(min(300., abs(atan2(sin(turn), cos(turn)))/limits[1]+d/max(.01,closing)))
    third = sorted(times)[2]
    extra = [sorted(lengths)[2], fsum(lengths)/len(ids), third, fsum(times)/len(ids),
             bypass/len(ids), task["remaining_deadline_s"]-(task["T_hold"]-task["hold"])-third]
    if not all(map(isfinite, extra)):
        raise ValueError("Invalid slot observations")
    return np.concatenate((base, np.asarray(extra, dtype=np.float32)))


def load_estimator(path, *, controller_hash, controller, actor_weight):
    """Load either a frozen v1 fit or a v2 distribution, never a pickle."""
    raw = Path(path).read_bytes()
    rec = json.loads(raw)
    cls = ConditionalEstimator if rec["schema"] == SCHEMA else legacy.CourseEstimator
    obj = cls(rec, controller_hash=controller_hash)
    if (obj.controller, obj.actor_weight) != (controller, actor_weight):
        raise ValueError("Estimator requires its own controller and fusion policy")
    obj.digest = sha256(raw).hexdigest()
    return obj


def _leaf(samples, ids):
    # Each source has one vote across its success rows before tree partitioning.
    ids = sorted(ids, key=lambda i: samples[i][0])
    cuts, totals, groups = [], [], set()
    mass = seconds = dx = dy = 0.
    for i in ids:
        t, a, b, w, g = samples[i]
        mass += w
        seconds += w*t
        dx += w*a
        dy += w*b
        if len(groups) < MIN_GROUPS:
            groups.add(g)
        cuts.append(t)
        totals.append((mass, seconds, dx, dy, tuple(groups)))
    return cuts, totals, mass


def _compile(nodes, samples):
    # Every success occurs exactly once per tree. Child indices increase.
    seen = set()
    result = []
    expected = {0}
    for k, node in enumerate(nodes):
        if k not in expected:
            raise ValueError("Unreachable tree node")
        if isinstance(node, list):
            if len(node) != 4:
                raise ValueError("Invalid conditional split")
            f, t, l, r = node
            if (type(f) is not int or not 0 <= f < len(NAMES) or not isfinite(t)
                    or l == r or any(type(i) is not int or i in expected or not k<i<len(nodes)
                                     for i in (l, r))):
                raise ValueError("Invalid conditional split")
            expected.update((l, r))
            result.append(node)
        else:
            ids = node["observations"]
            if not ids or any(type(i) is not int or not 0 <= i < len(samples) or i in seen for i in ids):
                raise ValueError("Invalid success index")
            seen.update(ids)
            if len(set(ids)) != len(ids):
                raise ValueError("Repeated success")
            result.append(_leaf(samples, ids))
    if len(seen) != len(samples):
        raise ValueError("Missing training success")
    return result


class ConditionalEstimator(BaseEfficacyEstimator):
    time_origin = "dispatch"

    def __init__(self, rec, *, controller_hash):
        train = rec["fit_groups"]
        groups = train+rec["calibration_groups"]
        if (rec["schema"] != SCHEMA or rec["features"] != list(NAMES)
                or rec["checkpoint_sha256"] != controller_hash
                or rec["minimum_sources"] != MIN_GROUPS or not rec["calibration_groups"]
                or len(train)<MIN_GROUPS or len(set(groups)) != len(groups)):
            raise ValueError("Incorrect model, controller or source groups")
        self.source_groups = frozenset(groups)
        self.controller, self.actor_weight = rec["controller"], rec["actor_weight"]
        self.contract, self.platt, self.binary = rec["contract"], rec["platt"], rec["binary"]
        if len(self.platt) != 2 or self.platt[0] < 0. or not all(map(isfinite,self.platt)):
            raise ValueError("Invalid probability calibration")
        legacy.check_trees(self.binary, 1, len(NAMES))
        samples = rec["successes"]
        for t, a, b, weight, g in samples:
            if (not all(map(isfinite,(t,a,b,weight))) or t < 0 or weight <= 0
                    or type(g) is not int or not 0 <= g < len(train)):
                raise ValueError("Invalid success response")
        if not samples or not rec["trees"]:
            raise ValueError("Empty time distribution")
        self.trees = [_compile(nodes, samples) for nodes in rec["trees"]]
        self.digest = None

    def cache_key(self):
        return SCHEMA, self.digest or id(self)

    def _window(self, x, slack):
        groups = set()
        mass = seconds = dx = dy = 0.
        values = x.tolist()
        for tree in self.trees:
            node = tree[0]
            while isinstance(node, list):
                f, t, left, right = node
                node = tree[left if values[f] <= t else right]
            cuts, totals, full = node
            k = bisect_right(cuts, slack)
            if not k:
                continue
            m, s, a, b, sources = totals[k-1]
            mass += m/full
            seconds += s/full
            dx += a/full
            dy += b/full
            if len(groups) < MIN_GROUPS:
                groups.update(sources)
        support = mass/len(self.trees)
        if len(groups) < MIN_GROUPS:
            return support, None
        return support, (seconds/mass, dx/mass, dy/mass)

    def estimate(self, global_state, target_id, members, *, start_time, arrival_times):
        cfg = global_state["config"]
        if (cfg.get("safety_projection","reactive") != self.contract.get("safety_projection","reactive")
                or any(cfg.get(k) != v for k,v in self.contract.items())):
            raise ValueError("Incompatible physical protocol")
        t = state_maps(global_state)[1][target_id]
        x = features(global_state, target_id, members)
        raw = float(legacy.predict(self.binary, x)[0])
        prob = legacy.calibrate(raw, self.platt)
        left = t["T_hold"]-t["hold"]
        budget = t["remaining_deadline_s"]
        support, response = self._window(x, budget-left)
        info = dict(kind=SCHEMA, uncalibrated=raw, probability_calibration="held-source-logistic",
                    minimum_sources=MIN_GROUPS, in_window_mass=support)
        if response is not None:
            extra, along, across = response
            duration = left+extra
            if 0 < duration <= budget:
                vx, vy = t["velocity"]
                norm = max(1., hypot(along, across))
                info.update(conditional_time_defined=True,
                            nominal_mean_velocity=[(vx*along-vy*across)/norm,(vy*along+vx*across)/norm])
                return EfficacyEstimate(prob, duration, info)
        info.update(conditional_time_defined=False, invalid_reason="insufficient_in_window_successes")
        return EfficacyEstimate(prob, None, info)
