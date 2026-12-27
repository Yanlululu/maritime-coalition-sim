"""Fit transparent development baselines on physically observed, grouped train data."""
from __future__ import annotations

from collections import Counter, defaultdict
import argparse
from hashlib import sha256
import json
from math import hypot, isclose
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.records import atomic_json, file_sha256
from scheduling.course_estimator import CourseEstimator, SCHEMA, NAMES, features, predict
from scheduling.model_core import _candidate_view, state_maps


def read_sources(folder, split):
    summary = json.loads((folder/"summary.json").read_bytes())
    if file_sha256(folder/"plan.json") != summary["plan_sha256"]:
        raise ValueError("Plan digest changed")
    plan = json.loads((folder/"plan.json").read_bytes())
    if plan["split"] != split or split not in ("train", "dev") or plan["formal_evaluation"]:
        raise ValueError("Mismatched split or formal sources")
    declared = ({r["id"]: r["sha256"] for r in plan["sources"]} if "sources" in plan else plan["scenes"])
    records = []
    groups = set()
    for name, digest in sorted(summary["source_files"].items()):
        path = folder/"sources"/name
        if Path(name).name != name or file_sha256(path) != digest:
            raise ValueError("Source file changed")
        r = json.loads(path.read_bytes())
        g = r["source_group"]
        if (r["split"] != split or g in groups or declared.get(r["scene_id"]) != r["scene_sha256"]
                or any(x["source_group"] != g or x["split"] != split for x in r["rows"])):
            raise ValueError("Duplicated or mixed source")
        groups.add(g)
        records.append(r)
    if len(records) != len(declared):
        raise ValueError("Missing physical source")
    return plan, records


def split_groups(records):
    """Stratify on size, budget and initial orientation, never on outcome."""
    cells = defaultdict(list)
    for r in records:
        if r["split"] != "train":
            raise ValueError("Only training sources are allowed")
        cells[(len(r["hold_resets"]), r["deadline_s"], r["seed"] % 4)].append(r["source_group"])
    fit, calibration = [], []
    for cell in sorted(cells):
        groups = sorted(cells[cell], key=lambda s:sha256(s.encode()).digest())
        if len(groups) < 2:
            raise ValueError("Need at least two distinct sources per stratum")
        cut = max(1, len(groups)//4)
        calibration.extend(groups[:cut])
        fit.extend(groups[cut:])
    if len(set(fit+calibration)) != len(records):
        raise ValueError("Overlapping groups")
    return fit, calibration


def training_row(row):
    """No durations or release poses for censored events or failures."""
    if row["split"] != "train":
        raise ValueError("Train records only")
    success = row["safe_confirmation"]
    if row["censored"] != (success is None):
        raise ValueError("Invalid censoring")
    if success is not True and any(row[k] is not None for k in
            ("conditional_time_s", "completion_s", "release_states", "final_target_pos", "final_target_vel")):
        raise ValueError("Unexpected timing or pose label")
    if success is None:
        return None
    tid = row["target_id"]
    view = _candidate_view(row["state"], tid, sorted(row["members"]))
    t = state_maps(view)[1][tid]
    if (view["time"] != row["time_s"] or t["deadline"] != row["deadline_s"]
            or success != (row["observation"]=="confirmed")):
        raise ValueError("Inconsistent source observation")
    x = features(view, tid, row["members"])
    response = None
    if success:
        dt = row["conditional_time_s"]
        residual = dt - (t["T_hold"]-t["hold"])
        if (dt <= 0 or residual < -1.e-7 or not isclose(row["time_s"]+dt, row["completion_s"], abs_tol=1.e-8)
                or row["completion_s"] > row["deadline_s"]+1.e-8):
            raise ValueError("Release outside the physical service window")
        vx, vy = t["velocity"]
        dx, dy = (b-a for a,b in zip(t["position"], row["final_target_pos"], strict=True))
        denom = max(1.e-8, dt*hypot(vx,vy)**2)
        # A moving local coordinate frame makes the response invariant to
        # rotation and translation. The forest never sees the future endpoint.
        response = (max(0., residual), (vx*dx+vy*dy)/denom, (vx*dy-vy*dx)/denom)
    return x, int(success), response, row["source_group"]


def fit_weights(groups):
    counts = Counter(groups)
    return np.array([1./counts[g] for g in groups])


def export_forest(model):
    result = []
    for tree in model.estimators_:
        t = tree.tree_
        nodes = []
        for k in range(t.node_count):
            if t.children_left[k] == -1:
                nodes.append(t.value[k].ravel().tolist())
            else:
                nodes.append([int(t.feature[k]), float(t.threshold[k]), int(t.children_left[k]), int(t.children_right[k])])
        result.append(nodes)
    return result


def platt(p, y, weights):
    if len(np.unique(y)) != 2:
        raise ValueError("Both outcomes are needed for independent calibration")
    logits = logit(np.clip(p, .001, .999))

    def loss(ab):
        z = ab[0]*logits+ab[1]
        prior = (ab[0]-1.)**2 + ab[1]**2
        return np.dot(weights, np.logaddexp(0.,z)-y*z) + .05*prior

    optimum = minimize(loss, [1.,0.], method="L-BFGS-B", bounds=[(0., 8.), (-8.,8.)])
    if not optimum.success:
        raise ValueError("Calibration did not converge")
    params = optimum.x
    calibrated = expit(params[0]*logits+params[1])
    return params.tolist(), dict(raw_brier=float(np.average((p-y)**2, weights=weights)),
                                 adjusted_brier=float(np.average((calibrated-y)**2, weights=weights)))


def contract(record):
    protocol = {key:record["config"][key] for key in
            ("integrator","role_frame","dt_control","r_min","r_max","radius","phi_gap_max","T_hold","r_safe","safety_enabled",
             "deadline_protocol","safety_prediction_horizon")}
    if "safety_projection" in record["config"]:
        protocol["safety_projection"] = record["config"]["safety_projection"]
    return protocol


def fit(plan, records):
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn import __version__
    train, held = split_groups(records)
    if any(contract(r)!=contract(records[0]) for r in records):
        raise ValueError("Mixed physical contracts")
    rows = [xy for r in records for row in r["rows"] if (xy:=training_row(row)) is not None]
    x = np.stack([r[0] for r in rows])
    labels = np.array([r[1] for r in rows])
    groups = np.array([r[3] for r in rows])
    mask = np.isin(groups, train)
    success = mask & (labels==1)
    if not np.any(mask & (labels==0)) or not success.any():
        raise ValueError("Missing physical outcomes for fit")
    settings = dict(n_estimators=64, max_depth=10, min_samples_leaf=5, max_features=.8,
                    random_state=41, n_jobs=1)
    binary = ExtraTreesRegressor(**settings).fit(x[mask], labels[mask], sample_weight=fit_weights(groups[mask]))
    # Model the two normalized displacement coordinates on their natural scale,
    # and time in units of a typical approach, rather than letting seconds
    # dominate the shared splits of the three-output forest.
    target = np.asarray([r[2] for r in rows if r[3] in train and r[1]])
    target[:,0] /= 30.
    timing = ExtraTreesRegressor(**settings).fit(x[success], target, sample_weight=fit_weights(groups[success]))
    prob_trees, success_trees = export_forest(binary), export_forest(timing)
    for tree in success_trees:
        for node in tree:
            if len(node)==3:
                node[0] *= 30.
    # Check that the portable, non-pickle evaluator represents the fitted models.
    np.testing.assert_allclose(np.stack([predict(prob_trees,a) for a in x])[:,0],binary.predict(x),atol=1e-9)
    np.testing.assert_allclose(np.stack([predict(success_trees,a) for a in x]),timing.predict(x)*[30.,1.,1.],atol=1e-9)
    params, calibration = platt(binary.predict(x[~mask]), labels[~mask],fit_weights(groups[~mask]))
    model = dict(schema=SCHEMA, features=list(NAMES), contract=contract(records[0]), controller=plan["controller"],
                 actor_weight=plan["actor_weight"], checkpoint_sha256=plan["checkpoint_sha256"],
                 binary=prob_trees, success=success_trees, platt=params, fit_groups=train,
                 calibration_groups=held, formal_evaluation=False)
    details = dict(sklearn=__version__, settings=settings, calibration=calibration,
                   fit_groups=len(train), calibration_groups=len(held), fit_binary=int(mask.sum()),
                   fit_conditional_time=int(success.sum()), calibrated=int((~mask).sum()),
                   censored=sum(len(r["rows"]) for r in records)-len(rows),
                   unstarted=sum(len(r["unstarted"]) for r in records), plan=plan["schema"])
    return model, details


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", type=Path, required=True)
    p.add_argument("--out",type=Path, required=True)
    args=p.parse_args()
    plan, records = read_sources(args.sources, "train")
    model, details = fit(plan,records)
    args.out.mkdir(parents=True,exist_ok=False)
    path = args.out/"model.json"
    atomic_json(path,model)
    CourseEstimator.load(path, controller_hash=plan["checkpoint_sha256"],
                         controller=plan["controller"], actor_weight=plan["actor_weight"])
    details.update(sources_sha256=file_sha256(args.sources/"summary.json"), estimator_sha256=file_sha256(path),
                   code_sha256=file_sha256(__file__))
    atomic_json(args.out/"summary.json",details)
    print(json.dumps(details))


if __name__=="__main__":
    main()
