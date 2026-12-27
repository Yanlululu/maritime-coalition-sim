"""Fit paired course estimators on exactly the same physical source groups."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.records import atomic_json, file_sha256
from scheduling.conditional_estimator import (MIN_GROUPS, NAMES, SCHEMA, features, load_estimator)
from scheduling.model_core import _candidate_view
from scripts.fit_course_estimator import (contract, export_forest, fit, fit_weights, platt,
                                          read_sources, split_groups, training_row)


def cohort(folders):
    plans, records = [], []
    for folder in folders:
        plan, batch = read_sources(folder, "train")
        plans.append(plan)
        records.extend(batch)
    keys = ("schema","controller","checkpoint_sha256","actor_weight","role_frame","dt_sim",
            "integrator","scheduler","actor_code_sha256","world_sha256","collector_sha256",
            "safety_projection","guard_sha256")
    if (not records or any(p.get(k) != plans[0].get(k) for p in plans for k in keys)
            or any(contract(r) != contract(records[0]) or
                   r["config"].get("safety_projection") != plans[0].get("safety_projection") for r in records)):
        raise ValueError("Mixed controller, execution or data protocols")
    split_groups(records)
    return plans[0], records


def export_windows(model, x):
    trees = []
    for tree, nodes in zip(model.estimators_, export_forest(model), strict=True):
        rows = defaultdict(list)
        for i, k in enumerate(tree.apply(x)):
            rows[k].append(i)
        for k, ids in rows.items():
            nodes[k] = dict(observations=ids)
        trees.append(nodes)
    return trees


def fit_windows(plan, records):
    from sklearn import __version__
    from sklearn.ensemble import ExtraTreesRegressor

    train, held = split_groups(records)
    lookup = {g:i for i,g in enumerate(train)}
    rows = []
    for r in records:
        for row in r["rows"]:
            checked = training_row(row)
            if checked is None:
                continue
            tid, members = row["target_id"], sorted(row["members"])
            view = _candidate_view(row["state"], tid, members)
            rows.append((features(view, tid, members), *checked[1:]))
    x = np.stack([row[0] for row in rows])
    labels = np.array([row[1] for row in rows])
    groups = np.array([row[3] for row in rows])
    mask = np.isin(groups, train)
    use = mask & (labels == 1)
    if not np.any(mask & (labels==0)) or len(set(groups[use]))<MIN_GROUPS:
        raise ValueError("Need both outcomes and sufficient independent successes")
    settings = dict(n_estimators=48, min_samples_leaf=6, max_depth=12, max_features=.8,
                    random_state=41, n_jobs=1)
    binary = ExtraTreesRegressor(**settings).fit(x[mask],labels[mask],sample_weight=fit_weights(groups[mask]))
    params, calibration = platt(binary.predict(x[~mask]),labels[~mask],fit_weights(groups[~mask]))
    weights = fit_weights(groups[use])
    targets = np.array([r[2] for r in rows if r[3] in lookup and r[1]])
    targets[targets[:,0] < 1.e-8,0] = 0.  # numerical roundoff on uninterrupted holds
    # Learn partitions from measured approach, interruption and displacement.
    # Predictions use the actual time samples, not a log-normal inversion.
    standardized = targets.copy()
    standardized[:,0] = np.log1p(standardized[:,0])
    timing = ExtraTreesRegressor(**settings).fit(x[use],standardized,sample_weight=weights)
    successes = [[*y.tolist(),float(w),lookup[g]] for y,w,g in zip(targets,weights,groups[use],strict=True)]
    model = dict(schema=SCHEMA, features=list(NAMES), minimum_sources=MIN_GROUPS,
                 controller=plan["controller"], checkpoint_sha256=plan["checkpoint_sha256"],
                 actor_weight=plan["actor_weight"], contract=contract(records[0]),
                 fit_groups=train, calibration_groups=held, formal_evaluation=False,
                 binary=export_forest(binary), platt=params, successes=successes,
                 trees=export_windows(timing,x[use]))
    stats = dict(sklearn=__version__, settings=settings, calibration=calibration,
                 fit_groups=len(train), calibration_groups=len(held), fit_binary=int(mask.sum()),
                 fit_conditional_time=int(use.sum()), calibrated=int((~mask).sum()),
                 censored=sum(len(r["rows"]) for r in records)-len(rows),
                 unstarted=sum(len(r["unstarted"]) for r in records))
    return model, stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources",type=Path,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    plan, records = cohort(a.sources)
    a.out.mkdir(parents=True,exist_ok=False)
    for name, algorithm in (("conditional", fit_windows), ("expanded", fit)):
        model, stats = algorithm(plan, records)
        path = a.out/name/"model.json"
        path.parent.mkdir()
        atomic_json(path,model)
        loaded = load_estimator(path,controller_hash=plan["checkpoint_sha256"],
                                controller=plan["controller"],actor_weight=plan["actor_weight"])
        stats.update(sources_sha256=[file_sha256(f/"summary.json") for f in a.sources],
                     estimator_sha256=loaded.digest, code_sha256=file_sha256(__file__))
        atomic_json(path.parent/"summary.json",stats)
        print(name,json.dumps(stats))


if __name__ == "__main__":
    main()
