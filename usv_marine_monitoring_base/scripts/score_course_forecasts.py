"""Paired task-level forecast checks on unchanged physical development histories."""
from collections import defaultdict
import argparse
from math import dist
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.records import atomic_json, file_sha256
from env.dynamics import earth_velocity
from scheduling.course_estimator import CourseEstimator
from scheduling.dispatch_baseline import MotionProxy
from scheduling.model_core import estimate_current_efficacy, state_maps
from scheduling.nominal_release import predict_releases
from scripts.audit_course_forecasts import member_error
from scripts.fit_course_estimator import read_sources


def score(row, estimator):
    """One physical observation, including unsupported time and censored cases."""
    state, tid, crew = row["state"], row["target_id"], row["members"]
    e = estimate_current_efficacy(state,tid,crew,estimator)
    pred = dict(p=e.probability,raw=e.diagnostics.get("uncalibrated",e.probability),
                duration_s=e.service_time, invalid=e.diagnostics.get("invalid_reason"))
    if e.service_time is None or row["safe_confirmation"] is not True:
        return pred
    boats, targets = state_maps(state)
    target = targets[tid]
    origin = np.asarray(target["position"])
    velocity = e.diagnostics.get("nominal_mean_velocity",target["velocity"])
    dt = row["conditional_time_s"]
    actual = row["final_target_pos"]
    b = boats[crew[0]]
    c = np.array(b["velocity"]) - earth_velocity(np.array([0.,0.,b["heading"],*b["body_velocity"]]))
    releases = predict_releases(boats,target,crew,e.service_time,state["config"],mean_velocity=velocity)
    errors = [member_error(releases[i], row["release_states"][str(i)], c) for i in crew]
    pred.update(time_s=abs(e.service_time-dt),
                centre_at_real_time_m=dist(origin+np.multiply(velocity,dt),actual),
                centre_m=dist(origin+np.multiply(velocity,e.service_time),actual),
                **{k:float(np.mean([a[k] for a in errors])) for k in errors[0]})
    return pred


def mean(values):
    values = list(values)
    return float(np.mean(values)) if values else None


def bootstrap(rows, metric):
    """Resample independent sources, retaining fixed-crew observations together."""
    by_group = defaultdict(list)
    for r in rows:
        by_group[r["group"]].append(metric(r["empirical"],r)-metric(r["proxy"],r))
    v = np.asarray([np.mean(by_group[k]) for k in sorted(by_group)])
    if len(v)<2:
        return None
    delta = np.random.default_rng(41).choice(v, (2000,len(v))).mean(axis=1)
    return dict(groups=len(v), mean_delta=float(np.mean(v)), interval95=np.quantile(delta,[.025,.975]).tolist())


def summarize(rows):
    data = [r for r in rows if r["success"] is not None]
    successes = [r for r in data if r["success"]]
    keys = ("proxy","empirical")
    common = [r for r in successes if all(r[k]["duration_s"] is not None for k in keys)]
    report = dict(n=len(rows), independent_sources=len({r["group"] for r in rows}),
                  censored=len(rows)-len(data), labelled=len(data), successes=len(successes),
                  common_successes=len(common))
    for k in keys:
        bins = []
        for i in range(5):
            subset = [r for r in data if min(4,int(5*r[k]["p"]))==i]
            bins.append(dict(low=i/5,n=len(subset),observed=mean(r["success"] for r in subset),
                             predicted=mean(r[k]["p"] for r in subset)))
        report[k]=dict(brier=mean((r[k]["p"]-r["success"])**2 for r in data),
                       raw_brier=mean((r[k]["raw"]-r["success"])**2 for r in data), bins=bins,
                       supported=sum(r[k]["duration_s"] is not None for r in data),
                       supported_successes=sum(r[k]["duration_s"] is not None for r in successes),
                       common_mae={name:mean(r[k][name] for r in common) for name in
                                  ("time_s","position_m","centre_m","centre_at_real_time_m",
                                   "velocity_mps","heading_deg","speed_mps")})
    report["empirical_minus_proxy_by_source"] = dict(
        brier=bootstrap(data,lambda p,r:(p["p"]-r["success"])**2),
        time_s=bootstrap(common,lambda p,r:p["time_s"]),
        position_m=bootstrap(common,lambda p,r:p["position_m"]))
    return report


def run(folder, path, out):
    plan, records = read_sources(folder,"dev")
    controller, weight = {"trained":("course-trained-sac-v1",None),
                          "transfer-0.10":("formation-course-v1",.1)}[plan["policy"]]
    model = CourseEstimator.load(path,controller_hash=plan["checkpoint_sha256"],
                                 controller=controller,actor_weight=weight)
    if model.source_groups.intersection(r["source_group"] for r in records):
        raise ValueError("Development must exclude all fit/calibration groups")
    if plan["fit_sha256"] is not None or plan["iterations"]:
        raise ValueError("Require fixed histories independent of the fitted scheduler")
    rows=[]
    for r in records:
        for row in r["rows"]:
            label = row["event"]
            if label=="start":
                label="initial" if row["time_s"]==0. else "relay"
            rows.append(dict(group=r["source_group"], tid=row["target_id"], stage=label, at=row["time_s"],
                             success=row["safe_confirmation"], observation=row["observation"],
                             actual_s=row["conditional_time_s"], proxy=score(row,MotionProxy()),
                             empirical=score(row,model)))
    result = dict(plan_sha256=file_sha256(folder/"plan.json"), source_sha256=file_sha256(folder/"summary.json"),
                  model_sha256=model.digest, code_sha256=file_sha256(__file__),overall=summarize(rows),
                  per_stage={s:summarize([r for r in rows if r["stage"]==s])
                             for s in ("initial","relay","reinforce","transit","first_hold")},rows=rows)
    if out.exists():
        raise FileExistsError(out)
    atomic_json(out,result)
    return result["overall"]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--histories",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    print(run(args.histories,args.model,args.out))
