"""Compare whole-batch results on paired physical histories, never predictions."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from math import fsum
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.records import atomic_json, file_sha256
from scripts.fit_course_estimator import read_sources


def terminal(r):
    """Count all tasks, including those the scheduler never dispatched."""
    success = r["reason"] == "safe_success"
    n = len(r["hold_resets"])
    if success != (len(r["releases"]) == n and not r["collision"] and r["elapsed_s"] <= r["deadline_s"]+1.e-8):
        raise ValueError("Physical outcome inconsistent with recorded confirmations")
    first = sorted((d["target_id"],sorted(d["members"])) for d in r["dispatches"]
                   if d["time"] == 0. and d["kind"] == "new")
    decisions = [e["decision"]["metadata"] for e in r["events"] if e["kind"]=="schedule"]
    release_times = {int(k):v["time_s"] for k,v in r["releases"].items()}
    # A real handoff requires reuse of a released member. Parallel work alone
    # cannot count. Any overlap in actual service is an execution error.
    occupied = {}
    relay, expanded = 0, 0
    for d in r["dispatches"]:
        j = d["target_id"]
        reused = False
        for i in d["members"]:
            if i in occupied:
                prev = occupied[i]
                if prev not in release_times or release_times[prev] > d["time"]+1.e-8:
                    raise ValueError("Overlapping physical occupancy")
                reused = True
            occupied[i] = j
        relay += int(reused and d["kind"]=="new")
        expanded += int(d["kind"]=="reinforcement")
    return dict(success=success, collision=r["contact"], reason=r["reason"], tasks=n,
                confirmed=len(release_times), elapsed_s=r["elapsed_s"], relay=relay, reinforced=expanded,
                resets=sum(r["hold_resets"]), first=first, no_dispatch=len(r["unstarted"]),
                first_fallback=decisions[0]["local_fallback"],
                fallbacks=sum(d["local_fallback"] for d in decisions),
                nominal=decisions[0].get("selected"))


def paired(rows):
    if not rows:
        raise ValueError("Empty comparison")
    n = len(rows)
    counts = Counter()
    cells = defaultdict(list)
    elapsed = []
    for r in rows:
        a,b = r["left"], r["right"]
        key = {(True, True):"both", (True,False):"loss", (False,True):"gain",
               (False,False):"neither"}[(a["success"],b["success"])]
        counts[key] += 1
        if key=="both":
            elapsed.append(b["elapsed_s"]-a["elapsed_s"])
        counts["changed_first"] += a["first"] != b["first"]
        cells[(r["deadline"],a["tasks"],r["orientation"])].append(int(b["success"])-int(a["success"]))
    # Resample the paired source, never individual tasks or events.
    rng = np.random.default_rng(41)
    boot = np.zeros(4000)
    for key in sorted(cells):
        sample = cells[key]
        boot += rng.choice(sample,(len(boot),len(sample))).sum(axis=1)
    result = dict(sources=n, **{k:counts[k] for k in ("both","neither","gain","loss","changed_first")},
                  delta=(counts["gain"]-counts["loss"])/n,
                  paired_stratified_interval95=np.quantile(boot/n,[.025,.975]).tolist()
                  if min(map(len,cells.values()))>=2 else None,
                  common_time_delta_s=fsum(elapsed)/len(elapsed) if elapsed else None)
    for side in ("left","right"):
        group = [r[side] for r in rows]
        result[side] = dict(outcomes=Counter(x["reason"] for x in group),
                            collisions=Counter(x["collision"] for x in group if x["collision"]),
                            **{k:sum(x[k] for x in group) for k in ("success","confirmed","tasks","relay",
                               "reinforced","resets","first_fallback","fallbacks","no_dispatch")})
    return result


def compare(left,right,*,control_ablation=False):
    original,records = read_sources(left,"dev")
    other,trials = read_sources(right,"dev")
    if any(original[k] != other[k] for k in ("scenes","integrator","dt","seed")):
        raise ValueError("Paired runs require the same policy, integration and sources")
    if control_ablation:
        if ({original["policy"],other["policy"]} != {"course-rule","trained"}
                or any(p["fit_sha256"] or p["iterations"] for p in (original,other))
                or original.get("encounter_guard",False)!=other.get("encounter_guard",False)):
            raise ValueError("Control ablation must keep the same safety and motion baseline")
    elif (original["checkpoint_sha256"],original["policy"]) != (other["checkpoint_sha256"],other["policy"]):
        raise ValueError("Controller changed outside a control ablation")
    joint = {r["source_group"]:r for r in trials}
    if set(joint) != {r["source_group"] for r in records}:
        raise ValueError("Mismatched source groups")
    rows = []
    for r in records:
        t = joint[r["source_group"]]
        if (r["scene_sha256"] != t["scene_sha256"] or r["deadline_s"] != t["deadline_s"]
                or r["seed"]!=t["seed"] or r["arm"]!="baseline" or t["arm"]!="baseline"):
            raise ValueError("Mismatched scenes or training intervention")
        rows.append(dict(source=r["source_group"], deadline=r["deadline_s"], orientation=r["seed"]%4,
                         left=terminal(r),right=terminal(t)))
    return dict(inputs=[file_sha256(f/"summary.json") for f in (left,right)], overall=paired(rows),
                budgets={str(d):paired([r for r in rows if r["deadline"]==d])
                         for d in sorted({r["deadline"] for r in rows})}, rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--control-ablation", action="store_true")
    p.add_argument("--left", type=Path, required=True)
    p.add_argument("--right", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args=p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    result = compare(args.left,args.right,control_ablation=args.control_ablation)
    atomic_json(args.out,result)
    print(json.dumps(result["overall"]))
