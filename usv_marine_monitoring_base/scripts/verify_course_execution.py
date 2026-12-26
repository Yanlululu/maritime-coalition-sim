"""Audit the measured action chain, occupancy and physical continuation at both steps."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.records import atomic_json, canonical_json, file_sha256


def require(ok, message):
    if not ok:
        raise ValueError(message)


def actions(data, weight):
    policy, raw, applied = data["policy_action"], data["action"], data["projected"]
    idle = data["idle_override"]
    theta = data["theta"]
    require(np.array_equal(idle, data["assignments"][:-1] < 0), "Standby mask differs from assignments")
    require(np.all(theta == weight), "Changed member weight")
    expected = (1.-theta)*data["boids"] + theta*data["decision"]
    require(np.array_equal(policy, expected), "Fusion action differs from its two inputs")
    require(np.array_equal(policy[~idle], raw[~idle]), "Standby execution changed an active command")
    require(all(np.all(np.isfinite(a) & (np.abs(a) <= 1.+1e-8)) for a in (policy,raw,applied)),
            "Invalid controller or safety action")
    changed = np.any(np.abs(raw-applied)>1e-8, axis=-1)
    return Counter(active=int((~idle).sum()), idle=int(idle.sum()),
                   projected=int(changed.sum()), projected_active=int(changed[~idle].sum()))


def audit(record, data, weight):
    metrics = actions(data, weight)
    cfg = record["config"]
    times, state, assignment = data["time"], data["state"], data["assignments"]
    result = record["result"]
    require(times[0] == 0. and np.all(np.diff(times)>0.) and times[-1] == result["elapsed_s"]
            and times[-1] <= cfg["horizon"]+1e-9, "Invalid physical clock")
    require(all(t["deadline"] == cfg["horizon"] for t in record["scene"]["targets"]),
            "Mixed deadlines")
    require(len(times) == len(data["action"])+1, "Control interval count")
    expected = np.full_like(assignment, -1)
    released = set()
    for dispatch in record["dispatches"]:
        j, crew = dispatch["target_id"], dispatch["members"]
        begin = int(np.searchsorted(times, dispatch["time"]))
        require(begin < len(times) and times[begin] == dispatch["time"]
                and np.array_equal(state[begin, crew], dispatch["physical_state"]),
                "Dispatch changed pose, velocity or time")
        stop = len(times)
        release = record["releases"].get(str(j))
        if release:
            stop = int(np.searchsorted(times, release["time"]))
            require(set(crew) <= set(release["members"]) and begin < stop < len(times),
                    "Withdrawal, missing release or nonpositive service")
        require(len(crew)==len(set(crew)) and np.all(expected[begin:stop, crew] == -1),
                "A member was used twice")
        expected[begin:stop, crew] = j
        metrics[dispatch["kind"]] += 1
    require(np.array_equal(assignment, expected), "Occupancy must span issue through actual release")
    for key, item in record["releases"].items():
        j, crew = int(key), item["members"]
        k = int(np.searchsorted(times, item["time"]))
        require(times[k] == item["time"] and not data["confirmed"][k-1,j] and data["confirmed"][k,j]
                and data["hold"][k,j] == cfg["T_hold"] and np.all(data["release_time"][k,crew] == times[k])
                and np.array_equal(state[k,crew], item["state"]), "Release precedes physical confirmation")
        require(3 <= len(crew) <= 6 and np.array_equal(np.flatnonzero(assignment[k-1]==j), crew),
                "Incomplete or invalid release")
        metrics["released"] += len(crew)
        metrics["reused"] += len(set(crew) & released)
        released.update(crew)
    require(data["confirmed"][-1].sum()==len(record["releases"]), "Missing task release")
    require((result["reason"] == "safe_success") ==
            (bool(np.all(data["confirmed"][-1])) and record["collision"] is None), "Batch label mismatch")
    metrics[result["reason"]] += 1
    return metrics


def evaluate(root):
    read = lambda p: json.loads(p.read_bytes())
    report = read(root/"summary.json")
    plan = read(root/"plan.json")
    manifest = read(root/"manifest.json")
    require(report["plan"] == plan and plan.get("scheduler") == "DispatchBaseline", "Wrong experiment")
    require(sha256(canonical_json(manifest)).hexdigest() == report["raw_manifest_sha256"],
            "Inconsistent manifest")
    for key, digest in manifest.items():
        path = root/key
        require(path.resolve().is_relative_to(root.resolve()) and file_sha256(path)==digest, "Changed trace")
    groups = {}
    for dt in plan["steps"]:
        total = Counter()
        for scene, info in plan["scenes"].items():
            stem = f"raw/{info['seed']}-{round(1000*dt)}ms"
            require(all(stem+ext in manifest for ext in (".json",".npz")), "Missing trace pair")
            row = read(root/(stem+".json"))
            require(row["scene"]["id"]==scene and row["config"]["dt_sim"]==dt, "Wrong source")
            with np.load(root/(stem+".npz"), allow_pickle=False) as obj:
                total.update(audit(row, {k:obj[k] for k in obj.files}, plan["weight"]))
        groups[str(dt)] = total
    return dict(manifest_sha256=report["raw_manifest_sha256"], per_step=groups,
                action_units="vessel-control intervals", release_units="member releases")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = evaluate(a.run)
    atomic_json(a.out, result)
    print(result["per_step"])
