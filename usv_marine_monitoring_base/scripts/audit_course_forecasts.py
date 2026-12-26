"""Check first-decision release forecasts against recorded 50 ms development runs.

Rebuild the initial schedule once, with no controller or physical integration.
Scores compare the predictor at its own forecast release and the observed hull
at actual release. The position error therefore includes timing error. The
time score counts each target once, even when it releases several members.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import atan2, cos, degrees, dist, hypot, sin
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.records import atomic_json, file_sha256
from env.dynamics import earth_velocity
from env.scenarios import canonical_bytes
from env.world import COURSE_FRAME, World
from scheduling.dispatch_baseline import DispatchBaseline


def member_error(forecast, hull, current):
    """Compare positions in XY and velocities in the ground frame."""
    actual_v = earth_velocity(np.asarray(hull), current)
    angle = forecast["heading"] - hull[2]
    return dict(position_m=dist(forecast["position"], hull[:2]),
                heading_deg=abs(degrees(atan2(sin(angle), cos(angle)))),
                velocity_mps=dist(forecast["velocity"], actual_v),
                speed_mps=abs(hypot(*forecast["velocity"])-hypot(*actual_v)))


def _align(j, release, trace):
    # A boat can start another task at exactly this boundary. Match by
    # confirmation and member ID, never by the after-dispatch assignment.
    frames = np.flatnonzero(trace["confirmed"][:, j])
    if not len(frames):
        raise ValueError("Recorded release has no physical confirmation")
    k = frames[0]
    ids = release["members"]
    if (not k or trace["time"][k] != release["time"]
            or set(np.flatnonzero(trace["assignments"][k-1] == j)) != set(ids)
            or not np.all(trace["release_time"][k, ids] == release["time"])
            or not np.array_equal(trace["state"][k, ids], release["state"])):
        raise ValueError("Release does not match the confirmation frame")
    return k


def audit_case(record, trace, group):
    scene, cfg = record["scene"], record["config"]
    if (cfg["dt_sim"] != .05 or cfg["integrator"] != "midpoint"
            or cfg["role_frame"] != COURSE_FRAME or scene["split"] != "dev"):
        raise ValueError("Only 50 ms midpoint development cases are supported")
    world = World(scene, config=cfg)
    policy = DispatchBaseline(seed=41)
    decision = policy.schedule(world.global_state())
    forecast = policy.last_decode
    starts = {d["target_id"]: d for d in record["dispatches"] if d["kind"] == "new"}
    immediate = {d["target_id"]: sorted(d["members"]) for d in decision.new_coalitions}
    actual = {j: sorted(d["members"]) for j, d in starts.items() if d["time"] == 0.}
    first = record["decisions"][0]
    if (trace["time"][0] != 0. or not np.array_equal(trace["state"][0], world.state)
            or first["t"] != 0. or immediate != actual
            or first["fallback"] != decision.metadata["local_fallback"]
            or first["selected"] != (list(decision.metadata["selected"]) if forecast else None)):
        raise ValueError("Initial dispatch or selected objective differs from recorded run")
    tasks = []
    for j in range(world.n_targets):
        dispatch = starts.get(j)
        actual_crew = sorted(dispatch["members"]) if dispatch else []
        predicted = immediate[j] if j in immediate else sorted(decision.pending_coalitions[j])
        additions = [d for d in record["dispatches"] if d["target_id"] == j and d["kind"] == "reinforcement"]
        release = record["releases"].get(str(j))
        timing = forecast.timings[j] if forecast else None
        task = dict(target_id=j, initial_dispatch=j in immediate,
                    forecast_members=predicted, actual_start_members=actual_crew,
                    forecast_dispatch_s=timing.dispatch_time if timing else None,
                    actual_dispatch_s=dispatch["time"] if dispatch else None,
                    forecast_release_s=timing.release_time if timing else None,
                    actual_release_s=release["time"] if release else None,
                    reassigned=dispatch is not None and actual_crew != predicted,
                    reinforcements=[dict(time_s=d["time"], members=d["members"]) for d in additions])
        tasks.append(task)
        if release:
            k = _align(j, release, trace)
        if j not in immediate:
            task["status"] = "future"
        elif additions:
            task["status"] = "reinforced"
        elif not release:
            task["status"] = "no_release"
        elif timing is None:
            task["status"] = "unsupported"
        else:
            prior = trace["assignments"][:k] == j
            if (not np.all(prior[:, predicted]) or not np.all(prior.sum(axis=1) == len(predicted))
                    or sorted(release["members"]) != predicted or sorted(timing.release_states) != predicted):
                raise ValueError("Unlogged crew change before immediate task release")
            dt = timing.release_time - release["time"]
            task.update(status="scored", release_error_s=abs(dt), signed_release_error_s=dt, members=[])
            for uid in predicted:
                hull = trace["state"][k, uid]
                pred = timing.release_states[uid]
                task["members"].append(dict(
                    member_id=uid, role=pred["role"], predicted_xy=pred["position"],
                    observed_xy=hull[:2].tolist(), predicted_yaw=pred["heading"], observed_yaw=hull[2],
                    predicted_ground_velocity=pred["velocity"],
                    observed_ground_velocity=earth_velocity(hull, world.current).tolist(),
                    **member_error(pred, hull, world.current)))
    return dict(group=group, scene=scene["id"], seed=scene["seed"], tasks=tasks)


def _stats(values):
    if not values:
        return None
    return dict(n=len(values), mean=np.mean(values), median=np.median(values),
                p90=np.percentile(values, 90), maximum=max(values))


def summarize(cases):
    tasks = [t for c in cases for t in c["tasks"]]
    scored = [t for t in tasks if t["status"] == "scored"]
    members = [u for t in scored for u in t["members"]]
    future = [t for t in tasks if t["status"] == "future"]
    return dict(sources=len(cases), targets=len(tasks), status=dict(Counter(t["status"] for t in tasks)),
                future_reassigned=sum(t["reassigned"] for t in future),
                future_reinforced=sum(bool(t["reinforcements"]) for t in future),
                future_both=sum(t["reassigned"] and bool(t["reinforcements"]) for t in future),
                release_time_abs_s=_stats([t["release_error_s"] for t in scored]),
                release_time_bias_s=np.mean([t["signed_release_error_s"] for t in scored]) if scored else None,
                member_errors={key: _stats([m[key] for m in members])
                               for key in ("position_m", "heading_deg", "velocity_mps", "speed_mps")})


def audit(root):
    root = Path(root)
    manifest = json.loads((root/"manifest.json").read_bytes())
    digest = file_sha256(root/"manifest.json")
    if json.loads((root/"summary.json").read_bytes())["raw_manifest_sha256"] != digest:
        raise ValueError("Changed input manifest")
    def checked(name):
        path = root/name
        if file_sha256(path) != manifest[name]:
            raise ValueError(f"Changed input file {name}")
        return path
    plan = json.loads(checked("plan.json").read_bytes())
    if plan["scheduler"] != "DispatchBaseline" or plan["seed"] != 41 or plan["integrator"] != "midpoint":
        raise ValueError("Different scheduling or integration protocol")
    for name, expected in plan["files"].items():
        if name.startswith(("env/", "scheduling/")) and file_sha256(ROOT/name) != expected:
            raise ValueError(f"Changed implementation {name}")
    cases = []
    for scene_id, spec in plan["scenes"].items():
        base = f'raw/{spec["seed"]}-50ms'
        record = json.loads(checked(base+".json").read_bytes())
        if (record["scene"]["id"] != scene_id or
                sha256(canonical_bytes(record["scene"])).hexdigest() != spec["sha256"]):
            raise ValueError("Case differs from plan")
        with np.load(checked(base+".npz"), allow_pickle=False) as data:
            trace = {k: data[k] for k in ("time", "state", "confirmed", "assignments", "release_time")}
        cases.append(audit_case(record, trace, spec["group"]))
    return dict(schema="course-initial-release-audit-v1", dt_s=.05, integrator="midpoint",
                scope="Immediate tasks with unchanged crews only, no further physical simulation",
                timing="Forecast minus actual, measured once per task. Pose errors include clock error.",
                units="World XY metres, shortest yaw difference in degrees, ground velocity and speed in m/s",
                input_manifest_sha256=digest, script_sha256=file_sha256(__file__),
                overall=summarize(cases),
                groups={g: summarize([c for c in cases if c["group"] == g])
                        for g in sorted({c["group"] for c in cases})}, cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.run)
    atomic_json(args.out, report)
    print(json.dumps(report["overall"], indent=2))
