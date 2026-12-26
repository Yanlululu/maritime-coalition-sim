"""Fixed tracking and scheduling on development scenes, including a fresh cohort."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines.tracking_feedback import TrackingFeedback
from data.records import atomic_json, atomic_npz, canonical_json, file_sha256
from data.thesis_protocol import collision_context, with_batch_deadline
from env.scenarios import benchmark_scenes, canonical_bytes
from env.thesis import generate_batch
from env.world import World
from scheduling import EXECUTION_POLICY_VERSION, Fixed3Parallel, ensure_fleet_execution_controller
from scheduling.engine import mission_boundaries
from scripts.diagnose_execution import DEV, NUMERICAL_SCREEN, execution_files, sensitivity

STEPS = (.05, .025)
GROUPS = ("legacy_geometry", "joint_210", "fresh_dev_210")
FIELDS = ("time", "state", "target_pos", "target_vel", "assignments", "confirmed",
          "hold", "hold_resets", "release_time", "gaps", "valid_counts")


def scenes():
    for scale in ("6_3", "9_4"):
        for entry, scene in list(benchmark_scenes(DEV, [scale]))[:4]:
            if sha256(canonical_bytes(scene)).hexdigest() != entry["sha256"]:
                raise ValueError("Source scene integrity failure")
            yield GROUPS[0], with_batch_deadline(scene)
    for group, base in zip(GROUPS[1:], (0, 500), strict=True):
        for n, m, offset in ((6, 3, 0), (9, 4, 100)):
            for index in range(base+offset, base+offset+4):
                yield group, generate_batch(n, m, index, split="dev", deadline=210.)


def run(scene, dt, out, *, course=False, checkpoint=None, weight=0., integrator="legacy"):
    config = dict(dt_sim=dt)
    if integrator != "legacy":
        config["integrator"] = integrator
    if course:
        from control.course_controller import CourseController
        from env.world import COURSE_FRAME
        from scheduling.dispatch_baseline import DispatchBaseline
        config["role_frame"] = COURSE_FRAME
        policy = CourseController(checkpoint, weight=weight)
        scheduler = DispatchBaseline(seed=41)
    else:
        policy = TrackingFeedback()
        scheduler = Fixed3Parallel()
    w = World(scene, config=config)
    if scene["split"] != "dev" or w.dt_control != .2 or not w.config["safety_enabled"]:
        raise ValueError("Require guarded dev scenes at the original control period")
    controller = ensure_fleet_execution_controller(policy)
    decisions = []
    releases = {}

    def observe(event):
        if event["kind"] == "schedule":
            meta = event["decision"]["metadata"]
            decisions.append(dict(t=w.time, fallback=meta.get("local_fallback", False),
                                  proposals=meta.get("proposals"), valid=meta.get("valid"),
                                  unsupported=meta.get("unsupported"), selected=meta.get("selected"),
                                  triggers=event["triggers"]))
        if event["kind"] != "task_completed":
            return
        j, ids = event["target_id"], sorted(event["released_members"])
        if (j in releases or event["time"] != w.time or w.completion_times[j] != w.time
                or not 3 <= len(ids) <= 6 or not np.all(w.release_time[ids] == w.time)
                or not np.all(w.status[ids] == "IDLE")):
            raise AssertionError("Release does not coincide with physical confirmation")
        releases[j] = dict(time=w.time, members=ids, state=w.state[ids].copy())

    driver = mission_boundaries(w, scheduler, event_callback=observe)
    boundary = next(driver)
    trace = {k: [] for k in FIELDS + ("action", "projected", "reward")}
    details = ("theta", "decision", "boids", "policy_action", "idle_override") if course else ()
    trace.update({k: [] for k in details})
    while True:
        for k in FIELDS:
            trace[k].append(np.copy(getattr(w, k)))
        if boundary.done:
            break
        d = controller.action_details(w)
        command = d["action"]
        for k in details:
            trace[k].append(d[k].copy())
        trace["action"].append(command)
        boundary = driver.send(command)
        trace["projected"].append(w.last_action.copy())
        trace["reward"].append(boundary.reward)
    if (not w.done or boundary.result.constraint_violations or len(releases) != w.confirmed.sum()
            or w.safety_filter.calls != w.control_steps):
        raise AssertionError("Incomplete physical run")
    arrays = {k: np.stack(v) for k, v in trace.items()}
    tasks = {i: dict(completion_s=float(t) if np.isfinite(t) else None, resets=int(w.hold_resets[i]))
             for i, t in enumerate(w.completion_times)}
    contact = w.last_collision
    reused = sum(len(r["members"]) for r in releases.values()) - len({
        i for r in releases.values() for i in r["members"]})
    rates = dict(reused_releases=reused, schedules=len(decisions), min_distance=w.minimum_separation,
                 fallbacks=sum(int(d["fallback"]) for d in decisions),
                 interventions=w.safety_filter.interventions, controls=w.control_steps)
    row = dict(scene=scene["id"], arm=controller.version, dt=dt, reason=w.reason, elapsed_s=w.time,
               execution=rates, tasks=tasks, collision=collision_context(contact, w.assignments),
               contact_ids=[contact["first"], contact["second"]] if contact else None)
    path = out/"raw"/f"{scene['seed']}-{round(dt*1000)}ms"
    atomic_npz(str(path)+".npz", **arrays)
    atomic_json(str(path)+".json", dict(scene=scene, config=w.config, result=row, collision=contact,
                decisions=decisions, dispatches=w.dispatch_log, releases=releases, lifecycle=w.lifecycle,
                interventions=w.safety_filter.interventions))
    return row, arrays, releases


def pair(job):
    group, scene, out, options, repeat = job
    (coarse, a, first), (fine, b, second) = [run(scene, dt, out, **options) for dt in STEPS]
    if repeat:
        check, arrays, _ = run(scene, STEPS[0], out/"repeat", **options)
        if (canonical_json(coarse) != canonical_json(check)
                or any(not np.array_equal(arrays[k], v, equal_nan=True) for k, v in a.items())):
            raise AssertionError("Repeated physical trace differs")
    result = sensitivity(coarse, fine, a, b)
    result["repeat_verified"] = repeat
    for side, r in (("coarse", coarse), ("fine", fine)):
        result[side].update(r["execution"])
    differences = result["differences"]
    for side, releases in (("coarse", first), ("fine", second)):
        result[side]["released_by_target"] = {j: r["members"] for j, r in releases.items()}
    if result["coarse"]["released_by_target"] != result["fine"]["released_by_target"]:
        differences.append("released_members")
    dt, offsets = [], []
    for j in first.keys() & second.keys():
        left, right = first[j], second[j]
        dt.append(abs(left["time"]-right["time"]))
        if left["members"] == right["members"]:
            offsets.extend(np.linalg.norm(left["state"][:, :2]-right["state"][:, :2], axis=-1))
    if max(offsets, default=0.) > NUMERICAL_SCREEN["max_position_m"]:
        differences.append("release_position")
    return dict(result, group=group, matched_release_hulls=len(offsets),
                release_time_max_s=max(dt, default=None), release_position_max_m=max(offsets, default=None),
                review_required=bool(differences))


def totals(rows):
    report = dict(scenes=len(rows), review_required=sum(r["review_required"] for r in rows),
                  flags=Counter(k for r in rows for k in r["differences"]),
                  hull_rmse_median_m=float(np.median([r["hull_rmse_m"] for r in rows])),
                  hull_max_m=max(r["hull_max_m"] for r in rows))
    for side in ("coarse", "fine"):
        items = [r[side] for r in rows]
        report[side] = dict(dt_s=items[0]["dt_s"], terminal=Counter(r["terminal"] for r in items),
                            collisions=Counter(r["context"] for r in items if r["context"]),
                            confirmations=sum(t is not None for r in items for t in r["confirmed_s"]),
                            targets=sum(len(r["confirmed_s"]) for r in items),
                            released_hulls=sum(len(m) for r in items for m in r["released_by_target"].values()),
                            min_distance_m=min(r["min_distance"] for r in items),
                            schedules=sum(r["schedules"] for r in items),
                            fallbacks=sum(r["fallbacks"] for r in items),
                            reused_releases=sum(r["reused_releases"] for r in items),
                            hold_resets=sum(sum(r["resets"]) for r in items))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--course", action="store_true", help="Use course guidance and DispatchBaseline")
    parser.add_argument("--actor-assets", type=Path, help="Pinned 77-feature transfer with --course")
    parser.add_argument("--weight", type=float, default=0.)
    parser.add_argument("--integrator", choices=("legacy", "midpoint"), default="legacy")
    parser.add_argument("--repeat", action="store_true", help="Replay one case from each group at .05 s")
    args = parser.parse_args()
    if (args.weight or args.actor_assets) and not args.course:
        parser.error("Transfer requires --course")
    if not 0 <= args.weight <= 1 or bool(args.weight) != bool(args.actor_assets):
        parser.error("Specify both actor assets and a positive weight up to one for transfer")
    checkpoint = None
    if args.actor_assets:
        from scripts.diagnose_thesis import weights
        checkpoint = weights(args.actor_assets, 41)
    options = dict(course=args.course, checkpoint=checkpoint, weight=args.weight, integrator=args.integrator)
    cases = list(scenes())
    if len(cases) != 24 or len({s["seed"] for _, s in cases}) != 24:
        raise ValueError("Overlapping or missing development scenes")
    files = execution_files()
    for path in ("scripts/diagnose_execution.py", "scripts/check_tracking.py", "baselines/tracking_feedback.py"):
        files[path] = file_sha256(ROOT/path)
    plan = dict(controller=TrackingFeedback.version, scheduler="Fixed3Parallel", idle=EXECUTION_POLICY_VERSION,
                steps=STEPS, control_s=.2, numerical_screen=NUMERICAL_SCREEN,
                release_screen="Compare membership by target and matched release poses at actual completion. "
                               "Flag membership changes or displacement over the same position threshold.",
                scope="Development only. First two groups used for controller development. Fresh indices "
                      "500..503 and 600..603 are a separate check with the same fixed controller.",
                scenes={s["id"]: dict(group=g, seed=s["seed"], sha256=sha256(canonical_bytes(s)).hexdigest())
                        for g, s in cases}, files=files)
    if args.course:
        from control.course_controller import CourseController
        from env.world import COURSE_FRAME
        for f in ("control/course_controller.py", "control/course_feedback.py", "scheduling/dispatch_baseline.py",
                  "scheduling/nominal_release.py", "scheduling/thesis_scheduler.py", "scheduling/thesis_selection.py"):
            files[f] = file_sha256(ROOT/f)
        plan.update(controller=CourseController.version, scheduler="DispatchBaseline", seed=41,
                    scope="Three development cohorts, no formal cases", role_frame=COURSE_FRAME,
                    weight=args.weight, checkpoint_sha256=file_sha256(checkpoint) if checkpoint else None,
                    observation="course-v5-transfer-v1" if checkpoint else None)
    plan.update(integrator=args.integrator, repeat_first=args.repeat)
    args.out.mkdir(parents=True, exist_ok=False)
    atomic_json(args.out/"plan.json", plan)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(pair, [
            (g, s, args.out, options, args.repeat and i % 8 == 0)
            for i, (g, s) in enumerate(cases)]))
    groups = {g: totals([r for r in rows if r["group"] == g]) for g in GROUPS}
    manifest = {str(f.relative_to(args.out)): file_sha256(f) for f in sorted(args.out.rglob("*")) if f.is_file()}
    atomic_json(args.out/"manifest.json", manifest)
    summary = dict(plan=plan, totals=groups, cases=rows, raw_manifest_sha256=sha256(canonical_json(manifest)).hexdigest())
    atomic_json(args.out/"summary.json", summary)
    print(json.dumps(groups))


if __name__ == "__main__":
    main()
