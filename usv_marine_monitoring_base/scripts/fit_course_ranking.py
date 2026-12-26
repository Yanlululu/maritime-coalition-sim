"""Small train-only ridge benchmark for eight-second course configuration costs.

This is an offline ranking diagnostic. No development row may enter fitting.
Use --checkpoint ... --out NEW_DIR --grid ACTOR_GRID, or run collection,
fitting and evaluation as separate, resumable stages.
"""
from __future__ import annotations

import argparse
import json
from math import pi as PI
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control.matching import hungarian_assignment
from control.rollout import RolloutCost
from control.trained_course import TrainedCourseController
from data.collecting import save_snapshot
from data.records import (atomic_json, canonical_json, decode_snapshot, file_sha256,
                          implementation_fingerprint, snapshot_hash)
from data.thesis_protocol import with_batch_deadline
from env.scenarios import generate_scene
from env.world import COURSE_FRAME, World
from scheduling import Fixed3Parallel, ensure_fleet_execution_controller
from scripts.enumerate_thesis_configs import GRID, HORIZON, MATCHINGS, REFERENCE, VECTORS, _warmup

PHASES = ("approach",)*6 + ("mid_hold",)*6 + ("ten_seconds",)*3 + ("nearby",)*3
SEEDS = tuple(range(28_501_000, 28_501_000 + len(PHASES)))
RIDGE = 30.
SETTINGS = dict(role_frame=COURSE_FRAME, integrator="midpoint", dt_sim=.05,
                dt_control=.2, safety_enabled=True)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def candidate_set(reference, seed):
    """Exactly three vectors per permutation and two permutations per vector."""
    reference = tuple(reference)
    rng = np.random.default_rng(seed)
    rest = [p for p in MATCHINGS if p != reference]
    rng.shuffle(rest)
    heterogeneous = list(VECTORS[3:])
    rng.shuffle(heterogeneous)
    uniforms = [REFERENCE, (0.,)*3, (1.,)*3] * 2
    return [(p, w) for i, p in enumerate([reference, *rest])
            for w in (uniforms[i], heterogeneous[i], heterogeneous[(i+1) % 6])]


def training_plan(checkpoint):
    return dict(split="train", sources=list(zip(SEEDS, PHASES)), settings=SETTINGS,
                controller=TrainedCourseController.version, checkpoint_sha256=file_sha256(checkpoint),
                horizon_s=HORIZON, candidate_rule="18 balanced configurations, includes reference",
                learner="standardized ridge on log1p(J) minus log1p(constant-current-state J)",
                ridge=RIDGE, development="frozen three-member actor grid", formal=False)


def collect_case(out, controller, seed, phase):
    nearby = phase == "nearby"
    scene = generate_scene(6 if nearby else 3, 3 if nearby else 1, seed, split="train")
    if nearby:
        scene = with_batch_deadline(scene)
    scene["config"].update(SETTINGS)
    world = World(scene)
    tid = 0
    if nearby:
        decision = Fixed3Parallel().schedule(world.global_state())
        world.apply_decision(decision)
        tid = int(decision.new_coalitions[0]["target_id"])
    if phase == "ten_seconds":
        while not world.done and world.time < 10.-1e-9:
            world.step(controller.act(world), max_dt=10.-world.time)
        available = not world.done and not world.confirmed[tid]
    else:
        available = _warmup(world, controller, phase, tid)
    state = world.save_state()
    identity = snapshot_hash(state)
    folder = out/"train"/str(seed)
    snapshot = folder/"snapshot.json"
    save_snapshot(snapshot, scene, state, world.global_state())
    case = dict(scene=scene["id"], seed=seed, phase=phase, time=world.time, target_id=tid,
                available=available, state_hash=identity, snapshot_sha256=file_sha256(snapshot),
                reason=world.reason, rows=[])
    if not available:
        case["unavailable"] = "terminal" if world.done else "landmark_not_observed"
        return case
    candidates = candidate_set(hungarian_assignment(world, tid), seed)
    atomic_json(folder/"candidates.json", candidates)
    role = controller.save_state()
    scorer = RolloutCost(world, controller)
    for p, w in candidates:
        result = scorer.rollout_cost(state, list(p), list(w), HORIZON, tid)
        require(snapshot_hash(world.save_state()) == identity and role == controller.save_state(),
                "Rollout restoration failed")
        case["rows"].append({k: result[k] for k in (
            "pi", "lambdas", "J", "components", "penalty", "feasible", "reason",
            "elapsed", "target_confirmed", "policy_steps", "physics_steps")})
    return case


def collect(out, checkpoint):
    controller = ensure_fleet_execution_controller(TrainedCourseController(checkpoint))
    out.mkdir(parents=True, exist_ok=False)
    plan = dict(**training_plan(checkpoint), implementation=implementation_fingerprint(ROOT),
                execution_policy=controller.execution_policy)
    atomic_json(out/"plan.json", plan)
    records = []
    for seed, phase in zip(SEEDS, PHASES, strict=True):
        case = collect_case(out, controller, seed, phase)
        path = out/"train"/str(seed)/"future.json"
        atomic_json(path, case)
        records.append(dict(seed=seed, phase=phase, rows=len(case["rows"]), sha256=file_sha256(path)))
        print("Train", seed, phase, case["reason"], len(case["rows"]), flush=True)
    atomic_json(out/"train.json", records)


# No scene identifier, elapsed time, random state, policy output, future
# trajectory, release information, or candidate outcome enters this map.
OBSERVED = ("xy", "heading", "velocity", "target", "target_velocity", "slots",
            "radius", "gap_excess", "invalid_fraction", "hold_left", "safety")
FEATURES = ("range", "radial_error_sq", "role_error", "role_error_sq", "worst_role_error",
            "role_angular_error", "heading_error", "closing_speed", "contact_speed",
            "gap_excess_sq", "invalid_fraction", "hold_left", "safety", "mean_lambda",
            "lambda_std", "lambda_role_error", "lambda_heading_error", "lambda_closing_speed",
            "lambda_angular_error", "lambda_hold_left", "lambda_range")


def observe(world, tid):
    members = world._crews[tid]
    require(len(members) == 3 and not world.confirmed[tid], "Require a live three-member team")
    xy = world.state[:, :2]
    i, j = np.triu_indices(len(xy), 1)
    hull = np.linalg.norm(xy[i]-xy[j], axis=1).min()
    targets = world.target_pos[world.active_target_ids]
    contact = np.linalg.norm(xy[:, None, :]-targets[None, :, :], axis=2).min()
    return dict(xy=xy[members], heading=world.state[members, 2], velocity=world.boat_velocities()[members],
                target=world.target_pos[tid], target_velocity=world.target_vel[tid],
                slots=world.reference_slots(tid), radius=world.radius,
                gap_excess=max(0., world.gaps[tid]-world.phi_gap_max)/PI,
                invalid_fraction=1.-world.valid_counts[tid]/len(members),
                hold_left=1.-min(1., world.hold[tid]/world.T_hold),
                safety=max(0., (world.r_safe+3.-min(hull, contact))/3.)**2)


def features(obs, permutation, weights):
    """Sort by assigned role before reductions so member relabeling is exact."""
    require(set(obs) == set(OBSERVED), "Unexpected observation channel")
    p, w = np.asarray(permutation), np.asarray(weights, dtype=float)
    require(p.shape == (3,) and p.dtype.kind in "iu" and sorted(p) == [0, 1, 2]
            and w.shape == (3,) and np.all((0. <= w) & (w <= 1.)), "Malformed configuration")
    inverse = np.argsort(p)
    xy, heading, velocity, w = (a[inverse] for a in (obs["xy"], obs["heading"], obs["velocity"], w))
    ray = (xy-obs["target"])/obs["radius"]
    radius = np.linalg.norm(ray, axis=1)
    dest = obs["slots"]-xy
    distance = np.linalg.norm(dest, axis=1)
    error = distance/obs["radius"]
    direction = dest/np.maximum(1e-12, distance[:, None])
    alignment = 1. - (direction*np.column_stack((np.cos(heading), np.sin(heading)))).sum(axis=1)
    closing = (direction*(velocity-obs["target_velocity"])).sum(axis=1)
    role = (obs["slots"]-obs["target"])/obs["radius"]
    angular = 1. - (ray*role).sum(axis=1)/np.maximum(1e-12, radius)
    radial, slot = np.mean((radius-1.)**2), np.mean(error**2)
    gap, invalid, hold, safety = (obs["gap_excess"]**2, obs["invalid_fraction"],
                                  obs["hold_left"], obs["safety"])
    # Cost if the instantaneous geometric state persisted for the full
    # horizon, plus the same 0.25 terminal coefficient as RolloutCost.
    baseline = 1.25*(radial+.25*slot + 2.*(gap+invalid) + hold + 10.*safety)
    x = np.array([radius.mean(), radial, error.mean(), slot, error.max(), angular.mean(),
                  alignment.mean(), closing.mean(), np.linalg.norm(obs["target_velocity"]),
                  gap, invalid, hold, safety, w.mean(), w.std(), (w*error).mean(),
                  (w*alignment).mean(), (w*closing).mean(), (w*angular).mean(),
                  w.mean()*hold, (w*radius).mean()])
    require(len(x) == len(FEATURES) and np.isfinite(x).all(), "Invalid geometric feature")
    return x, baseline


def restore(path, record, split):
    require(file_sha256(path) == record["snapshot_sha256"], "Snapshot hash mismatch")
    saved = load(path)
    world = World(saved["scene"])
    world.restore_state(decode_snapshot(saved["snapshot"]))
    require(world.scene["split"] == split and record["scene"] in
            {world.scene["id"], world.scene.get("design", {}).get("source_scene_id")}
            and snapshot_hash(world.save_state()) == record["state_hash"]
            and all(world.config[k] == v for k, v in SETTINGS.items()), "Snapshot contract mismatch")
    return world


def training_examples(out):
    manifest = load(out/"train.json")
    require([(r["seed"], r["phase"]) for r in manifest] == list(zip(SEEDS, PHASES)), "Train draw mismatch")
    examples = []
    for ref in manifest:
        seed = ref["seed"]
        folder = out/"train"/str(seed)
        path = folder/"future.json"
        require(file_sha256(path) == ref["sha256"], "Training label hash mismatch")
        rec = load(path)
        world = restore(folder/"snapshot.json", rec, "train")
        require(world.scene["seed"] == seed == rec["seed"] and rec["phase"] == ref["phase"]
                and len(rec["rows"]) == ref["rows"], "Wrong training source")
        if not rec["available"]:
            require(not rec["rows"], "Labels on unavailable landmark")
            continue
        tid = rec["target_id"]
        obs = observe(world, tid)
        grid = candidate_set(hungarian_assignment(world, tid), seed)
        require(canonical_json(load(folder/"candidates.json")) == canonical_json(grid), "Changed train grid")
        for row, (p, w) in zip(rec["rows"], grid, strict=True):
            require((tuple(row["pi"]), tuple(row["lambdas"])) == (p, w), "Unexpected training candidate")
            x, base = features(obs, p, w)
            examples.append(dict(seed=seed, pi=p, lambdas=w, x=x, base=base, J=row["J"], penalty=row["penalty"]))
    return examples


def ridge(examples):
    x = np.asarray([r["x"] for r in examples])
    y = np.asarray([r["J"] for r in examples])
    base = np.asarray([r["base"] for r in examples])
    require(x.shape == (len(y), len(FEATURES)) and len(y) > 0 and np.all(y >= 0.)
            and np.isfinite(y).all(), "Missing or invalid training rows")
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-10] = 1.
    z = (x-center)/scale
    residual = np.log1p(y)-np.log1p(base)
    bias = residual.mean()
    coef = np.linalg.solve(z.T@z + RIDGE*np.eye(z.shape[1]), z.T@(residual-bias))
    return dict(features=FEATURES, observed=OBSERVED, center=center, scale=scale,
                coef=coef, bias=bias, alpha=RIDGE, training_rows=len(examples),
                training_states=len({r["seed"] for r in examples}),
                penalized=sum(r["penalty"] > 0 for r in examples))


def predict(model, obs, grid):
    require(tuple(model["features"]) == FEATURES and tuple(model["observed"]) == OBSERVED,
            "Feature contract changed")
    x, base = zip(*(features(obs, p, w) for p, w in grid))
    z = (np.asarray(x)-model["center"])/model["scale"]
    values = np.maximum(0., np.expm1(np.log1p(base) + model["bias"] + z@model["coef"]))
    require(np.isfinite(values).all(), "Invalid predicted costs")
    return values


def fit(out, checkpoint):
    require(not (out/"model.json").exists(), "Refuse to overwrite frozen model")
    plan = load(out/"plan.json")
    expected = training_plan(checkpoint)
    require(canonical_json({k: plan[k] for k in expected}) == canonical_json(expected),
            "Training protocol or actor changed")
    examples = training_examples(out)
    model = ridge(examples)
    atomic_json(out/"features.json", examples)
    model.update(training_plan_sha256=file_sha256(out/"plan.json"), train_sha256=file_sha256(out/"train.json"),
                 features_sha256=file_sha256(out/"features.json"), actor_sha256=plan["checkpoint_sha256"],
                 script_sha256=file_sha256(__file__), inference="max(0, expm1(log1p(base)+bias+z@coef))")
    atomic_json(out/"model.json", model)
    print("Frozen train-only model", model["training_states"], model["training_rows"], flush=True)


def score_grid(grid, predicted, rows, reference):
    """All failed candidates remain in error, rank and regret calculations."""
    keys = [(tuple(r["pi"]), tuple(r["lambdas"])) for r in rows]
    require(len(set(keys)) == len(rows) == len(grid) and set(keys) == set(grid), "Incomplete physical grid")
    actual = dict(zip(keys, rows))
    measured = np.array([actual[k]["J"] for k in grid], float)
    predicted = np.asarray(predicted, dtype=float)
    require(predicted.shape == measured.shape and np.isfinite(predicted).all()
            and np.isfinite(measured).all(), "Invalid costs")
    flat = np.ptp(measured) == 0.
    ties = np.ptp(predicted) == 0.
    correlation = None if flat or ties else float(spearmanr(measured, predicted).statistic)
    anchor = grid.index(reference)
    chosen = min(range(len(grid)), key=lambda i: (predicted[i], i != anchor, grid[i]))
    best = float(min(measured))

    def choice(i):
        row = actual[grid[i]]
        return dict(pi=grid[i][0], lambdas=grid[i][1], predicted=predicted[i], J=measured[i],
                    regret=measured[i]-best, rank=1+int(sum(measured < measured[i])),
                    penalty=row["penalty"], feasible=row["feasible"], reason=row["reason"])

    return dict(candidates=len(grid), mae=np.abs(measured-predicted).mean(),
                spearman=correlation, flat_true=bool(flat), flat_predicted=bool(ties),
                penalized=sum(r["penalty"] > 0 for r in rows), grid_min_J=best,
                reference=choice(anchor), selected=choice(chosen), gain=measured[anchor]-measured[chosen])


def summarize(records):
    valid = [r for r in records if r["available"]]
    corr = [r["spearman"] for r in valid if r["spearman"] is not None]
    summary = dict(attempts=len(records), available=len(valid), candidates=sum(r["candidates"] for r in valid),
                   flat_true=sum(r["flat_true"] for r in valid), flat_predicted=sum(r["flat_predicted"] for r in valid),
                   penalized=sum(r["penalized"] for r in valid), defined_spearman=len(corr),
                   mean_spearman=float(np.mean(corr)) if corr else None,
                   mean_mae=float(np.mean([r["mae"] for r in valid])) if valid else None,
                   better=sum(r["gain"] > 0 for r in valid), worse=sum(r["gain"] < 0 for r in valid),
                   tied=sum(r["gain"] == 0 for r in valid))
    for method in ("selected", "reference"):
        summary[method] = dict(mean_regret=float(np.mean([r[method]["regret"] for r in valid])) if valid else None,
                               penalized=sum(r[method]["penalty"] > 0 for r in valid))
    return summary


def evaluate(out, grid):
    from env.scenarios import benchmark_scenes
    from scripts.diagnose_thesis import DEV

    model = load(out/"model.json")
    require(model["training_plan_sha256"] == file_sha256(out/"plan.json")
            and model["train_sha256"] == file_sha256(out/"train.json")
            and model["features_sha256"] == file_sha256(out/"features.json"), "Frozen train inputs changed")
    require(not (out/"summary.json").exists(), "Refuse to overwrite completed evaluation")
    model_hash = file_sha256(out/"model.json")
    plan = load(grid/"plan.json")
    require(plan["actor"] == "course-sac" and plan["checkpoint_sha256"] == model["actor_sha256"]
            and plan["integrator"] == "midpoint" and plan["role_frame"] == COURSE_FRAME
            and plan["horizon_s"] == HORIZON, "Grid physics or actor mismatch")
    expected = []
    for group, n, phases in (("3_1", 6, ["approach", "mid_hold"]), ("6_3", 3, ["nearby"])):
        for entry, scene in list(benchmark_scenes(DEV, [group]))[:n]:
            expected.append(dict(id=scene["id"], sha256=entry["sha256"], phases=phases))
    require(plan["sources"] == expected, "Unexpected dev sources")
    jobs = [(s["id"], phase) for s in expected for phase in s["phases"]]
    records = load(grid/"records.json")
    require([(r["scene"], r["phase"]) for r in records] == jobs and len(jobs) == 15
            and load(grid/"summary.json")["all"]["attempts"] == len(jobs), "Incomplete dev attempts")
    # Generate all predictions from snapshots before opening the future files.
    predictions = []
    for rec in records:
        key = rec["key"]
        require(key == rec["scene"]+"-"+rec["phase"], "Unknown snapshot key")
        world = restore(grid/"snapshots"/(key+".json"), rec, "dev")
        require(world.scene["seed"] not in SEEDS, "Train/dev source overlap")
        prediction = dict(key=key, state_hash=rec["state_hash"], phase=rec["phase"], available=rec["available"])
        if not rec["available"]:
            prediction["unavailable_reason"] = rec["unavailable_reason"]
        else:
            tid = rec["target_id"]
            prediction["reference"] = (tuple(hungarian_assignment(world, tid)), REFERENCE)
            prediction["predicted"] = predict(model, observe(world, tid), GRID)
        predictions.append(prediction)
    atomic_json(out/"predictions.json", dict(model_sha256=model_hash, configurations=GRID, rows=predictions))
    report = []
    for rec, prediction in zip(records, predictions, strict=True):
        row = dict(prediction)
        if row["available"]:
            path = grid/"futures"/(row["key"]+".json")
            require(file_sha256(path) == rec["raw_sha256"], "Future hash mismatch")
            raw = load(path)
            require(rec["repeat_exact"] and raw["state_hash"] == row["state_hash"], "Grid did not reproduce")
            row.update(score_grid(GRID, row.pop("predicted"), raw["candidates"], row.pop("reference")))
        report.append(row)
    require(model_hash == file_sha256(out/"model.json"), "Model changed during evaluation")
    phases = {phase: summarize([r for r in report if r["phase"] == phase])
              for phase in ("approach", "mid_hold", "nearby")}
    result = dict(diagnostic_only=True, horizon_s=HORIZON, model_sha256=model_hash,
                  predictions_sha256=file_sha256(out/"predictions.json"),
                  dev_plan_sha256=file_sha256(grid/"plan.json"), dev_records_sha256=file_sha256(grid/"records.json"),
                  all=summarize(report), phases=phases, records=report)
    atomic_json(out/"summary.json", result)
    print("Development", result["all"], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--grid", type=Path)
    parser.add_argument("--stage", choices=("collect", "fit", "evaluate", "all"), default="all")
    args = parser.parse_args()
    if args.stage != "evaluate" and not args.checkpoint:
        parser.error("--checkpoint required for training")
    if args.stage in ("all", "evaluate") and not args.grid:
        parser.error("--grid required for evaluation")
    if args.stage in ("collect", "all"):
        collect(args.out, args.checkpoint)
    if args.stage in ("fit", "all"):
        fit(args.out, args.checkpoint)
    if args.stage in ("evaluate", "all"):
        evaluate(args.out, args.grid)


if __name__ == "__main__":
    main()
