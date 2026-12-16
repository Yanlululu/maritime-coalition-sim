"""Resumeable full-physics evaluation of immutable Multi-USV scenes."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from data.records import (TERMINAL_REASONS, atomic_json, atomic_npz, canonical_json,
                          file_sha256, implementation_fingerprint, json_value)
from env.scenarios import benchmark_scenes


ROOT = Path(__file__).resolve().parent
SINGLE_METHODS = ("Boids", "SAC", "ARBoids", "ArrivalCost+Fusion")
MULTI_METHODS = ("NearestDistance", "Fixed3Parallel", "NoReinforcement", "GenericALNS")
_CONTROLLERS = {}


def _worker_init():
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


class _TimedController:
    def __init__(self, controller, decision_only=False):
        self.controller = controller
        self.execution_policy = controller.execution_policy
        self.decision_only = bool(decision_only)
        self.latencies = []
        self.fusion_weights = []
        self.fusion_weight_frames = []
        self.fusion_active_frames = []
        self.idle_override_frames = []
        self.policy_action_frames = []
        self.coalition_history = []

    def act(self, world):
        started = perf_counter()
        details = self.controller.action_details(world)
        active = np.asarray(world.assignments) >= 0
        result = np.asarray(details['action']).copy()
        policy_action = np.asarray(details['policy_action']).copy()
        if self.decision_only:
            # An explicitly labelled endpoint ablation changes only the
            # assigned policy; common IDLE navigation is identical for all.
            result[active] = details['decision'][active]
            policy_action[active] = details['decision'][active]
        self.idle_override_frames.append(np.asarray(details['idle_override'], dtype=bool).copy())
        self.policy_action_frames.append(policy_action)
        weights = np.ones_like(details['theta']) if self.decision_only else details['theta']
        weights = np.asarray(weights).ravel()
        self.fusion_weight_frames.append(weights.copy())
        self.fusion_active_frames.append((np.asarray(world.assignments) >= 0).copy())
        self.fusion_weights.extend(weights[np.asarray(world.assignments) >= 0].tolist())
        self.coalition_history.append((float(world.time), [len(ids) for ids in world._crews if len(ids)]))
        self.latencies.append(perf_counter() - started)
        return result


def _finite_time(value):
    value = float(value)
    return value if math.isfinite(value) else None


def _target_started(world, j):
    if hasattr(world, "started_at"):
        value = float(world.started_at[j])
        return value if math.isfinite(value) else 0.0
    targets = getattr(world, "targets", None)
    if targets is None:
        return 0.0
    target = targets[j]
    value = target.get("started_at") if isinstance(target, dict) else getattr(target, "started_at", None)
    return 0.0 if value is None else float(value)


def _frame(world):
    assignment = np.asarray(world.assignments, dtype=int)
    counts = np.bincount(assignment[assignment >= 0], minlength=world.n_targets)
    if np.any((counts > 0) & ((counts < 3) | (counts > 6))):
        raise RuntimeError("a physical frame contains an invalid coalition")
    for key in ("state", "target_pos", "target_vel", "hold", "gaps"):
        if not np.isfinite(getattr(world, key)).all():
            raise FloatingPointError(f"nonfinite physical frame: {key}")
    valid_counts = getattr(world, "valid_counts", getattr(world, "counts", None))
    return {"time": float(world.time), "state": np.asarray(world.state).copy(),
            "target_pos": np.asarray(world.target_pos).copy(), "target_vel": np.asarray(world.target_vel).copy(),
            "target_heading": np.asarray(world.target_heading).copy(), "assignments": assignment.copy(),
            "hold": np.asarray(world.hold).copy(), "gaps": np.asarray(world.gaps).copy(),
            "hold_reset_counts": np.asarray(world.hold_resets).copy(),
            "valid_counts": np.asarray(valid_counts).copy(), "confirmed": np.asarray(world.confirmed).copy(),
            "raw_action": np.asarray(world.last_raw_action).copy(), "applied_action": np.asarray(world.last_action).copy(),
            "thrust": np.asarray(world.last_thrust).copy(), "status": np.asarray(world.status).copy(),
            "status_since": np.asarray(world.status_since).copy(), "release_time": np.asarray(world.release_time).copy()}


def _terminal_evidence(world):
    """Copy World-owned physical evidence; never infer it from control frames."""
    return {"terminal_collision": json_value(copy.deepcopy(world.last_collision)),
            "hold_reset_counts": json_value(np.asarray(world.hold_resets).copy())}


def _run_episode(job):
    from env.world import World
    from control.controller import FusionController
    from scheduling.execution import ensure_fleet_execution_controller
    from scheduling import Fixed3Parallel, GenericALNS, NearestDistance, NoReinforcement, run_mission

    out = Path(job["out"])
    marker = out / job["record_path"]
    if marker.exists():
        record = json.loads(marker.read_text(encoding="utf-8"))
        if record.get("run_fingerprint") != job["fingerprint"]:
            raise ValueError(f"existing episode belongs to a different evaluation: {marker}")
        if not (out / record["trajectory"]).is_file() or not (out / record["events"]).is_file():
            raise FileNotFoundError(f"completed episode is missing its evidence files: {marker}")
        return record
    control_baseline = job["method"] if job["mode"] == "single" else job["controller_baseline"]
    endpoint = job.get("controller_role") == "shared_actor_lambda_one_ablation"
    construction_baseline = "ARBoids" if endpoint else control_baseline
    key = (job["checkpoint"], construction_baseline, job["trained_seed"], job["device"])
    if key not in _CONTROLLERS:
        controller = ensure_fleet_execution_controller(FusionController(
            checkpoint=job["checkpoint"], baseline=construction_baseline,
            device=job["device"], seed=job["trained_seed"]))
        _CONTROLLERS[key] = (controller, copy.deepcopy(controller.save_state()))
    controller, initial_controller_state = _CONTROLLERS[key]
    controller.restore_state(copy.deepcopy(initial_controller_state))
    timed = _TimedController(controller, decision_only=endpoint)
    world = World(copy.deepcopy(job["scene"]))
    frames = [_frame(world)]
    events = []
    wall_start = perf_counter()
    if job["mode"] == "single":
        events.append({"kind": "initial", "time": float(world.time), "assignments": world.assignments.tolist()})
        previous_confirmed = np.asarray(world.confirmed).copy()
        while not world.done:
            before = float(world.time)
            world.step(timed.act(world))
            if world.time <= before and not world.done:
                raise RuntimeError("world.step did not advance physical time")
            frames.append(_frame(world))
            for j in np.flatnonzero(np.asarray(world.confirmed) & ~previous_confirmed):
                events.append({"kind": "task_completed", "time": float(world.time), "target_id": int(j)})
            previous_confirmed = np.asarray(world.confirmed).copy()
        mission = {"constraint_violations": [], "schedule_latencies": [], "schedule_calls": 0}
    else:
        cls = {"NearestDistance": NearestDistance, "Fixed3Parallel": Fixed3Parallel,
               "NoReinforcement": NoReinforcement, "GenericALNS": GenericALNS}[job["method"]]
        scheduler_kwargs = {}
        if job.get("efficacy_calibration"):
            from scheduling import CalibratedEfficacyEstimator
            scheduler_kwargs["estimator"] = CalibratedEfficacyEstimator.from_json(job["efficacy_calibration"])
        scheduler = cls(seed=job["trained_seed"], iterations=job["alns_iterations"], **scheduler_kwargs) if cls is GenericALNS else cls(**scheduler_kwargs)
        result = run_mission(world, timed, scheduler, event_callback=events.append,
                             step_callback=lambda *_: frames.append(_frame(world)), raise_on_violation=True)
        mission = result.to_dict()
    wall_seconds = perf_counter() - wall_start
    reason = str(world.reason)
    if reason not in TERMINAL_REASONS:
        raise ValueError(f"noncanonical terminal reason: {reason}")
    if mission["constraint_violations"]:
        raise RuntimeError("evaluation produced scheduling constraint violations")
    confirmed = np.asarray(world.confirmed, dtype=bool)
    completed = np.asarray(world.completion_times, dtype=float)
    confirmation_records = []
    for j in np.flatnonzero(confirmed):
        started = _target_started(world, int(j))
        when = float(completed[j])
        required = float(world.T_hold)
        if not math.isfinite(when) or when <= required or when - started < required - 1e-7:
            raise AssertionError("confirmation is not later than the required physical holding duration")
        confirmation_records.append({"target_id": int(j), "started_at": started,
                                     "actual_completion_time": when, "hold_required": required})
    if (reason == "safe_success") != bool(confirmed.all()):
        raise AssertionError("safe_success and all-target physical confirmation disagree")
    stem = Path(job["record_path"]).with_suffix("")
    trajectory = str(stem) + ".npz"
    events_path = str(stem) + ".events.jsonl"
    arrays = {key: np.asarray([frame[key] for frame in frames]) for key in frames[0]}
    terminal_evidence = _terminal_evidence(world)
    atomic_npz(out / trajectory, **arrays, completion_times=completed,
               terminal_collision=np.asarray(canonical_json(terminal_evidence["terminal_collision"]).decode("utf-8").strip()),
               fusion_weights=np.asarray(timed.fusion_weight_frames), fusion_active=np.asarray(timed.fusion_active_frames),
               idle_override=np.asarray(timed.idle_override_frames), policy_action=np.asarray(timed.policy_action_frames),
               r_min=world.r_min, r_max=world.r_max, r_safe=world.r_safe,
               phi_gap_max=world.phi_gap_max, T_hold=world.T_hold)
    event_file = out / events_path
    temporary = event_file.with_name(event_file.name + f".{os.getpid()}.tmp")
    temporary.write_bytes(b"".join(canonical_json(event) for event in events))
    os.replace(temporary, event_file)
    latencies = np.asarray(timed.latencies)
    reinforced = [event for event in events if event["kind"] == "task_reinforced"]
    weight_frames = np.asarray(timed.fusion_weight_frames, dtype=np.float64)
    active_frames = np.asarray(timed.fusion_active_frames, dtype=bool)
    temporal_std = [float(weight_frames[active_frames[:, i], i].std())
                    for i in range(world.n_usv) if int(active_frames[:, i].sum()) >= 2]
    sizes = {str(m): 0.0 for m in range(3, 7)}
    for k, (start, counts) in enumerate(timed.coalition_history):
        end = timed.coalition_history[k + 1][0] if k + 1 < len(timed.coalition_history) else float(world.time)
        for count in counts:
            sizes[str(count)] += end - start
    size_total = sum(sizes.values())
    operator_history = [row for event in events if event["kind"] == "schedule"
                        for row in event["decision"].get("metadata", {}).get("alns_operator_history", [])]
    record = {"schema": "usv-foundation-evaluation-v1", "foundation_version": "v1.2-foundation", "complete": True,
              "run_fingerprint": job["fingerprint"], "scene_id": job["scene"]["id"],
              "scene_sha256": job["scene_sha256"], "scene_seed": job["scene"]["seed"],
              "difficulty": job["scene"]["design"]["difficulty"], "group": job["group"],
              "geometry": job["scene"]["design"]["geometry"],
              "target_difficulties": [spec.get("difficulty", job["scene"]["design"]["difficulty"]) for spec in job["scene"]["targets"]],
              "mode": job["mode"], "method": job["method"], "controller_baseline": control_baseline,
              "controller_role": job.get("controller_role", ("untrained_deterministic" if control_baseline == "Boids" else
                                  "shared_actor_lambda_one_ablation" if control_baseline == "SAC" else
                                  "arrival_cost_matching_with_fusion" if control_baseline == "ArrivalCost+Fusion" else
                                  "trained_adaptive_fusion")),
              "trained_seed": job["trained_seed"], "checkpoint_sha256": job["checkpoint_sha256"],
              "reason": reason, "safe_success": reason == "safe_success",
              **terminal_evidence,
              "elapsed_s": float(world.time), "makespan_s": float(world.time) if reason == "safe_success" else None,
              "confirmed_count": int(confirmed.sum()), "n_targets": int(world.n_targets), "n_usv": int(world.n_usv),
              "completion_times": [_finite_time(t) for t in completed], "confirmation_checks": confirmation_records,
              "physics_steps": int(world.physics_steps), "control_calls": len(latencies),
              "execution_policy": timed.execution_policy,
              "idle_override_vessel_steps": int(np.asarray(timed.idle_override_frames).sum()),
              "inference_mean_ms": float(latencies.mean() * 1000) if len(latencies) else 0.0,
              "inference_median_ms": float(np.median(latencies) * 1000) if len(latencies) else 0.0,
              "inference_p95_ms": float(np.quantile(latencies, 0.95) * 1000) if len(latencies) else 0.0,
              "schedule_calls": int(mission["schedule_calls"]),
              "schedule_latency_mean_ms": float(np.mean(mission["schedule_latencies"]) * 1000) if mission["schedule_latencies"] else None,
              "constraint_violations": 0, "wall_seconds": wall_seconds,
              "fusion_weight_mean": float(np.mean(timed.fusion_weights)) if timed.fusion_weights else None,
              "fusion_weight_max": float(np.max(timed.fusion_weights)) if timed.fusion_weights else None,
              "fusion_weight_min": float(np.min(timed.fusion_weights)) if timed.fusion_weights else None,
              "fusion_weight_std": float(np.std(timed.fusion_weights)) if timed.fusion_weights else None,
              "fusion_weight_samples": len(timed.fusion_weights),
              "fusion_weight_scope": "assigned_vessels_only",
              "fusion_weight_temporal_std_mean": float(np.mean(temporal_std)) if temporal_std else None,
              "fusion_weight_temporal_std_by_member": temporal_std,
              "reinforcement_count": len(reinforced),
              "reinforced_member_count": sum(len(event["members"]) for event in reinforced),
              "wait_for_crew_count": sum(event["kind"] == "wait_for_crew_finished" and event.get("actual_wait") is True for event in events),
              "wait_for_crew_started_count": sum(event["kind"] == "wait_for_crew_started" for event in events),
              "wait_for_crew_finished_count": sum(event["kind"] == "wait_for_crew_finished" for event in events),
              "wait_for_crew_seconds": sum(float(event["duration_s"]) for event in events if event["kind"] == "wait_for_crew_finished" and event.get("actual_wait") is True),
              "coalition_size_seconds": sizes,
              "mean_active_coalition_size": sum(int(m) * duration for m, duration in sizes.items()) / size_total if size_total else None,
              "alns_operator_iterations": len(operator_history),
              "alns_destroy_counts": {name: sum(row["destroy"] == name for row in operator_history) for name in sorted({r["destroy"] for r in operator_history})},
              "alns_repair_counts": {name: sum(row["repair"] == name for row in operator_history) for name in sorted({r["repair"] for r in operator_history})},
              "safety_interventions": int(world.safety_filter.interventions),
              "safety_filter_calls": int(world.safety_filter.calls),
              "safety_rejections": int(world.safety_filter.rejections),
              "safety_prediction_calls": int(world.safety_filter.prediction_calls),
              "safety_predicted_candidates": int(world.safety_filter.predicted_candidates),
              "safety_risk_activations": int(world.safety_filter.risk_activations),
              "safety_infeasible_predictions": int(world.safety_filter.infeasible_predictions),
              "minimum_separation": float(world.minimum_separation),
              "effective_world_config": copy.deepcopy(world.config),
              "trajectory": trajectory, "events": events_path}
    atomic_json(marker, record)  # the completion marker is committed last
    return record


def _stats(values):
    values = [float(x) for x in values if x is not None]
    if not values:
        return {"mean": None, "median": None, "std": None}
    return {"mean": float(np.mean(values)), "median": float(np.median(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0}


def summarize(records):
    by_seed = defaultdict(list)
    for record in records:
        by_seed[record["mode"], record["group"], record["method"], record["trained_seed"]].append(record)
    per_seed = []
    for (mode, group, method, seed), rows in sorted(by_seed.items()):
        counts = {reason: sum(r["reason"] == reason for r in rows) for reason in TERMINAL_REASONS}
        if sum(counts.values()) != len(rows):
            raise AssertionError("terminal categories do not partition the evaluation")
        success_times = _stats(r["makespan_s"] for r in rows)
        per_seed.append({"mode": mode, "group": group, "method": method, "trained_seed": seed,
                         "episodes": len(rows), **counts,
                         "safe_completion_rate": counts["safe_success"] / len(rows),
                         "collision_rate": sum(counts[k] for k in TERMINAL_REASONS if k.endswith("collision")) / len(rows),
                         **{f"success_time_{k}_s": v for k, v in success_times.items()},
                         "mean_stop_time_s": float(np.mean([r["elapsed_s"] for r in rows])),
                         "inference_mean_ms": float(np.mean([r["inference_mean_ms"] for r in rows])),
                         "constraint_violations": sum(r["constraint_violations"] for r in rows)})
    groups = defaultdict(list)
    for row in per_seed:
        groups[row["mode"], row["group"], row["method"]].append(row)
    combined = []
    for (mode, group, method), rows in sorted(groups.items()):
        output = {"mode": mode, "group": group, "method": method, "seed_count": len(rows),
                  "episodes": sum(r["episodes"] for r in rows),
                  "constraint_violations": sum(r["constraint_violations"] for r in rows)}
        for key in ("safe_completion_rate", "collision_rate", "success_time_mean_s", "success_time_median_s", "inference_mean_ms"):
            values = _stats(r[key] for r in rows)
            output[key + "_across_seeds_mean"] = values["mean"]
            output[key + "_across_seeds_std"] = values["std"]
        # Pooled successful-episode distribution is separate from seed variability.
        matching = [r for r in records if (r["mode"], r["group"], r["method"]) == (mode, group, method)]
        output.update({"pooled_success_time_" + k + "_s": v for k, v in _stats(r["makespan_s"] for r in matching).items()})
        combined.append(output)
    return per_seed, combined


def _write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("single", "multi"))
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/benchmarks_v12/eval")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", action="append", default=[], metavar="[METHOD:]SEED=PATH",
                        help="shared fusion checkpoint or method override, e.g. SAC:17=weights/sac17.pt")
    parser.add_argument("--trained-seeds", type=int, nargs="+")
    parser.add_argument("--scene-seeds", type=int, nargs="+")
    parser.add_argument("--groups", nargs="+")
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--controller-baseline", default="ARBoids", choices=SINGLE_METHODS)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--allow-partial", action="store_true", help="Explicitly label a diagnostic subset, not the frozen benchmark result")
    parser.add_argument("--sac-endpoint-ablation", action="store_true",
                        help="Explicitly evaluate fusion-trained Decision at lambda=1 instead of independently trained SAC")
    parser.add_argument("--alns-iterations", type=int, default=16)
    parser.add_argument("--efficacy-calibration", action="append", default=[], metavar="[SEED=]PATH",
                        help="Shared or per-seed dev-only measured calibration artifact; planning never advances the clock")
    args = parser.parse_args()
    allowed = SINGLE_METHODS if args.mode == "single" else MULTI_METHODS
    methods = args.methods or list(allowed)
    if any(m not in allowed for m in methods):
        parser.error(f"methods must be selected from {allowed}")
    if args.workers < 1 or (args.device.startswith("cuda") and args.workers != 1):
        parser.error("workers must be positive; CUDA evaluation uses one worker")
    checkpoints = {}
    for item in args.checkpoint:
        tag, separator, path = item.partition("=")
        if not separator:
            parser.error("use --checkpoint [METHOD:]TRAINED_SEED=PATH")
        method, colon, seed = tag.rpartition(":")
        if not colon:
            method, seed = "*", tag
        if method not in (*SINGLE_METHODS, "*"):
            parser.error("checkpoint method must be a lower-controller baseline")
        key = (method, int(seed))
        if key in checkpoints:
            parser.error(f"duplicate checkpoint declaration for {tag}")
        checkpoints[key] = str(Path(path).resolve())
    seeds = args.trained_seeds or sorted({key[1] for key in checkpoints}) or [0]
    learned = any(m != "Boids" for m in methods) if args.mode == "single" else args.controller_baseline != "Boids"
    needed_baselines = [m for m in methods if m != "Boids"] if args.mode == "single" else ([args.controller_baseline] if learned else [])
    resolved = {}
    for baseline in needed_baselines:
        for seed in seeds:
            path = checkpoints.get((baseline, seed), checkpoints.get(("*", seed)))
            if path is None:
                parser.error(f"missing trained checkpoint for {baseline}, seed {seed}")
            resolved[baseline, seed] = path
    default_groups = ["3_1", "4_1", "5_1", "6_1"] if args.mode == "single" else ["6_3", "9_4"]
    groups = args.groups or default_groups
    partial = bool(args.limit or args.scene_seeds or set(methods) != set(allowed) or set(groups) != set(default_groups)
                   or (learned and len(seeds) < 3))
    if partial and not args.allow_partial:
        parser.error("a reduced scene/method/seed set requires --allow-partial")
    info, method_info, loaded_info = {}, {}, {}
    if learned:
        from control.sac import read_checkpoint
        for baseline in needed_baselines:
            method_info[baseline] = {}
            for seed in seeds:
                path = resolved[baseline, seed]
                if path not in loaded_info:
                    checkpoint = read_checkpoint(path)
                    config = checkpoint.get("config", {})
                    loaded_info[path] = {"path": path, "sha256": file_sha256(path),
                                         "checkpoint_kind": checkpoint.get("checkpoint_kind", "legacy_unspecified"),
                                         "checkpoint_format": checkpoint["format"],
                                         "policy_distribution": checkpoint.get("training", {}).get("policy_distribution"),
                                         "saved_seed": config.get("seed"), "training_baseline": config.get("baseline", "ARBoids"),
                                         "sac_updates": int(checkpoint.get("training", {}).get("updates", 0))}
                    del checkpoint
                metadata = copy.deepcopy(loaded_info[path])
                if metadata["saved_seed"] is not None and int(metadata["saved_seed"]) != seed:
                    parser.error(f"checkpoint seed {metadata['saved_seed']} does not match declared seed {seed}")
                if metadata["sac_updates"] < 1:
                    parser.error("learned evaluation requires at least one saved real SAC update")
                metadata["method_specific_override"] = (baseline, seed) in checkpoints
                if baseline == "SAC" and metadata["training_baseline"] != "SAC" and not args.sac_endpoint_ablation:
                    parser.error("SAC requires independently trained weights: use --checkpoint SAC:SEED=PATH; an endpoint ablation requires --sac-endpoint-ablation")
                method_info[baseline][seed] = metadata
                info.setdefault(seed, metadata)
            if len({row["sha256"] for row in method_info[baseline].values()}) != len(seeds):
                parser.error(f"{baseline}: different trained seeds cannot reuse identical checkpoint files")
    declared_calibrations = {}
    for value in args.efficacy_calibration:
        tag, separator, path = value.partition("=")
        key = int(tag) if separator else "*"
        path = path if separator else tag
        if key in declared_calibrations:
            parser.error(f"duplicate efficacy calibration for {key}")
        declared_calibrations[key] = str(Path(path).resolve())
    calibration_info = {}
    for seed in seeds:
        path = declared_calibrations.get(seed, declared_calibrations.get("*"))
        if path is None:
            continue
        document = json.loads(Path(path).read_text(encoding="utf-8"))
        provenance = document.get("provenance", {})
        if document.get("schema") != "usv-planning-efficacy-calibration-v1" or not set(provenance.get("splits", [])) <= {"dev", "development", "validation"} or not provenance.get("splits"):
            parser.error("efficacy calibration requires the dev-only provenance contract")
        bins = document.get("parameters", {}).get("bins", {})
        required_bins = {f"{m}:{tier}" for m in range(3, 7) for tier in ("low", "medium", "high")}
        if document.get("artifact_version") != 2 or document.get("method") != "size_motion_beta_shrinkage" or set(bins) != required_bins or any(cell.get("n", 0) < 1 for cell in bins.values()):
            parser.error("v1.2 needs measured size-by-maneuver calibration in all 12 cells; legacy global Platt is not sufficient")
        controller_hash = method_info.get(args.controller_baseline, {}).get(seed, {}).get("sha256")
        if args.mode == "multi" and learned and controller_hash not in provenance.get("checkpoint_sha256", []):
            parser.error(f"seed {seed}: controller was not represented in the supplied development calibration")
        calibration_info[seed] = {"path": path, "sha256": file_sha256(path), "provenance": provenance,
                                  "prediction_horizon_s": document["prediction_horizon_s"],
                                  "artifact_version": document["artifact_version"], "method": document["method"],
                                  "cell_sample_counts": {key: int(cell["n"]) for key, cell in bins.items()}}
    scenes = list(benchmark_scenes(args.dataset, groups))
    if args.scene_seeds:
        scenes = [(entry, scene) for entry, scene in scenes if scene["seed"] in args.scene_seeds]
    if args.limit:
        retained = defaultdict(int)
        limited = []
        for entry, scene in scenes:
            group = f"{scene['n_usv']}_{scene['n_targets']}"
            if retained[group] < args.limit:
                limited.append((entry, scene))
                retained[group] += 1
        scenes = limited
    if not scenes:
        parser.error("no scenes were selected")
    args.out.mkdir(parents=True, exist_ok=True)
    from scheduling.execution import EXECUTION_POLICY_VERSION
    identity = {"mode": args.mode, "methods": methods, "trained_seeds": seeds,
                "execution_policy": EXECUTION_POLICY_VERSION,
                "checkpoints": info, "method_checkpoints": method_info,
                "dataset_manifest_sha256": file_sha256(args.dataset / "manifest.json"),
                "selected_scene_sha256": [entry["sha256"] for entry, _ in scenes],
                "controller_baseline": args.controller_baseline, "device": args.device,
                "sac_endpoint_ablation": args.sac_endpoint_ablation,
                "alns_iterations": args.alns_iterations, "partial": partial,
                "efficacy_calibrations": calibration_info,
                "implementation": implementation_fingerprint(ROOT)}
    fingerprint = hashlib.sha256(canonical_json(identity)).hexdigest()
    manifest_path = args.out / "evaluation_manifest.json"
    prior_manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    if prior_manifest and prior_manifest["fingerprint"] != fingerprint:
        raise FileExistsError("this output directory belongs to a different evaluation definition")
    started_at = prior_manifest.get("evaluation_started_at_utc") if prior_manifest else datetime.now(timezone.utc).isoformat()
    if prior_manifest and not started_at:
        raise ValueError("Legacy evaluation lacks immutable start-time provenance; use a new output directory")
    atomic_json(manifest_path, {"schema": "usv-evaluation-manifest-v1", "fingerprint": fingerprint,
                                "definition": identity, "workers": args.workers,
                                "evaluation_started_at_utc": started_at})
    jobs = []
    for seed in seeds:
        for method in methods:
            baseline = method if args.mode == "single" else args.controller_baseline
            needs_weight = baseline != "Boids"
            metadata = method_info.get(baseline, {}).get(seed, {})
            role = ("untrained_deterministic" if baseline == "Boids" else
                    "independently_trained_pure_sac" if baseline == "SAC" and metadata.get("training_baseline") == "SAC" else
                    "shared_actor_lambda_one_ablation" if baseline == "SAC" else
                    "arrival_cost_matching_with_fusion" if baseline == "ArrivalCost+Fusion" else "trained_adaptive_fusion")
            for entry, scene in scenes:
                group = f"{scene['n_usv']}_{scene['n_targets']}"
                filename = f"episodes/{group}/{method.replace('+', '_')}/seed-{seed}/{scene['id']}.json"
                jobs.append({"mode": args.mode, "method": method, "group": group, "scene": scene,
                             "scene_sha256": entry["sha256"], "trained_seed": seed,
                             "checkpoint": resolved.get((baseline, seed)) if needs_weight else None,
                             "checkpoint_sha256": metadata.get("sha256") if needs_weight else None,
                             "controller_role": role,
                             "controller_baseline": args.controller_baseline, "device": args.device,
                             "alns_iterations": args.alns_iterations, "fingerprint": fingerprint,
                             "efficacy_calibration": calibration_info.get(seed, {}).get("path"),
                             "out": str(args.out.resolve()), "record_path": filename})
    records = []
    if args.workers == 1:
        _worker_init()
        for job in jobs:
            records.append(_run_episode(job))
            print(json.dumps({"completed": len(records), "total": len(jobs), "reason": records[-1]["reason"]}), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as pool:
            futures = [pool.submit(_run_episode, job) for job in jobs]
            for future in as_completed(futures):
                records.append(future.result())
                print(json.dumps({"completed": len(records), "total": len(jobs), "reason": records[-1]["reason"]}), flush=True)
    records.sort(key=lambda r: (r["group"], r["method"], r["trained_seed"], r["scene_seed"]))
    per_seed, summary = summarize(records)
    flat = [{k: v for k, v in r.items() if not isinstance(v, (list, dict))} for r in records]
    _write_csv(args.out / "episodes.csv", flat)
    _write_csv(args.out / "per_seed.csv", per_seed)
    _write_csv(args.out / "summary.csv", summary)
    atomic_json(args.out / "summary.json", {"partial": partial, "episodes": len(records),
                                              "per_seed": per_seed, "summary": summary})
    print(json.dumps({"out": str(args.out), "episodes": len(records), "partial": partial}), flush=True)


if __name__ == "__main__":
    main()
