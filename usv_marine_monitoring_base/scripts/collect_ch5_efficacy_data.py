"""Measure future confirmation labels, including mid-task reinforcement.

Holding phases are reached by real controller steps. The collector never edits
positions, velocities, time or holding timers to manufacture a desired phase.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from data.collecting import collect_jobs, completed_sample, finish_sample, prepare_collection, save_snapshot
from data.records import atomic_json, atomic_npz, canonical_json, file_sha256, json_value, snapshot_hash, validate_efficacy_record
from data.quality import efficacy_information
from env.scenarios import benchmark_scenes, generate_scene

PRESSURE_DEADLINES = (30.0, 60.0, 120.0, 180.0)
PRESSURE_V2_SLOTS = (30.0, 30.0, 30.0, 60.0, 120.0, 180.0)


def pressure_collection_case(index, protocol="pressure-v1"):
    """Allocate known input strata before observing any outcome.

    Both versions have 192 distinct factor cells. V2 allocates 288 slots,
    repeating the 30 s boundary cells three times with independent train seeds.
    """
    if protocol not in {"pressure-v1", "pressure-v2"}:
        raise ValueError("unknown pressure protocol")
    slots = PRESSURE_DEADLINES if protocol == "pressure-v1" else PRESSURE_V2_SLOTS
    block_size = 48 * len(slots)
    final_count = 3 + index % 4
    value = index // 4
    tier = ("low", "medium", "high")[value % 3]
    value //= 3
    slot = value % len(slots)
    deadline = slots[slot]
    value //= len(slots)
    holding = bool(value % 2)
    arm = (value // 2) % 2
    reinforced = bool(arm and final_count > 3)
    base_count = max(3, final_count - 1 - (final_count % 2)) if reinforced else final_count
    return {"base_count": base_count, "final_count": final_count, "difficulty": tier,
            "planned_reinforcement": reinforced, "reinforcement_arm": arm,
            "stage": "holding" if holding else "early", "deadline_s": deadline,
            "hold_fraction_requested": (.5 if arm else .25) if holding else 0.0,
            "warmup_s": 5.0 if arm else 0.0, "holding_wait_cap_s": min(30.0, .5 * deadline),
            "source_index_within_tier": (index % (block_size // 2)) // 12 + 2 * len(slots) * (index // block_size),
            "allocation_slot": slot, "allocation_block_size": block_size,
            "allocation_slot_probability": 1. / block_size,
            "design_cell_probability": 1. / 192. if protocol == "pressure-v1" else 1. / 96. if deadline == 30. else 1. / 288.}


def pressure_protocol_definition(protocol="pressure-v1"):
    if protocol not in {"pressure-v1", "pressure-v2"}:
        raise ValueError("unknown pressure protocol")
    slots = PRESSURE_DEADLINES if protocol == "pressure-v1" else PRESSURE_V2_SLOTS
    return {"name": protocol, "absolute_deadlines_s": list(PRESSURE_DEADLINES),
            "deadline_allocation_slots_s": list(slots), "allocation_block_size": 48 * len(slots),
            "deadline_sampling_probabilities": {str(value): slots.count(value) / len(slots) for value in PRESSURE_DEADLINES},
            "future_horizon_s": 180.0, "early_times_s": [0.0, 5.0],
            "requested_early_fraction": .5, "requested_holding_fraction": .5,
            "holding_fractions": [.25, .5], "holding_wait_cap": "min(30 s, 0.5 * absolute_deadline)",
            "factors": ["final_coalition_size", "maneuver_tier", "absolute_deadline", "requested_stage", "reinforcement_arm"],
            "full_factorial_cells": 192, "planned_reinforcement_fraction_per_full_block": .375,
            "terminal_before_landmark": "retain unavailable marker and full observed warmup; never rewind to confirmation-minus-dt",
            "natural_distribution_calibration_eligible": False,
            "weight_interpretation": "design probabilities only; no natural-population importance weight is asserted"}


def pressure_sampling_audit(out, records, summary, planned_states, protocol="pressure-v1"):
    """Account for every completed attempt, including unavailable landmarks."""
    by_state = {record["state_id"]: record for record in records}
    factors = {name: {} for name in ("deadline_s", "stage", "final_count", "difficulty", "reinforcement_arm")}
    cells, unavailable = {}, []

    def bucket(container, key):
        return container.setdefault(str(key), {"attempts": 0, "labeled": 0, "safe_confirmation": 0,
                   "observed_task_failure": 0, "right_censored": 0, "actual_reinforcement": 0,
                   "actual_holding": 0, "unavailable": 0, "unavailable_terminal_outcomes": {}})

    for marker in summary["samples"]:
        details = marker["details"]
        design = details["sampling_design"]
        name = Path(marker["records"]).stem
        row = by_state.get(name)
        if (marker["status"] == "collected") != (row is not None) or marker["count"] != int(row is not None):
            raise ValueError("pressure attempt ledger and observed labels disagree")
        key = "|".join(str(design[field]) for field in factors)
        destinations = [bucket(cells, key), *(bucket(factors[field], design[field]) for field in factors)]
        for counts in destinations:
            counts["attempts"] += 1
            if row is None:
                counts["unavailable"] += 1
                reason = details["observed_terminal_reason"]
                counts["unavailable_terminal_outcomes"][reason] = counts["unavailable_terminal_outcomes"].get(reason, 0) + 1
            else:
                counts["labeled"] += 1
                counts["safe_confirmation"] += int(row["safe_target_confirmation"])
                counts["observed_task_failure"] += int(row["observed_task_failure"])
                counts["right_censored"] += int(row["right_censored"])
                counts["actual_reinforcement"] += int(row["midtask_reinforcement"])
                counts["actual_holding"] += int(row["hold_fraction"] > 0)
        if row is None:
            if file_sha256(Path(out) / details["trajectory"]) != details["trajectory_sha256"]:
                raise ValueError("unavailable landmark lost its real terminal trajectory")
            unavailable.append({"state_id": name, **details})
    path = Path(out) / "unavailable_landmarks.jsonl"
    temporary = path.with_suffix(".jsonl.tmp")
    temporary.write_bytes(b"".join(canonical_json(row) for row in unavailable))
    temporary.replace(path)
    return {"protocol_definition": pressure_protocol_definition(protocol), "planned_attempts": planned_states,
            "completed_attempts": len(summary["samples"]), "labeled_attempts": len(records),
            "unavailable_attempts": len(unavailable), "all_completed_attempts_accounted_for": len(records) + len(unavailable) == len(summary["samples"]),
            "all_requested_attempts_completed": len(summary["samples"]) == planned_states,
            "unavailable_ledger": path.name, "unavailable_ledger_sha256": file_sha256(path),
            "factor_order": list(factors), "factor_tables": factors, "full_design_cells": cells,
            "labeled_outcome_fractions_are_conditional_on_observable_landmark": True,
            "natural_population_risk_claim": False}


def collection_case(index, phase_count=4):
    """Cross m x requested hold phase x difficulty in blocks of 12*phase_count."""
    return {"base_count": 3 + index % 4, "phase_index": (index // 4) % phase_count,
            "difficulty": ("low", "medium", "high")[(index // (4 * phase_count)) % 3]}


def balanced_collection_case(index, phase_count=4):
    """Balance final coalition sizes before observing any outcomes.

    Half of eligible size-4/5/6 cases dispatch extra idle vessels only after
    physical warmup. This gives 37.5% planned mid-task reinforcement overall.
    No successful/failed rows are resampled to force a desired label fraction.
    """
    final_count = 3 + index % 4
    block = index // 4
    reinforced = bool(block % 2 and final_count > 3)
    base_count = max(3, final_count - 1 - (block // 2) % 2) if reinforced else final_count
    return {"base_count": base_count, "final_count": final_count,
            "phase_index": (block // 2) % phase_count,
            "difficulty": ("low", "medium", "high")[(block // (2 * phase_count)) % 3],
            "planned_reinforcement": reinforced}


def observation_features(world, target_id):
    """Variable-length inputs measured after dispatch and before future rollout.

    Relative positions/ground velocities use world XY axes; body velocities
    use each vessel's surge/sway/yaw-rate coordinates. The heading pair is
    [sin(boat_yaw-target_yaw), cos(boat_yaw-target_yaw)]. Engagement is read
    from the real post-dispatch status, not inferred from the addition list.
    """
    members = np.flatnonzero(world.assignments == target_id)
    ground_velocity = world.boat_velocities()
    member_features = []
    for i in members:
        delta = float(world.state[i, 2] - world.target_heading[target_id])
        status = str(world.status[i])
        member_features.append({
            "id": int(i), "relative_position": (world.state[i, :2] - world.target_pos[target_id]).tolist(),
            "relative_heading_sincos": [float(np.sin(delta)), float(np.cos(delta))],
            "body_velocity": world.state[i, 3:].tolist(),
            "relative_ground_velocity": (ground_velocity[i] - world.target_vel[target_id]).tolist(),
            "status": status, "effective": status == "ENGAGED",
            "in_reinforcement_approach": bool(world.reinforcing[i] and status == "APPROACHING"),
        })
    spec = world.target_specs[target_id]
    agility = float(world.config.get("L_agi", 1.0)) * float(spec.get("agility", 1.0))
    task_features = {
        "max_gap_rad": float(world.gaps[target_id]), "hold_s": float(world.hold[target_id]),
        "hold_required_s": float(world.T_hold),
        "remaining_deadline_s": max(0.0, float(spec["deadline"]) - float(world.time)),
        "remaining_episode_s": max(0.0, float(world.horizon) - float(world.time)),
        "target_velocity": world.target_vel[target_id].tolist(),
        "target_heading_sincos": [float(np.sin(world.target_heading[target_id])), float(np.cos(world.target_heading[target_id]))],
        "max_speed": float(spec["max_speed"]), "max_turn_rate": float(spec["max_turn_rate"]),
        "agility": agility, "mode": str(spec["mode"]), "members_count": len(members),
        "effective_count": int(world.valid_counts[target_id]),
        "r_min": float(world.r_min), "r_max": float(world.r_max),
        "phi_gap_max_rad": float(world.phi_gap_max), "rho_target": float(spec.get("rho_target", 25.0)),
        "reference_phase_rad": float(world.coalition_configs[target_id]["phase"]),
    }
    return member_features, task_features


def _physical_frame(world):
    return {"time": float(world.time), "state": world.state.copy(),
            "target_pos": world.target_pos.copy(), "target_vel": world.target_vel.copy(),
            "assignments": world.assignments.copy(), "status": world.status.copy(),
            "hold": world.hold.copy(), "gaps": world.gaps.copy(),
            "raw_action": world.last_raw_action.copy(), "applied_action": world.last_action.copy(),
            "thrust": world.last_thrust.copy()}


def _save_trajectory(path, frames):
    atomic_npz(path, **{key: np.asarray([frame[key] for frame in frames]) for key in frames[0]})


def _decision(world, target_id, new_members, reinforcement):
    from scheduling import ScheduleDecision
    active = {j for j in range(world.n_targets) if np.any(world.assignments == j)}
    if not reinforcement:
        active.add(target_id)
    pending = [j for j in range(world.n_targets) if not world.confirmed[j] and j not in active]
    # Pending coalitions are advisory; this future label executes only the
    # immediate candidate and preserves every physical vessel state.
    future = {j: np.argsort(np.linalg.norm(world.state[:, :2] - world.target_pos[j], axis=1))[:3].tolist()
              for j in pending}
    groups = [{"target_id": int(target_id), "members": list(map(int, new_members))}] if len(new_members) else []
    return ScheduleDecision(new_coalitions=[] if reinforcement else groups,
                            reinforcements=groups if reinforcement else [],
                            pending_order=pending, pending_coalitions=future,
                            metadata={"collector": "ch5_real_future", "not_an_execution_time_model": True})


def collect_state(job):
    from control.controller import FusionController
    from env.world import World

    out, name = Path(job["out"]), f"state-{job['index']:06d}"
    prior = completed_sample(out, name, job["fingerprint"])
    if prior:
        return prior
    protocol = job.get("sampling_protocol", "natural")
    if protocol not in {"natural", "pressure-v1", "pressure-v2"}:
        raise ValueError("unknown Ch5 sampling protocol")
    pressure = protocol.startswith("pressure-")
    if pressure and (job["horizon"] != 180.0 or not job.get("balanced", True)):
        raise ValueError("pressure protocols fix H=180 and one preassigned reinforcement arm per state")
    balanced = True if pressure else job.get("balanced", False)
    case = pressure_collection_case(job["index"], protocol) if pressure else (balanced_collection_case if balanced else collection_case)(job["index"], len(job["hold_phases"]))
    # A task-level experiment has one target and up to six vessels, with idle
    # members present as real dynamic obstacles. Unscheduled unrelated target
    # deadlines must not censor this task's physical outcome.
    scene = copy.deepcopy(job["source_scene"]) if job.get("source_scene") else generate_scene(
        6, 1, job["seed"], split=job.get("split", "train"), difficulty=case["difficulty"])
    if scene["split"] != job.get("split", "train") or scene["n_usv"] != 6 or scene["n_targets"] != 1:
        raise ValueError("Ch5 source scenario must belong to its declared split and have six vessels/one target")
    target_id = 0
    source_scene_sha256 = job.get("source_scene_sha256") or hashlib.sha256(canonical_json(scene)).hexdigest()
    sampling_design = None
    if pressure:
        if scene["design"]["difficulty"] != case["difficulty"]:
            raise ValueError("pressure source scene does not match its preregistered maneuver tier")
        source_deadline = float(scene["targets"][target_id]["deadline"])
        scene["targets"][target_id]["deadline"] = case["deadline_s"]
        sampling_design = {**case, "source_deadline_s": source_deadline,
                           "absolute_deadline_s": case["deadline_s"],
                           "stage_rule": "clock landmark" if case["stage"] == "early" else "first holding threshold or registered wait cap",
                           "natural_importance_weight": None}
    base_count = case["base_count"]
    order = np.argsort(np.linalg.norm(np.asarray(scene["usv_state"])[:, :2] - scene["target_pos"][0], axis=1))
    initial_members = order[:base_count]
    scene["initial_assignments"] = [-1] * 6
    for member in initial_members:
        scene["initial_assignments"][int(member)] = target_id
    world = World(scene)
    controller = FusionController(checkpoint=job["checkpoint"], baseline=job["baseline"],
                                  device="cpu", seed=job["seed"])
    phase = case["hold_fraction_requested"] if pressure else job["hold_phases"][case["phase_index"]]
    warmup_index = job["index"] // (4 * len(job["hold_phases"])) + job["index"] % 4
    warmup = job["warmup_times"][warmup_index % len(job["warmup_times"])]
    if case.get("planned_reinforcement"):
        warmup = max(float(world.dt_control), warmup)
    if pressure:
        warmup = max(case["warmup_s"], float(world.dt_control) if case["planned_reinforcement"] else 0.0)
    fallback_state, fallback_controller = world.save_state(), copy.deepcopy(controller.save_state())
    terminal_before_requested_phase = None
    warmup_frames = [_physical_frame(world)]
    warmup_cap = case["holding_wait_cap_s"] if pressure and phase > 0 else warmup if pressure else job["max_warmup"]
    # The pressure design stops online at a registered landmark/cap. No future
    # outcome is used to rewind an unavailable landmark to just before success.
    while not world.done and not world.confirmed[target_id]:
        reached = world.hold[target_id] / world.T_hold >= phase if phase > 0 else world.time >= warmup
        if pressure and case["planned_reinforcement"] and world.time < world.dt_control - 1e-9:
            reached = False
        if reached or world.time >= warmup_cap - 1e-9:
            break
        fallback_state, fallback_controller = world.save_state(), copy.deepcopy(controller.save_state())
        world.step(controller.act(world), max_dt=warmup_cap - world.time)
        warmup_frames.append(_physical_frame(world))
    if world.done or world.confirmed[target_id]:
        terminal_before_requested_phase = str(world.reason)
        if pressure:
            trajectory = "trajectories/" + name + "-unavailable-warmup.npz"
            _save_trajectory(out / trajectory, warmup_frames)
            details = {"sampling_protocol": protocol, "sampling_design": sampling_design,
                       "source_scene_sha256": source_scene_sha256,
                       "configured_scene_sha256": hashlib.sha256(canonical_json(scene)).hexdigest(),
                       "scene_id": scene["id"], "scene_seed": job["seed"], "split": job.get("split", "train"),
                       "status": "terminal_before_registered_landmark", "observed_terminal_reason": str(world.reason),
                       "observed_time_s": float(world.time), "observed_safe_confirmation": bool(world.confirmed[target_id] and not str(world.reason).endswith("collision")),
                       "observed_target_confirmation": bool(world.confirmed[target_id]),
                       "observed_hold_fraction": float(world.hold[target_id] / world.T_hold),
                       "observed_physics_steps": int(world.physics_steps),
                       "trajectory": trajectory, "trajectory_sha256": file_sha256(out / trajectory),
                       "checkpoint_sha256": job["checkpoint_sha256"], "rewound_to_preterminal": False}
            return finish_sample(out, name, job["fingerprint"], [], status="unavailable", details=details)
        world.restore_state(fallback_state)
        controller.restore_state(fallback_controller)
        warmup_frames.pop()
    snapshot = world.save_state()
    snapshot_identity = snapshot_hash(snapshot)
    controller_state = copy.deepcopy(controller.save_state())
    global_state = world.global_state()
    snapshot_file = "snapshots/" + name + ".json"
    save_snapshot(out / snapshot_file, scene, snapshot, global_state)
    warmup_trajectory = "trajectories/" + name + "-warmup.npz"
    _save_trajectory(out / warmup_trajectory, warmup_frames)
    before_members = np.flatnonzero(world.assignments == target_id)
    idle = np.flatnonzero(world.assignments < 0)
    idle = idle[np.argsort(np.linalg.norm(world.state[idle, :2] - world.target_pos[target_id], axis=1))]
    hold_fraction = float(world.hold[target_id] / world.T_hold)
    records = []
    for count in ([case["final_count"]] if balanced else range(len(before_members), 7)):
        added = idle[:count - len(before_members)].tolist()
        try:
            world.restore_state(copy.deepcopy(snapshot))
            controller.restore_state(copy.deepcopy(controller_state))
            before_hash = snapshot_hash(world.save_state())
            physical_before = world.state.copy()
            start = float(world.time)
            if added:
                world.apply_decision(_decision(world, target_id, added, reinforcement=True))
            if not np.array_equal(world.state, physical_before) or float(world.time) != start:
                raise AssertionError("reinforcement changed physical state or time")
            member_features, task_features = observation_features(world, target_id)
            planning_global_state = world.global_state()
            future_frames = [_physical_frame(world)]
            initial_steps = int(world.physics_steps)
            stop = min(start + job["horizon"], world.horizon)
            while not world.done and not world.confirmed[target_id] and world.time < stop - 1e-9:
                world.step(controller.act(world), max_dt=stop - world.time)
                future_frames.append(_physical_frame(world))
            confirmed = bool(world.confirmed[target_id])
            collision = str(world.reason).endswith("collision")
            elapsed = float(world.time - start)
            physics_steps = int(world.physics_steps) - initial_steps
            when = float(world.completion_times[target_id]) if confirmed else None
            if confirmed and not collision:
                label_status = "safe_confirmation"
            elif collision:
                label_status = "observed_collision"
            elif world.reason == "timeout" and world.time >= float(world.target_specs[target_id]["deadline"]) - 1e-8:
                label_status = "deadline_failure"
            elif world.reason == "timeout":
                label_status = "episode_horizon_censored"
            else:
                label_status = "label_horizon_censored"
            trajectory = "trajectories/" + name + f"-members-{count}.npz"
            _save_trajectory(out / trajectory, future_frames)
            record = {
                "schema": "usv-ch5-efficacy-v1", "run_fingerprint": job["fingerprint"],
                "state_id": name, "scene_id": scene["id"], "scene_seed": job["seed"], "split": job.get("split", "train"),
                "source_scene_sha256": source_scene_sha256,
                "configured_scene_sha256": hashlib.sha256(canonical_json(scene)).hexdigest(),
                "geometry": scene["design"]["geometry"], "label_scope": "deadline_stratified_task_with_real_idle_vessels" if pressure else "one_task_with_real_idle_vessels",
                "sampling_protocol": protocol, "sampling_design": sampling_design,
                "natural_distribution_calibration_eligible": not pressure,
                "actual_sampling_stage": "holding" if hold_fraction > 0 else "approaching",
                "planning_global_state": planning_global_state,
                "members": [member["id"] for member in member_features],
                "terminal_before_requested_phase": terminal_before_requested_phase,
                "snapshot": snapshot_file, "snapshot_time_s": start,
                "warmup_trajectory": warmup_trajectory, "trajectory": trajectory,
                "trajectory_sha256": file_sha256(out / trajectory),
                "warmup_trajectory_sha256": file_sha256(out / warmup_trajectory),
                "state_hash_before": before_hash, "checkpoint_sha256": job["checkpoint_sha256"],
                "baseline": job["baseline"], "target_id": int(target_id),
                "target_mode": scene["targets"][target_id]["mode"],
                "target_spec": copy.deepcopy(scene["targets"][target_id]),
                "feature_frame": "relative_world_xy_and_vessel_body_velocity",
                "member_features": member_features, "task_features": task_features,
                "difficulty": scene["design"]["difficulty"],
                "members_before": len(before_members), "members_after": count,
                "member_ids_before": before_members.tolist(), "added_member_ids": added,
                "midtask_reinforcement": bool(added and start > 0),
                "hold_phase_requested": phase, "hold_phase_reached": bool(hold_fraction >= phase),
                "hold_fraction": hold_fraction, "hold_required_s": float(world.T_hold),
                "future_horizon_s": job["horizon"], "future_elapsed_s": elapsed,
                "target_confirmed": confirmed, "safe_target_confirmation": bool(confirmed and not collision),
                "collision": collision, "future_reason": str(world.reason),
                "stopped_on": "target_confirmation" if confirmed else "terminal" if world.done else "label_horizon",
                "actual_confirmation_time_s": when,
                "remaining_confirmation_time_s": (when - start) if confirmed else None,
                "censored": not confirmed, "physics_steps": physics_steps,
                "label_status": label_status,
                "right_censored": label_status in {"episode_horizon_censored", "label_horizon_censored"},
                "observed_task_failure": label_status in {"observed_collision", "deadline_failure"},
                "final_state": world.state.copy(), "final_target_pos": world.target_pos.copy(),
            }
        finally:
            world.restore_state(copy.deepcopy(snapshot))
            controller.restore_state(copy.deepcopy(controller_state))
        record["state_hash_after"] = snapshot_hash(world.save_state())
        if record["state_hash_after"] != snapshot_identity:
            raise AssertionError("future label collection failed exact state restoration")
        validate_efficacy_record(record)
        records.append(json_value(record))
    return finish_sample(out, name, job["fingerprint"], records,
                         details={"hold_phase_requested": phase, "actual_hold_fraction": hold_fraction,
                                  "sampling_protocol": protocol, "sampling_design": sampling_design})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--baseline", choices=("ARBoids", "ArrivalCost+Fusion", "Boids"), default="ARBoids")
    parser.add_argument("--states", type=int, default=2_400)
    parser.add_argument("--split", choices=("train", "dev"), default="train")
    parser.add_argument("--sampling-protocol", choices=("natural", "pressure-v1", "pressure-v2"), default="natural",
                        help="Natural calibration protocol or preregistered Ch5-only deadline/landmark pressure design")
    parser.add_argument("--scenario-dataset", type=Path, help="Use fixed 6/1 initial states from a frozen dev manifest; eval is forbidden")
    parser.add_argument("--all-reinforcement-alternatives", action="store_true", help="Counterfactual alternatives instead of balanced final-size sampling")
    parser.add_argument("--seed-start", type=int, default=60_000)
    parser.add_argument("--horizon", type=float, default=120.0)
    parser.add_argument("--max-warmup", type=float, default=180.0)
    parser.add_argument("--hold-phases", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75])
    parser.add_argument("--warmup-times", type=float, nargs="+", default=[0.0, 10.0, 30.0, 60.0])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args()
    if args.baseline != "Boids" and args.checkpoint is None:
        parser.error("a learned efficacy collector requires an on-disk trained checkpoint")
    if args.states < 1 or args.horizon <= 0 or args.max_warmup < 0:
        parser.error("positive state count/horizon and nonnegative warmup are required")
    if args.sampling_protocol.startswith("pressure-") and (args.horizon != 180.0 or args.all_reinforcement_alternatives):
        parser.error("pressure protocols require --horizon 180 and their balanced, preassigned reinforcement arms")
    if any(not 0 <= phase < 1 for phase in args.hold_phases) or any(t < 0 for t in args.warmup_times):
        parser.error("hold phases must be in [0,1), warmup times nonnegative")
    if not 0 <= args.shard_index < args.shard_count:
        parser.error("require 0 <= shard-index < shard-count")
    source_scenes = []
    if args.scenario_dataset:
        if args.split != "dev":
            parser.error("a frozen calibration source requires --split dev")
        source_manifest = json.loads((args.scenario_dataset / "manifest.json").read_text(encoding="utf-8"))
        if source_manifest.get("split") != "dev":
            parser.error("calibration collection must never read the eval library")
        source_scenes = list(benchmark_scenes(args.scenario_dataset, ["6_1"]))
        if not source_scenes or any(scene["split"] != "dev" for _, scene in source_scenes):
            parser.error("invalid frozen dev source scenes")
    by_tier = {tier: [(entry, scene) for entry, scene in source_scenes if scene["design"]["difficulty"] == tier]
               for tier in ("low", "medium", "high")}
    if source_scenes and args.sampling_protocol.startswith("pressure-") and any(not rows for rows in by_tier.values()):
        parser.error("pressure dev pilot requires real source scenes in all three maneuver tiers")
    checkpoint = str(args.checkpoint.resolve()) if args.checkpoint else None
    definition = {k: v for k, v in vars(args).items() if k not in ("out", "checkpoint", "workers", "shard_index", "shard_count", "merge_only")}
    definition["schema"] = "usv-ch5-efficacy-v1"
    definition["source_dataset_manifest_sha256"] = file_sha256(args.scenario_dataset / "manifest.json") if args.scenario_dataset else None
    if args.sampling_protocol.startswith("pressure-"):
        definition["protocol_definition"] = pressure_protocol_definition(args.sampling_protocol)
    fingerprint, digest = prepare_collection(args.out, definition, checkpoint)
    jobs = []
    for i in range(args.states):
        if args.merge_only or i % args.shard_count != args.shard_index:
            continue
        entry, scene = None, None
        if source_scenes:
            if args.sampling_protocol.startswith("pressure-"):
                case = pressure_collection_case(i, args.sampling_protocol)
                choices = by_tier[case["difficulty"]]
                entry, scene = choices[case["source_index_within_tier"] % len(choices)]
            else:
                entry, scene = source_scenes[i % len(source_scenes)]
        jobs.append({"out": str(args.out.resolve()), "index": i,
                     "seed": scene["seed"] if scene else args.seed_start + i,
                     "source_scene": scene, "source_scene_sha256": entry["sha256"] if entry else None,
                     "checkpoint": checkpoint, "checkpoint_sha256": digest, "fingerprint": fingerprint,
                     "baseline": args.baseline, "horizon": args.horizon, "max_warmup": args.max_warmup,
                     "split": args.split, "balanced": not args.all_reinforcement_alternatives,
                     "sampling_protocol": args.sampling_protocol,
                     "hold_phases": args.hold_phases, "warmup_times": args.warmup_times})
    result = collect_jobs(collect_state, jobs, args.workers, args.out)
    rows = [json.loads(line) for line in (args.out / "dataset.jsonl").read_text(encoding="utf-8").splitlines()]
    states = {row["state_id"]: row for row in rows}
    result["coverage"] = {
        "member_counts_after": dict(Counter(str(row["members_after"]) for row in rows)),
        "target_modes": dict(Counter(row["target_mode"] for row in rows)),
        "difficulty": dict(Counter(row["difficulty"] for row in states.values())),
        "distinct_requested_m_phase_difficulty": len({(row["members_before"], row["hold_phase_requested"], row["difficulty"]) for row in states.values()}),
        "actual_positive_hold_states": sum(row["hold_fraction"] > 0 for row in states.values()),
        "unreached_requested_hold_states": sum(not row["hold_phase_reached"] for row in states.values()),
        "positive_hold_reinforcement_labels": sum(row["hold_fraction"] > 0 and bool(row["added_member_ids"]) for row in rows),
    }
    result["information_quality"] = efficacy_information(rows)
    if args.sampling_protocol.startswith("pressure-"):
        result["sampling_audit"] = pressure_sampling_audit(args.out, rows, result, args.states, args.sampling_protocol)
    atomic_json(args.out / "collection_summary.json", result)
    print(json.dumps({"out": str(args.out), "states": result["states"], "labels": result["labels"]}))


if __name__ == "__main__":
    main()
