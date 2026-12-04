"""Measure natural-deadline task futures at preregistered physical landmarks.

No target/deadline override, terminal rewind, window-truncated label, outcome
filter or post-outcome replenishment is permitted. Source scene IDs, exact
P/Q weights and unavailable landmark attempts remain part of the evidence.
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
from data.acquisition import NATURAL_PROTOCOL, select_natural_design, unchanged_natural_scene
from data.collecting import collect_jobs, completed_sample, finish_sample, prepare_collection, save_snapshot
from data.records import atomic_json, atomic_npz, canonical_json, file_sha256, json_value, snapshot_hash, validate_efficacy_record
from data.quality import efficacy_information
from data.scenarios import benchmark_scenes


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
        "reference_phase_rad": float(world.target_reference_heading(target_id)),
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
    if job.get("sampling_protocol") != NATURAL_PROTOCOL or not job.get("source_scene"):
        raise ValueError("v1.2 requires its frozen-source natural landmark protocol")
    scene = copy.deepcopy(job["source_scene"])
    design = copy.deepcopy(job["sampling_design"])
    if scene["split"] != job["split"] or scene["split"] not in {"train", "dev"} or scene["n_usv"] != 6 or scene["n_targets"] != 1:
        raise ValueError("collection may only read frozen train/dev 6/1 sources")
    target_id = 0
    order = np.argsort(np.linalg.norm(np.asarray(scene["usv_state"])[:, :2] - scene["target_pos"][0], axis=1), kind="stable")
    scene["initial_assignments"] = [-1] * 6
    for member in order[:design["base_count"]]:
        scene["initial_assignments"][int(member)] = target_id
    unchanged_natural_scene(job["source_scene"], scene)
    world = World(scene)
    if world.horizon < float(world.target_specs[0]["deadline"]) - 1e-9:
        raise ValueError("source episode horizon would censor the natural task deadline")
    from scheduling.execution import ensure_fleet_execution_controller
    controller = ensure_fleet_execution_controller(FusionController(
        checkpoint=job["checkpoint"], baseline=job["baseline"], device="cpu", seed=job["seed"]))
    phase = float(design["hold_fraction_requested"])
    minimum = world.dt_control if design["planned_reinforcement"] else 0.
    cap = max(float(design["landmark_cap_s"]), minimum)
    warmup = max(float(design["warmup_s"]), minimum)
    frames = [_physical_frame(world)]
    while not world.done:
        reached = (world.hold[0] / world.T_hold >= phase if phase > 0 else world.time >= warmup)
        if (reached and world.time >= minimum - 1e-9) or world.time >= cap - 1e-9:
            break
        world.step(controller.act(world), max_dt=cap-world.time)
        frames.append(_physical_frame(world))
    configured_sha = hashlib.sha256(canonical_json(scene)).hexdigest()
    if world.done:
        trajectory = f"trajectories/{name}-unavailable-warmup.npz"
        _save_trajectory(out / trajectory, frames)
        details = dict(sampling_protocol=NATURAL_PROTOCOL, sampling_design=design,
                       sampling_weight=design["sampling_weight"], source_scene_sha256=job["source_scene_sha256"],
                       configured_scene_sha256=configured_sha, scene_id=scene["id"], scene_seed=scene["seed"], split=scene["split"],
                       observed_terminal_reason=world.reason, observed_time_s=float(world.time),
                       observed_safe_confirmation=bool(world.confirmed[0] and not world.reason.endswith("collision")),
                       observed_physics_steps=int(world.physics_steps), trajectory=trajectory,
                       trajectory_sha256=file_sha256(out/trajectory), checkpoint_sha256=job["checkpoint_sha256"],
                       rewound_to_preterminal=False)
        return finish_sample(out, name, job["fingerprint"], [], status="unavailable", details=details)
    snapshot, controller_state = world.save_state(), copy.deepcopy(controller.save_state())
    identity = snapshot_hash(snapshot)
    snapshot_file, warmup_file = f"snapshots/{name}.json", f"trajectories/{name}-warmup.npz"
    save_snapshot(out/snapshot_file, scene, snapshot, world.global_state())
    _save_trajectory(out/warmup_file, frames)
    before_members = np.flatnonzero(world.assignments == 0)
    idle = np.flatnonzero(world.assignments < 0)
    idle = idle[np.argsort(np.linalg.norm(world.state[idle, :2] - world.target_pos[0], axis=1), kind="stable")]
    added = idle[:design["final_count"] - len(before_members)].tolist()
    hold_fraction = float(world.hold[0]/world.T_hold)
    start = float(world.time)
    before_steps = int(world.physics_steps)
    events = []
    try:
        if added:
            previous_state = world.state.copy()
            decision = _decision(world, 0, added, reinforcement=True)
            world.apply_decision(decision)
            if not np.array_equal(previous_state, world.state) or world.time != start:
                raise AssertionError("reinforcement changed physical state or time")
            events.append(dict(kind="task_reinforced", time=start, target_id=0, members=added,
                               members_before=before_members.tolist(), members_after=world._crews[0].tolist(),
                               physical_state=world.state[added].tolist(), decision=decision.to_dict()))
        member_features, task_features = observation_features(world, 0)
        planning_global_state = world.global_state()
        role_mapping = controller.coalition_config(world, 0)
        future_frames = [_physical_frame(world)]
        # The physical environment's existing natural deadline is the only
        # unsuccessful time stop. The collector never applies a label window.
        while not world.done and not world.confirmed[0]:
            world.step(controller.act(world))
            future_frames.append(_physical_frame(world))
        confirmed = bool(world.confirmed[0])
        collision = str(world.reason).endswith("collision")
        when = float(world.completion_times[0]) if confirmed else None
        if confirmed and not collision:
            label_status = "safe_confirmation"
        elif collision:
            label_status = "observed_collision"
        elif world.reason == "timeout" and world.time >= float(scene["targets"][0]["deadline"]) - 1e-7:
            label_status = "deadline_failure"
        else:
            raise RuntimeError("natural collection encountered a non-task window truncation")
        trajectory = f"trajectories/{name}-members-{design['final_count']}.npz"
        _save_trajectory(out/trajectory, future_frames)
        event_file = f"trajectories/{name}.events.jsonl"
        (out/event_file).write_bytes(b"".join(canonical_json(event) for event in events))
        record = dict(schema="usv-ch5-efficacy-v1", foundation_version="v1.2-foundation",
            execution_policy=controller.execution_policy,
            run_fingerprint=job["fingerprint"], state_id=name, scene_id=scene["id"], scene_seed=scene["seed"], split=scene["split"],
            source_scene_sha256=job["source_scene_sha256"], configured_scene_sha256=configured_sha,
            source_deadline_s=float(job["source_scene"]["targets"][0]["deadline"]),
            geometry=scene["design"]["geometry"], label_scope="natural_task_with_real_idle_vessels",
            sampling_protocol=NATURAL_PROTOCOL, sampling_design=design, sampling_weight=design["sampling_weight"],
            reference_joint_probability=design["reference_joint_probability"], proposal_joint_probability=design["proposal_joint_probability"],
            natural_distribution_calibration_eligible=True, actual_sampling_stage="holding" if hold_fraction > 0 else "approaching",
            planning_global_state=planning_global_state, members=[member["id"] for member in member_features],
            terminal_before_requested_phase=None, snapshot=snapshot_file, snapshot_time_s=start,
            warmup_trajectory=warmup_file, trajectory=trajectory, events=event_file,
            trajectory_sha256=file_sha256(out/trajectory), warmup_trajectory_sha256=file_sha256(out/warmup_file),
            events_sha256=file_sha256(out/event_file), state_hash_before=identity, checkpoint_sha256=job["checkpoint_sha256"],
            baseline=job["baseline"], target_id=0, target_mode=scene["targets"][0]["mode"], target_spec=scene["targets"][0],
            feature_frame="relative_world_xy_and_vessel_body_velocity", member_features=member_features, task_features=task_features,
            role_mapping=role_mapping, difficulty=scene["design"]["difficulty"],
            members_before=len(before_members), members_after=design["final_count"], member_ids_before=before_members.tolist(),
            added_member_ids=added, midtask_reinforcement=bool(added and start > 0),
            hold_phase_requested=phase, hold_phase_reached=bool(hold_fraction >= phase), hold_fraction=hold_fraction,
            hold_required_s=float(world.T_hold), future_horizon_s=float(scene["targets"][0]["deadline"])-start,
            future_elapsed_s=float(world.time-start), target_confirmed=confirmed, safe_target_confirmation=bool(confirmed and not collision),
            collision=collision, future_reason=str(world.reason), stopped_on="target_confirmation" if confirmed else "terminal",
            actual_confirmation_time_s=when, remaining_confirmation_time_s=when-start if confirmed else None,
            censored=False, confirmation_time_observed=confirmed, physics_steps=int(world.physics_steps)-before_steps,
            label_status=label_status, right_censored=False, observed_task_failure=not (confirmed and not collision),
            final_state=world.state.copy(), final_target_pos=world.target_pos.copy())
    finally:
        world.restore_state(copy.deepcopy(snapshot))
        controller.restore_state(controller_state)
    record["state_hash_after"] = snapshot_hash(world.save_state())
    validate_efficacy_record(record)
    return finish_sample(out, name, job["fingerprint"], [json_value(record)],
                         details=dict(sampling_protocol=NATURAL_PROTOCOL, sampling_design=design, sampling_weight=design["sampling_weight"]))


def sampling_audit(out, rows, summary, expected):
    labeled = {row["state_id"]: row for row in rows}
    unavailable, strata = [], {}
    for marker in summary["samples"]:
        name = Path(marker["records"]).stem
        design = marker["details"]["sampling_design"]
        item = strata.setdefault(design["stratum"], dict(attempts=0, labeled=0, unavailable=0, observed_failures=0, reinforcements=0))
        item["attempts"] += 1
        row = labeled.get(name)
        if row is None:
            if marker["status"] == "collected" or marker["count"]:
                raise ValueError("a completed attempt has lost its label")
            item["unavailable"] += 1
            unavailable.append(dict(state_id=name, **marker["details"]))
        else:
            item["labeled"] += 1
            item["observed_failures"] += int(row["observed_task_failure"])
            item["reinforcements"] += int(row["midtask_reinforcement"])
    ledger = Path(out)/"unavailable_landmarks.jsonl"
    ledger.write_bytes(b"".join(canonical_json(row) for row in unavailable))
    return dict(protocol=NATURAL_PROTOCOL, planned_attempts=expected, completed_attempts=len(summary["samples"]),
                labeled_attempts=len(rows), unavailable_attempts=len(unavailable),
                all_completed_attempts_accounted_for=len(rows)+len(unavailable)==len(summary["samples"]),
                all_requested_attempts_completed=len(summary["samples"])==expected,
                unavailable_ledger=ledger.name, unavailable_ledger_sha256=file_sha256(ledger),
                strata=strata, no_outcome_dependent_acceptance=True, terminal_rewind=False,
                labeled_outcomes_condition_on_observable_landmark=True, population_risk_is_real_world_prevalence=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--baseline", choices=("ARBoids", "ArrivalCost+Fusion", "Boids"), default="ARBoids")
    parser.add_argument("--scenario-dataset", type=Path, required=True, help="Frozen train/dev library; eval/holdout forbidden")
    parser.add_argument("--split", choices=("train", "dev"), default="train")
    parser.add_argument("--sampling-protocol", choices=(NATURAL_PROTOCOL,), default=NATURAL_PROTOCOL)
    parser.add_argument("--states", type=int, default=4000)
    parser.add_argument("--design-seed", type=int, default=1212)
    parser.add_argument("--tier-proposal", type=float, nargs=3, help="Predeclared low/medium/high proposal; exact allocated P/Q is retained")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args(argv)
    if args.baseline != "Boids" and args.checkpoint is None:
        parser.error("a learned collector requires its fixed checkpoint")
    if not 0 <= args.shard_index < args.shard_count:
        parser.error("require 0 <= shard-index < shard-count")
    manifest = json.loads((args.scenario_dataset/"manifest.json").read_text())
    if manifest.get("split") != args.split or args.split not in {"train", "dev"}:
        parser.error("never read evaluation/holdout for label acquisition")
    sources = list(benchmark_scenes(args.scenario_dataset, ["6_1"]))
    if len(sources) != 100:
        parser.error("the declared source reference population has exactly 100 frozen 6/1 cases")
    proposal = dict(zip(("low", "medium", "high"), args.tier_proposal)) if args.tier_proposal else None
    selected = select_natural_design(sources, states=args.states, seed=args.design_seed, tier_proposal=proposal)
    definition = {key: value for key, value in vars(args).items() if key not in {"out", "checkpoint", "workers", "shard_index", "shard_count", "merge_only"}}
    definition.update(schema="usv-ch5-efficacy-v1", foundation_version="v1.2-foundation",
                      source_dataset_manifest_sha256=file_sha256(args.scenario_dataset/"manifest.json"),
                      acquisition_design_sha256=hashlib.sha256(canonical_json([{key: item[key] for key in ("source_scene_sha256", "sampling_design")} for item in selected])).hexdigest(),
                      final_holdout_generated=False, final_holdout_read=False, deadline_override=False, outcome_filtering=False)
    checkpoint = str(args.checkpoint.resolve()) if args.checkpoint else None
    fingerprint, digest = prepare_collection(args.out, definition, checkpoint)
    atomic_json(args.out/"acquisition_design.json", [{key: item[key] for key in ("source_scene_sha256", "sampling_design")} for item in selected])
    jobs = [dict(out=str(args.out.resolve()), index=i, seed=item["source_scene"]["seed"], **item,
                 fingerprint=fingerprint, checkpoint=checkpoint, checkpoint_sha256=digest,
                 baseline=args.baseline, split=args.split, sampling_protocol=NATURAL_PROTOCOL)
            for i, item in enumerate(selected) if not args.merge_only and i % args.shard_count == args.shard_index]
    summary = collect_jobs(collect_state, jobs, args.workers, args.out)
    rows = [json.loads(line) for line in (args.out/"dataset.jsonl").read_text().splitlines() if line.strip()]
    summary["information_quality"] = efficacy_information(rows)
    summary["sampling_audit"] = sampling_audit(args.out, rows, summary, len(selected))
    atomic_json(args.out/"collection_summary.json", summary)
    print(json.dumps(dict(states=summary["states"], labels=summary["labels"], quality=summary["information_quality"]["status"])))


if __name__ == "__main__":
    main()
