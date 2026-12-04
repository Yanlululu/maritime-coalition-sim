"""Label candidate slot permutations and fusion weights with true rollout J."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from data.collecting import collect_jobs, completed_sample, declare_candidate_plan, finish_sample, prepare_collection, save_snapshot
from data.records import atomic_json, file_sha256, json_value, snapshot_hash, validate_cost_record
from data.quality import cost_information
from data.acquisition import active_external_snapshot
from data.scenarios import generate_scene


def collect_state(job):
    from control.controller import FusionController
    from scheduling.execution import ensure_fleet_execution_controller
    from control.matching import top_k_matchings, arrival_cost_matrix, reference_slots, crossing_count
    from control.rollout import RolloutCost
    from env.world import World

    out, name = Path(job["out"]), f"state-{job['index']:06d}"
    completed = completed_sample(out, name, job["fingerprint"])
    if completed:
        return completed
    m = 3 + job["index"] % 4
    external_requested = bool((job["index"] // 4) % 2)
    scene = generate_scene(m + 3 if external_requested else m, 2 if external_requested else 1,
                           job["seed"], split=job.get("split", "train"), difficulty=("low", "medium", "high")[job["index"] % 3])
    world = World(scene)
    if external_requested:
        from scheduling import ScheduleDecision
        world.apply_decision(ScheduleDecision(new_coalitions=[{"target_id": 0, "members": list(range(m))},
                                                             {"target_id": 1, "members": list(range(m, m+3))}],
                                              reinforcements=[], pending_order=[], pending_coalitions={}))
    controller = ensure_fleet_execution_controller(FusionController(
        checkpoint=job["checkpoint"], baseline=job["baseline"], device="cpu", seed=job["seed"]))
    warmup = job["warmup_times"][job["index"] % len(job["warmup_times"])]
    while not world.done and world.time < warmup - 1e-9:
        world.step(controller.act(world), max_dt=warmup - world.time)
    if world.done or world.confirmed[0]:
        # A predeclared sampling time cannot be silently replaced by C-dt.
        # Retain the real terminal evidence rather than manufacturing a late
        # decision sample with almost no remaining configuration influence.
        terminal_path = "unavailable/" + name + ".json"
        save_snapshot(out / terminal_path, scene, world.save_state(), world.global_state())
        return finish_sample(out, name, job["fingerprint"], [], status="unavailable_before_snapshot",
            details={"warmup_requested_s": warmup, "terminal_time_s": float(world.time),
                     "terminal_reason": str(world.reason), "physics_steps": int(world.physics_steps),
                     "terminal_snapshot": terminal_path,
                     "terminal_snapshot_sha256": file_sha256(out / terminal_path)})
    state = world.save_state()
    external_context = active_external_snapshot(world, target_id=0)
    state_identity = snapshot_hash(state)
    snapshot_path = "snapshots/" + name + ".json"
    configurations = top_k_matchings(world, target_id=0, k=job["pi_count"])
    lambda_vectors = [[value] * m for value in job["lambda_grid"]]
    rng = np.random.default_rng(np.random.SeedSequence([job["seed"], 4]))
    used = {tuple(c["pi"]) for c in configurations}
    arrival_matrix, slots = arrival_cost_matrix(world, 0), reference_slots(world, 0)
    for _ in range(job.get("random_pi_count", 0)):
        permutation = tuple(int(i) for i in rng.permutation(m))
        if permutation not in used:
            configurations.append({"pi": list(permutation), "source": "unfiltered_random",
                                   "geometric_cost": float(arrival_matrix[np.arange(m), permutation].sum()),
                                   "crossings": crossing_count(world.state[world._crews[0], :2], slots[list(permutation)])})
            used.add(permutation)
    lambda_vectors += rng.uniform(0.0, 1.0, (job["random_lambda_vectors"], m)).tolist()
    plan = declare_candidate_plan(out, name, job["fingerprint"], state_identity,
        [dict(pi=candidate["pi"], lambdas=weights, horizon_H_s=job["horizon"])
         for candidate in configurations for weights in lambda_vectors])
    save_snapshot(out / snapshot_path, scene, state, world.global_state())
    scorer = RolloutCost(world, controller)
    records = []
    for candidate in configurations:
        for weights in lambda_vectors:
            before = snapshot_hash(world.save_state())
            if before != state_identity:
                raise AssertionError("all candidate futures must start from the identical state")
            measured = scorer.rollout_cost(copy.deepcopy(state), candidate["pi"], weights,
                                            job["horizon"], target_id=0)
            after = snapshot_hash(world.save_state())
            record = {
                "schema": "usv-ch4-rollout-v1", "run_fingerprint": job["fingerprint"],
                "foundation_version": "v1.2-foundation",
                "execution_policy": controller.execution_policy,
                "state_id": name, "scene_id": scene["id"], "scene_seed": job["seed"],
                "split": job.get("split", "train"), "snapshot": snapshot_path, "snapshot_time_s": float(world.time),
                "geometry": scene["design"]["geometry"], "warmup_requested_s": warmup,
                "sampling_protocol": "natural-nearby-coalitions-v12",
                "external_coalition_requested": external_requested, "external_context": external_context,
                "role_mapping": measured["role_mapping"],
                "state_hash_before": before, "state_hash_after": after,
                **plan,
                "checkpoint_sha256": job["checkpoint_sha256"], "baseline": job["baseline"],
                "target_mode": scene["targets"][0]["mode"], "difficulty": scene["design"]["difficulty"],
                "target_id": 0, "m": m, "pi": candidate["pi"], "lambdas": weights,
                "candidate_source": candidate["source"], "geometric_cost": candidate["geometric_cost"],
                "hypothetical_chord_crossings": candidate["crossings"],
                "J": measured["J"], "feasible": measured["feasible"],
                "components": measured["components"], "integrated_components": measured["integrated_components"],
                "terminal_components": measured["terminal_components"], "penalty": measured["penalty"],
                "horizon_H_s": job["horizon"], "future_elapsed_s": measured["elapsed"],
                "physics_steps": measured["physics_steps"], "policy_steps": measured["policy_steps"],
                "future_reason": measured["reason"], "target_confirmed": measured["target_confirmed"],
                "final_state": measured["final_state"], "final_target_pos": measured["final_target_pos"],
            }
            validate_cost_record(record)
            records.append(json_value(record))
    return finish_sample(out, name, job["fingerprint"], records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--baseline", choices=("ARBoids", "ArrivalCost+Fusion", "Boids"), default="ARBoids")
    parser.add_argument("--states", type=int, default=240)
    parser.add_argument("--split", choices=("train", "dev"), default="train")
    parser.add_argument("--seed-start", type=int, default=28_150_000)
    parser.add_argument("--horizon", type=float, default=20.0)
    parser.add_argument("--pi-count", type=int, default=6)
    parser.add_argument("--random-pi-count", type=int, default=4, help="Also retain unfiltered candidate permutations to expose risky configurations")
    parser.add_argument("--lambda-grid", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    parser.add_argument("--random-lambda-vectors", type=int, default=4)
    parser.add_argument("--warmup-times", type=float, nargs="+", default=[0.0, 3.0, 6.0, 9.0, 12.0],
                        help="Predeclared physical sample times; terminal episodes remain unavailable, never backfilled at C-dt")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args()
    if args.baseline != "Boids" and args.checkpoint is None:
        parser.error("a learned fusion collector requires an on-disk trained checkpoint")
    if args.states < 1 or args.pi_count < 1 or args.horizon <= 0 or min(args.random_lambda_vectors, args.random_pi_count) < 0:
        parser.error("positive state/candidate counts and horizon are required")
    if any(not 0 <= value <= 1 for value in args.lambda_grid) or any(value < 0 for value in args.warmup_times):
        parser.error("lambda values must be in [0,1], warmup times nonnegative")
    if len(set(args.lambda_grid)) != len(args.lambda_grid) or not 0 <= args.shard_index < args.shard_count:
        parser.error("lambda grid must be unique and 0 <= shard-index < shard-count")
    checkpoint = str(args.checkpoint.resolve()) if args.checkpoint else None
    definition = {k: v for k, v in vars(args).items() if k not in ("out", "checkpoint", "workers", "shard_index", "shard_count", "merge_only")}
    definition["schema"] = "usv-ch4-rollout-v1"
    definition["sampling_protocol"] = "natural-nearby-coalitions-v12"
    definition["foundation_version"] = "v1.2-foundation"
    definition["external_allocation"] = "alternating balanced four-size blocks, 50% two-active-coalition scenes"
    definition["nearby_threshold_m"] = 40.0
    definition["final_holdout_generated"] = definition["final_holdout_read"] = False
    fingerprint, digest = prepare_collection(args.out, definition, checkpoint)
    jobs = [{"out": str(args.out.resolve()), "index": i, "seed": args.seed_start + i,
             "checkpoint": checkpoint, "checkpoint_sha256": digest, "fingerprint": fingerprint,
             "baseline": args.baseline, "horizon": args.horizon, "pi_count": args.pi_count,
             "split": args.split, "random_pi_count": args.random_pi_count,
             "lambda_grid": args.lambda_grid, "random_lambda_vectors": args.random_lambda_vectors,
             "warmup_times": args.warmup_times} for i in range(args.states)
            if not args.merge_only and i % args.shard_count == args.shard_index]
    summary = collect_jobs(collect_state, jobs, args.workers, args.out)
    rows = [json.loads(line) for line in (args.out / "dataset.jsonl").read_text(encoding="utf-8").splitlines()]
    summary["information_quality"] = cost_information(rows)
    atomic_json(args.out / "collection_summary.json", summary)
    print(json.dumps({"out": str(args.out), "states": summary["states"], "labels": summary["labels"]}))


if __name__ == "__main__":
    main()
