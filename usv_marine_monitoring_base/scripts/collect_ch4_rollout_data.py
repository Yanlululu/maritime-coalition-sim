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

from data.collecting import collect_jobs, completed_sample, finish_sample, prepare_collection, save_snapshot
from data.records import json_value, snapshot_hash, validate_cost_record
from env.scenarios import generate_scene


def collect_state(job):
    from control.controller import FusionController
    from control.matching import top_k_matchings
    from control.rollout import RolloutCost
    from env.world import World

    out, name = Path(job["out"]), f"state-{job['index']:06d}"
    completed = completed_sample(out, name, job["fingerprint"])
    if completed:
        return completed
    m = 3 + job["index"] % 4
    scene = generate_scene(m, 1, job["seed"], split="train", difficulty=("low", "medium", "high")[job["index"] % 3])
    world = World(scene)
    controller = FusionController(checkpoint=job["checkpoint"], baseline=job["baseline"],
                                  device="cpu", seed=job["seed"])
    warmup = job["warmup_times"][job["index"] % len(job["warmup_times"])]
    while not world.done and world.time < warmup - 1e-9:
        world.step(controller.act(world), max_dt=warmup - world.time)
    if world.done:
        return finish_sample(out, name, job["fingerprint"], [], "terminal_before_snapshot",
                             {"reason": world.reason, "time": float(world.time), "scene_seed": job["seed"]})
    state = world.save_state()
    state_identity = snapshot_hash(state)
    snapshot_path = "snapshots/" + name + ".json"
    save_snapshot(out / snapshot_path, scene, state, world.global_state())
    configurations = top_k_matchings(world, target_id=0, k=job["pi_count"])
    lambda_vectors = [[value] * m for value in job["lambda_grid"]]
    rng = np.random.default_rng(np.random.SeedSequence([job["seed"], 4]))
    lambda_vectors += rng.uniform(0.0, 1.0, (job["random_lambda_vectors"], m)).tolist()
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
                "state_id": name, "scene_id": scene["id"], "scene_seed": job["seed"],
                "split": "train", "snapshot": snapshot_path, "snapshot_time_s": float(world.time),
                "state_hash_before": before, "state_hash_after": after,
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
    parser.add_argument("--states", type=int, default=40)
    parser.add_argument("--seed-start", type=int, default=40_000)
    parser.add_argument("--horizon", type=float, default=20.0)
    parser.add_argument("--pi-count", type=int, default=6)
    parser.add_argument("--lambda-grid", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    parser.add_argument("--random-lambda-vectors", type=int, default=4)
    parser.add_argument("--warmup-times", type=float, nargs="+", default=[0.0, 4.0, 12.0, 24.0, 40.0])
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.baseline != "Boids" and args.checkpoint is None:
        parser.error("a learned fusion collector requires an on-disk trained checkpoint")
    if args.states < 1 or args.pi_count < 1 or args.horizon <= 0 or args.random_lambda_vectors < 0:
        parser.error("positive state/candidate counts and horizon are required")
    if any(not 0 <= value <= 1 for value in args.lambda_grid) or any(value < 0 for value in args.warmup_times):
        parser.error("lambda values must be in [0,1], warmup times nonnegative")
    checkpoint = str(args.checkpoint.resolve()) if args.checkpoint else None
    definition = {k: v for k, v in vars(args).items() if k not in ("out", "checkpoint", "workers")}
    definition["schema"] = "usv-ch4-rollout-v1"
    fingerprint, digest = prepare_collection(args.out, definition, checkpoint)
    jobs = [{"out": str(args.out.resolve()), "index": i, "seed": args.seed_start + i,
             "checkpoint": checkpoint, "checkpoint_sha256": digest, "fingerprint": fingerprint,
             "baseline": args.baseline, "horizon": args.horizon, "pi_count": args.pi_count,
             "lambda_grid": args.lambda_grid, "random_lambda_vectors": args.random_lambda_vectors,
             "warmup_times": args.warmup_times} for i in range(args.states)]
    summary = collect_jobs(collect_state, jobs, args.workers, args.out)
    print(json.dumps({"out": str(args.out), "states": summary["states"], "labels": summary["labels"]}))


if __name__ == "__main__":
    main()
