"""Label candidate slot permutations and fusion weights with true rollout J."""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from data.collecting import collect_jobs, completed_sample, declare_candidate_plan, finish_sample, prepare_collection, save_snapshot
from data.records import atomic_json, canonical_json, file_sha256, json_value, snapshot_hash, validate_cost_record
from data.quality import cost_information
from data.acquisition import active_external_snapshot
from data.scenarios import generate_scene
from data.thesis_protocol import BATCH, LEGACY, with_batch_deadline


# Dedicated ranges outside every frozen v1.2 library and the reserved holdout.
SEED_RANGES = {"train": (28_200_000, 28_300_000), "dev": (29_200_000, 29_300_000)}
TIERS = ("low", "medium", "high")


def planned_draw(index, split, warmup_times, design="balanced-v1", seed_start=None):
    """Outcome-blind assignment. A state has the same draw in every shard.

    The generator uses seed modulo 4, 5 and 3 for heading family, target
    mode and multi-target tier. Each size gets all 60 residues once per
    240-state block. Rotate the five landmark times across 12-seed bands.
    Partial blocks are diagnostic prefixes, not exactly balanced designs.
    """
    if index < 0 or split not in SEED_RANGES or not warmup_times:
        raise ValueError("invalid Ch4 index, split or landmark list")
    size_index = index % 4
    external = (index // 4) % 2
    if design == "legacy-v12":
        # Reproduce old physical draws, but always record the true target tier.
        start = (28_150_000 if split == "train" else 29_150_000) if seed_start is None else seed_start
        seed = start + index
        landmark = tier = index
    elif design == "balanced-v1":
        lower, upper = SEED_RANGES[split]
        start = lower if seed_start is None else seed_start
        block, pair = divmod(index // 8, 30)
        # Swap the two external contexts halfway through each size block.
        residue = 2 * pair + (external + size_index + pair // 15) % 2
        seed = start + 240 * block + 60 * size_index + residue
        if not lower <= start <= seed < upper:
            raise ValueError(f"balanced-v1 requires {split} seeds in [{lower}, {upper})")
        landmark = residue // 12 + size_index + block
        tier = seed
    else:
        raise ValueError("unknown Ch4 sampling design")
    return dict(seed=seed, m=3 + size_index, external_requested=bool(external), sampling_design=design,
                requested_difficulty=TIERS[tier % 3], warmup_s=warmup_times[landmark % len(warmup_times)])


def scene_for_draw(draw, split):
    external = draw["external_requested"]
    scene = generate_scene(draw["m"] + 3 if external else draw["m"], 2 if external else 1,
                           draw["seed"], split=split, difficulty=draw["requested_difficulty"])
    if external and draw["sampling_design"] == "balanced-v1":
        scene = with_batch_deadline(scene)
    return scene


def configuration_diagnostics(rows):
    """Summarize paired contrasts without selecting labels or changing gates.

    For interaction, compare the same two member-order lambda vectors across
    two different permutations. Only a complete 2-by-2 rectangle contributes.
    A state with no eligible comparison is distinct from a measured zero.
    """
    states = defaultdict(list)
    for row in rows:
        key = (row["run_fingerprint"], row["state_hash_before"], row["horizon_H_s"])
        states[key].append(row)
    result = {"states": len(states), "unit": "snapshot within run and prediction horizon",
              "statistic": "max absolute within-state J contrast, then median over eligible states",
              "lambda_executed": all(r["baseline"] != "Boids" for r in rows) if rows else None,
              "diagnostic_only": True}
    for scope in ("all_candidates", "feasible_without_terminal_penalty"):
        effects = {"vary_lambda_fixed_pi": [], "vary_pi_fixed_lambda": [], "interaction": []}
        for samples in states.values():
            fixed_pi, fixed_lambda, contrasts = defaultdict(dict), defaultdict(list), defaultdict(list)
            for row in samples:
                if scope != "all_candidates" and (not row["feasible"] or row["penalty"] != 0):
                    continue
                pi, weights = tuple(row["pi"]), tuple(row["lambdas"])
                fixed_pi[pi][weights] = row["J"]
                fixed_lambda[weights].append(row["J"])
            for costs in fixed_pi.values():
                for a, b in combinations(sorted(costs), 2):
                    contrasts[a, b].append(costs[a] - costs[b])
            for key, groups in (("vary_lambda_fixed_pi", (v.values() for v in fixed_pi.values())),
                                ("vary_pi_fixed_lambda", fixed_lambda.values()),
                                ("interaction", contrasts.values())):
                ranges = [max(v) - min(v) for v in groups if len(v) >= 2]
                if ranges:
                    effects[key].append(max(ranges))
        result[scope] = {
            key: dict(eligible_states=len(values), median_max_abs_contrast=float(np.median(values)) if values else None,
                      states_above_1e_9=sum(v > 1e-9 for v in values))
            for key, values in effects.items()}
    return result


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
    # Historical direct callers (including the project smoke test) supply
    # an explicit seed instead of a CLI sampling design.
    draw = job.get("draw")
    if draw is None:
        draw = planned_draw(job["index"], job.get("split", "train"), job["warmup_times"],
                            "legacy-v12", job["seed"] - job["index"])
    m, external_requested = draw["m"], draw["external_requested"]
    scene = scene_for_draw(draw, job.get("split", "train"))
    world = World(scene)
    if external_requested:
        from scheduling import ScheduleDecision
        world.apply_decision(ScheduleDecision(new_coalitions=[{"target_id": 0, "members": list(range(m))},
                                                             {"target_id": 1, "members": list(range(m, m+3))}],
                                              reinforcements=[], pending_order=[], pending_coalitions={}))
    controller = ensure_fleet_execution_controller(FusionController(
        checkpoint=job["checkpoint"], baseline=job["baseline"], device="cpu", seed=draw["seed"]))
    warmup = draw["warmup_s"]
    while not world.done and world.time < warmup - 1e-9:
        world.step(controller.act(world), max_dt=warmup - world.time)
    if world.done or world.confirmed[0]:
        # A predeclared sampling time cannot be silently replaced by C-dt.
        # Retain the real terminal evidence rather than manufacturing a late
        # decision sample with almost no remaining configuration influence.
        terminal_path = "unavailable/" + name + ".json"
        save_snapshot(out / terminal_path, scene, world.save_state(), world.global_state())
        return finish_sample(out, name, job["fingerprint"], [], status="unavailable_before_snapshot",
            details={"draw": draw, "warmup_requested_s": warmup, "terminal_time_s": float(world.time),
                     "terminal_reason": str(world.reason), "physics_steps": int(world.physics_steps),
                     "terminal_snapshot": terminal_path,
                     "terminal_snapshot_sha256": file_sha256(out / terminal_path)})
    state = world.save_state()
    external_context = active_external_snapshot(world, target_id=0)
    state_identity = snapshot_hash(state)
    snapshot_path = "snapshots/" + name + ".json"
    configurations = top_k_matchings(world, target_id=0, k=job["pi_count"])
    lambda_vectors = [[value] * m for value in job["lambda_grid"]]
    rng = np.random.default_rng(np.random.SeedSequence([draw["seed"], 4]))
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
                "state_id": name, "scene_id": scene["id"], "scene_seed": draw["seed"],
                "split": job.get("split", "train"), "snapshot": snapshot_path, "snapshot_time_s": float(world.time),
                "geometry": scene["design"]["geometry"], "warmup_requested_s": warmup,
                "sampling_protocol": "natural-nearby-coalitions-v12",
                "sampling_design": draw["sampling_design"],
                "deadline_protocol": scene["design"].get("deadline_protocol", LEGACY),
                "target_deadline_s": scene["targets"][0]["deadline"],
                "heading_family": scene["design"]["heading_family"],
                "requested_difficulty": draw["requested_difficulty"],
                "external_coalition_requested": external_requested, "external_context": external_context,
                "role_mapping": measured["role_mapping"],
                "state_hash_before": before, "state_hash_after": after,
                **plan,
                "checkpoint_sha256": job["checkpoint_sha256"], "baseline": job["baseline"],
                "target_mode": scene["targets"][0]["mode"], "difficulty": scene["targets"][0]["difficulty"],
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
    parser.add_argument("--sampling-design", choices=("balanced-v1", "legacy-v12"), default="balanced-v1",
                        help="Balanced 240-state blocks or historical draw schedule for replay")
    parser.add_argument("--seed-start", type=int, help="Base of the split-specific seed block")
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
    if any(not 0 <= value <= 1 for value in args.lambda_grid) or any(not np.isfinite(value) or value < 0 for value in args.warmup_times):
        parser.error("lambda values must be in [0,1], warmup times nonnegative")
    if len(set(args.lambda_grid)) != len(args.lambda_grid) or not 0 <= args.shard_index < args.shard_count:
        parser.error("lambda grid must be unique and 0 <= shard-index < shard-count")
    try:
        draws = [planned_draw(i, args.split, args.warmup_times, args.sampling_design, args.seed_start)
                 for i in range(args.states)]
    except ValueError as exc:
        parser.error(str(exc))
    args.seed_start = draws[0]["seed"]
    checkpoint = str(args.checkpoint.resolve()) if args.checkpoint else None
    definition = {k: v for k, v in vars(args).items() if k not in ("out", "checkpoint", "workers", "shard_index", "shard_count", "merge_only")}
    definition["schema"] = "usv-ch4-rollout-v1"
    definition["sampling_protocol"] = "natural-nearby-coalitions-v12"
    definition["external_deadline_protocol"] = BATCH if args.sampling_design == "balanced-v1" else LEGACY
    definition["acquisition_design_sha256"] = sha256(canonical_json(draws)).hexdigest()
    definition["foundation_version"] = "v1.2-foundation"
    definition["external_allocation"] = "alternating balanced four-size blocks, 50% two-active-coalition scenes"
    definition["nearby_threshold_m"] = 40.0
    definition["final_holdout_generated"] = definition["final_holdout_read"] = False
    fingerprint, digest = prepare_collection(args.out, definition, checkpoint)
    jobs = [{"out": str(args.out.resolve()), "index": i, "draw": draws[i],
             "checkpoint": checkpoint, "checkpoint_sha256": digest, "fingerprint": fingerprint,
             "baseline": args.baseline, "horizon": args.horizon, "pi_count": args.pi_count,
             "split": args.split, "random_pi_count": args.random_pi_count,
             "lambda_grid": args.lambda_grid, "random_lambda_vectors": args.random_lambda_vectors}
            for i in range(args.states)
            if not args.merge_only and i % args.shard_count == args.shard_index]
    summary = collect_jobs(collect_state, jobs, args.workers, args.out)
    rows = [json.loads(line) for line in (args.out / "dataset.jsonl").read_text(encoding="utf-8").splitlines()]
    summary["information_quality"] = cost_information(rows)
    summary["configuration_diagnostics"] = configuration_diagnostics(rows)
    atomic_json(args.out / "collection_summary.json", summary)
    print(json.dumps({"out": str(args.out), "states": summary["states"], "labels": summary["labels"]}))


if __name__ == "__main__":
    main()
