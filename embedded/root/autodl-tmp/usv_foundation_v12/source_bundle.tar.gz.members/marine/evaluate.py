"""Matched-scenario closed-loop evaluation. Time is measured on the world clock."""

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .lower import load_lower
from .scheduler import load_upper, run_mission
from .world import World


def json_value(value):
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, dict):
        return {k: json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def wilson(successes, total):
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denominator
    radius = z / denominator * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2))
    return max(0., center - radius), min(1., center + radius)


def summarize(episodes):
    grouped = defaultdict(list)
    for episode in episodes:
        grouped[episode["level"], episode["n_usv"], episode["n_targets"], episode["method"]].append(episode)
    rows = []
    for (level, n, m, method), group in grouped.items():
        successes = [e["makespan_s"] for e in group if e["reason"] == "success"]
        counts = {reason: sum(e["reason"] == reason for e in group)
                  for reason in ("collision", "timeout")}
        total = len(group)
        if total != len(successes) + sum(counts.values()):
            raise RuntimeError("Unrecognized terminal reason")
        low, high = wilson(len(successes), total)
        rows.append({"level": level, "n_usv": n, "n_targets": m, "method": method,
                     "episodes": total, "successes": len(successes), **counts,
                     "safe_completion_rate": len(successes) / total, "success_wilson95_low": low,
                     "success_wilson95_high": high, "collision_rate": counts["collision"] / total,
                     "success_mean_makespan_s": float(np.mean(successes)) if successes else None,
                     "all_mean_stop_time_s": float(np.mean([e["elapsed_s"] for e in group])),
                     "fraction_targets_confirmed": sum(e["confirmed"] for e in group) / (total * m)})
    return rows


def evaluate(config, out, lower_path, upper_path):
    torch.set_num_threads(config.get("threads", 1))
    out = Path(out)
    trace_dir = out / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    device = config.get("device", "cpu")
    with Path(lower_path).open("rb") as stream:
        lower_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    metadata = torch.load(upper_path, map_location="cpu", mmap=True, weights_only=True)
    if metadata["lower_sha256"] != lower_digest:
        raise ValueError("The scheduling checkpoint was trained with a different lower controller.")
    del metadata
    lower, upper = load_lower(lower_path, device), load_upper(upper_path, device)
    scenarios = [(n, 1) for n in config["single_sizes"]] + [tuple(pair) for pair in config["multi_scenarios"]]
    episodes, pairs = [], []
    run_meta = {"lower": Path(lower_path).name, "upper": Path(upper_path).name,
                "lower_sha256": lower_digest, "config": config}
    (out / "evaluation.json").write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")
    for n, m in scenarios:
        level = "single" if m == 1 else "batch"
        methods = [("shared_SAC", "greedy")] if m == 1 else [("attention", upper), ("nearest", "greedy")]
        for sample_index in range(config["trials"]):
            seed = config["seed_start"] + sample_index
            per_seed = []
            for method, dispatcher in methods:
                horizon = config["single_horizon"] if m == 1 else config["batch_horizon"]
                world = World(n, m, seed, agility=config["agility"], horizon=horizon)
                if per_seed and not (np.array_equal(per_seed[0][0], world.state)
                                     and np.array_equal(per_seed[0][1], world.target_pos)
                                     and np.array_equal(per_seed[0][2], world.target_vel)):
                    raise RuntimeError("Mismatched paired initial conditions")
                initial = (world.state.copy(), world.target_pos.copy(), world.target_vel.copy())
                result = run_mission(world, lower, dispatcher, period=config["period"], sample=False,
                                     trace=True, cfm=False, seed=seed)
                trace = {key: np.asarray(data) for key, data in result["trajectory"].items()}
                if len(trace["time"]) < 2 or np.any(np.diff(trace["time"]) <= 0):
                    raise RuntimeError("Physical time trace must increase at every integration step")
                if not (np.isfinite(trace["state"]).all() and np.isfinite(trace["target_pos"]).all()):
                    raise FloatingPointError("Nonfinite trajectory")
                tag = f"{n}usv_{m}buoy_{method}_{seed}"
                archive = trace_dir / f"{tag}.npz"
                np.savez_compressed(archive, **trace, r_min=world.r_min, r_max=world.r_max,
                                    phi_gap_max=world.phi_gap_max, T_hold=world.T_hold,
                                    r_safe=world.r_safe, completion_times=world.completion_times)
                event_file = trace_dir / f"{tag}.jsonl"
                with event_file.open("w", encoding="utf-8") as file:
                    for event in result["events"]:
                        if not np.array_equal(event["state_before"], event["state_after"]):
                            raise RuntimeError("Dispatch changed physical state without a physics step")
                        file.write(json.dumps(json_value(event), ensure_ascii=False, allow_nan=False) + "\n")
                counts = np.stack([(trace["assignments"] == i).sum(axis=1) for i in range(m)], axis=1)
                if ((counts > 0) & (counts < 3)).any() or (counts > 6).any():
                    raise RuntimeError("An active coalition violates the size constraint")
                row = {"level": level, "n_usv": n, "n_targets": m, "method": method, "seed": seed,
                       "reason": world.reason, "confirmed": int(world.confirmed.sum()),
                       "elapsed_s": float(world.time), "makespan_s": float(world.time) if world.reason == "success" else None,
                       "policy_steps": result["steps"], "max_parallel_coalitions": int((counts > 0).sum(axis=1).max()),
                       "physics_substeps": result["physics_steps"], "min_usv_distance_m": result["min_usv_distance"],
                       "min_buoy_distance_m": result["min_target_distance"],
                       "completion_times_s": json.dumps(json_value(world.completion_times), allow_nan=False),
                       "track": archive.relative_to(out).as_posix(), "events": event_file.relative_to(out).as_posix()}
                per_seed.append((*initial, row))
                episodes.append(row)
            if len(per_seed) == 2:
                a, b = per_seed[0][-1], per_seed[1][-1]
                pairs.append({"n_usv": n, "n_targets": m, "seed": seed, "attention_reason": a["reason"],
                              "nearest_reason": b["reason"], "attention_confirmed": a["confirmed"],
                              "nearest_confirmed": b["confirmed"], "attention_minus_nearest_s":
                              a["makespan_s"] - b["makespan_s"] if a["reason"] == b["reason"] == "success" else None})
        print(f"Evaluated {level} {n} USVs, {m} buoys, {config['trials']} seeds", flush=True)
        write_csv(out / "episodes.csv", episodes)
    rows = summarize(episodes)
    write_csv(out / "summary.csv", rows)
    if pairs:
        write_csv(out / "paired.csv", pairs)
    from .figures import plot_examples
    plot_examples(out, episodes)
    return rows
