"""Deterministic physical scenes and immutable, preregistered evaluation sets.

The generator only chooses initial conditions. It never generates trajectories,
completion times, controller actions or success labels.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np


SCHEMA = "usv-scene-v1"
GROUPS = ((3, 1), (4, 1), (5, 1), (6, 1), (6, 3), (9, 4))
MODES = ("linear", "circle", "sine", "apf", "bearing")
TRAIN_SEED_START, TRAIN_SEED_STOP = 28_100_000, 28_160_000
DEV_SEED_START, DEV_SEED_STOP = 29_100_000, 29_160_000
EVAL_SEED_START, EVAL_SEED_STOP = 30_100_000, 30_160_000
FINAL_HOLDOUT_SEED_START, FINAL_HOLDOUT_SEED_STOP = 31_100_000, 31_160_000
DEFAULT_CONFIG = {
    "dt_sim": 0.05, "dt_control": 0.2, "dt_config": 1.0,
    "scheduling_period": 12.0, "horizon": 420.0,
    "radius": 16.0, "r_min": 13.0, "r_max": 19.0,
    "r_safe": 5.0, "phi_gap_max": math.radians(160.0), "T_hold": 8.0,
    "safety_prediction_horizon": .5, "epsilon_p": .01,
}


def canonical_bytes(value) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False,
                       allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")


def _direction(angle):
    return np.column_stack((np.cos(angle), np.sin(angle)))


def _minimum_pair_distance(points):
    if len(points) < 2:
        return float("inf")
    ii, jj = np.triu_indices(len(points), 1)
    return float(np.linalg.norm(points[ii] - points[jj], axis=1).min())


def _difficulty(value, rng):
    if value is None:
        value = ("low", "medium", "high")[int(rng.integers(3))]
    if isinstance(value, str):
        if value not in ("low", "medium", "high"):
            raise ValueError("difficulty must be low, medium, high or a number in [0,1]")
        return value, {"low": 0.0, "medium": 0.5, "high": 1.0}[value]
    number = float(value)
    if not np.isfinite(number) or not 0 <= number <= 1:
        raise ValueError("numeric difficulty must be finite and in [0,1]")
    return ("low" if number < 1 / 3 else "medium" if number < 2 / 3 else "high"), number


def generate_scene(n_usv, n_targets, seed, split="train", difficulty=None):
    """Version 3 physical challenge scenes; no policy-dependent generation.

    Independent seed reservations protect development and final evaluation.
    Target randomness uses a separate stream: a paired seed keeps exactly the
    same target maneuver at all four single-target coalition sizes.
    """
    n_usv, n_targets, seed = int(n_usv), int(n_targets), int(seed)
    split = {"test": "eval", "evaluation": "eval", "validation": "dev"}.get(split, split)
    if split not in {"train", "dev", "eval"}:
        raise ValueError("split must be train, dev or eval")
    if FINAL_HOLDOUT_SEED_START <= seed < FINAL_HOLDOUT_SEED_STOP:
        raise ValueError('final_holdout is configuration-only and sealed in v1.2')
    reservations = {'train': (TRAIN_SEED_START, TRAIN_SEED_STOP),
                    'dev': (DEV_SEED_START, DEV_SEED_STOP),
                    'eval': (EVAL_SEED_START, EVAL_SEED_STOP)}
    if any(lo <= seed < hi and split != name for name, (lo, hi) in reservations.items()):
        raise ValueError('Seed belongs to a different frozen split')
    if seed < 0 or (split != "eval" and EVAL_SEED_START <= seed < EVAL_SEED_STOP):
        raise ValueError("training/development cannot use frozen evaluation seeds")
    if split != 'eval' and 8_100_000 <= seed < 8_160_000:
        raise ValueError('Historical version-1 evaluation seeds remain reserved')
    if split == "train" and DEV_SEED_START <= seed < DEV_SEED_STOP:
        raise ValueError("training cannot use development seeds")
    if split == "eval" and DEV_SEED_START <= seed < DEV_SEED_STOP:
        raise ValueError("evaluation cannot use reserved development seeds")
    if not 3 <= n_usv <= 12 or n_targets < 1 or (n_targets == 1 and n_usv > 6):
        raise ValueError("expected 3..12 boats; a single coalition has at most six")
    streams = np.random.SeedSequence(seed).spawn(3)
    rng, target_rng, hull_rng = [np.random.default_rng(x) for x in streams]
    tier, level = _difficulty(difficulty, rng)
    family = ("random", "inbound", "outbound", "crossing")[seed % 4]
    geometry = ("nonuniform", "same_side", "opposing_crossing")[(seed // 3) % 3]
    target_pos = np.zeros((n_targets, 2), dtype=float)
    if n_targets > 1:
        for _ in range(500):
            phase = rng.uniform(-np.pi, np.pi)
            bearings = phase + np.arange(n_targets) * 2 * np.pi / n_targets
            bearings += rng.uniform(-0.22, 0.22, n_targets)
            target_pos = rng.uniform(58., 100., n_targets)[:, None] * _direction(bearings)
            if _minimum_pair_distance(target_pos) >= 48.:
                break
        else:
            raise RuntimeError("could not sample separated targets")
    else:
        target_pos[0] = rng.uniform(-8., 8., 2)

    specs, velocities, headings = [], [], []
    # Shared across coalition sizes for a paired seed, including its deadline.
    encounter_range = float(target_rng.uniform(30., 45.))
    for j in range(n_targets):
        # Every multi-target scene mixes capability tiers. No task outcomes
        # or controller choices enter this assignment.
        local_level = level if n_targets == 1 else (0., .5, 1.)[(j + seed) % 3]
        local_tier = ("low" if local_level < 1/3 else "medium" if local_level < 2/3 else "high")
        agility = float(target_rng.uniform(.97, 1.03))
        fraction = float(target_rng.uniform(.65, .80)) if local_level >= 2/3 else None
        effective_speed = ((10./3.)*fraction if fraction is not None else
                           float(target_rng.uniform(.65, .85) + 1.35*local_level))
        speed = effective_speed / agility
        turn = float(.07 + .30*local_level) / agility
        heading = float(target_rng.uniform(-np.pi, np.pi))
        mode = MODES[(seed + j) % len(MODES)]
        if n_targets > 1:
            # Survey trajectories face the surveyed area initially; their
            # subsequent bounded maneuver is autonomous and feedback-reactive.
            heading = float(np.arctan2(-target_pos[j, 1], -target_pos[j, 0]) + target_rng.uniform(-.65, .65))
        spec = {
            "id": j, "mode": mode, "difficulty": local_tier,
            "max_speed": speed, "max_turn_rate": turn, "agility": agility,
            "deadline": float(target_rng.uniform(150., 230.) if n_targets > 1 else
                              np.clip(15.+1.5*encounter_range, 55., 85.)),
            "cruise_heading": heading, "response_time": float(1.5 - 1.0 * local_level),
            "acceleration_max": float(.3 + .50 * local_level),
            "cruise_speed": float(speed * target_rng.uniform(.90, .97)),
        }
        if mode == "circle":
            spec["turn_sign"] = -1 if (seed + j) % 2 else 1
        if mode == "sine":
            spec.update(phase=float(target_rng.uniform(-np.pi, np.pi)),
                        sine_frequency=float(.035 + .075 * local_level),
                        bearing_amplitude=float(.55 + .45 * local_level))
        if mode in {"apf", "bearing"}:
            spec.update(rho_target=32., apf_gain=float(1.2 + 4.8 * local_level))
        if mode == "bearing":
            spec["bearing_amplitude"] = float(.35 + .45 * local_level)
        specs.append(spec)
        headings.append(heading)
        velocities.append((spec["cruise_speed"] * agility * np.array([np.cos(heading), np.sin(heading)])).tolist())

    state = np.zeros((n_usv, 6), dtype=float)
    if n_targets == 1:
        for _ in range(1000):
            phase = hull_rng.uniform(-np.pi, np.pi)
            if geometry == "same_side":
                bearings = phase + np.linspace(-.65, .65, n_usv) + hull_rng.uniform(-.1, .1, n_usv)
            elif geometry == "opposing_crossing":
                bearings = phase + np.where(np.arange(n_usv) % 2, np.pi, 0.) + hull_rng.uniform(-.45, .45, n_usv)
            else:
                bearings = phase + np.arange(n_usv) * 2 * np.pi / n_usv + hull_rng.uniform(-.65, .65, n_usv)
            radius = hull_rng.uniform(max(28., encounter_range-7.), encounter_range+7., n_usv)
            state[:, :2] = target_pos[0] + radius[:, None] * _direction(bearings)
            if _minimum_pair_distance(state[:, :2]) > 8.:
                break
        else:
            raise RuntimeError("could not sample non-colliding initial vessels")
        grid_spacing = None
    else:
        columns = int(np.ceil(np.sqrt(n_usv)))
        grid = np.column_stack((np.arange(n_usv) % columns, np.arange(n_usv) // columns)).astype(float)
        grid -= grid.mean(axis=0)
        grid_spacing = float(hull_rng.uniform(11., 15.))
        angle = hull_rng.uniform(-np.pi, np.pi)
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        state[:, :2] = grid_spacing * grid @ rotation.T + hull_rng.uniform(-.8, .8, (n_usv, 2))
    nearest = np.argmin(np.linalg.norm(state[:, None, :2] - target_pos, axis=2), axis=1)
    toward = np.arctan2(target_pos[nearest, 1] - state[:, 1], target_pos[nearest, 0] - state[:, 0])
    if family == "random":
        state[:, 2] = hull_rng.uniform(-np.pi, np.pi, n_usv)
    elif family == "inbound":
        state[:, 2] = toward + hull_rng.uniform(-.75, .75, n_usv)
    elif family == "outbound":
        state[:, 2] = toward + np.pi + hull_rng.uniform(-.45, .45, n_usv)
    else:
        state[:, 2] = toward + np.where(np.arange(n_usv) % 2, np.pi/2, -np.pi/2)
    state[:, 2] = (state[:, 2] + np.pi) % (2 * np.pi) - np.pi
    state[:, 3] = hull_rng.uniform(.0, .65, n_usv)
    state[:, 4] = hull_rng.uniform(-.06, .06, n_usv)
    state[:, 5] = hull_rng.uniform(-.015, .015, n_usv)
    current_angle = float(rng.uniform(-np.pi, np.pi))
    current_speed = float(rng.uniform(0., .08))
    cfg = dict(DEFAULT_CONFIG, horizon=max(spec['deadline'] for spec in specs))
    scene = {
        "schema": SCHEMA, "id": f"{split}-{n_usv}_{n_targets}-{seed}",
        "seed": seed, "split": split, "n_usv": n_usv, "n_targets": n_targets,
        "config": cfg, "usv_state": state.tolist(),
        "target_pos": target_pos.tolist(), "target_velocity": velocities,
        "target_heading": headings, "targets": specs,
        "current": [current_speed * math.cos(current_angle), current_speed * math.sin(current_angle)],
        "initial_assignments": ([0] * n_usv if n_targets == 1 else [-1] * n_usv),
        "design": {"difficulty": tier, "difficulty_value": level, "heading_family": family,
                   "geometry": geometry if n_targets == 1 else "fleet_grid_mixed_targets",
                   "fleet_grid_spacing_m": grid_spacing, "frozen_before_policy_evaluation": split == "eval",
                   "generator_version": 3, "encounter_range_m": encounter_range,
                   "target_speed_fraction_reference_mps": 10./3.},
    }
    validate_scene(scene)
    return scene


def validate_scene(scene):
    if scene.get("schema") != SCHEMA:
        raise ValueError("unsupported scene schema")
    n, m = int(scene["n_usv"]), int(scene["n_targets"])
    shapes = {"usv_state": (n, 6), "target_pos": (m, 2), "target_velocity": (m, 2),
              "target_heading": (m,), "current": (2,), "initial_assignments": (n,)}
    arrays = {}
    for key, shape in shapes.items():
        arrays[key] = np.asarray(scene[key])
        if arrays[key].shape != shape or not np.isfinite(arrays[key]).all():
            raise ValueError(f"invalid shape or nonfinite values in {key}")
    if len(scene["targets"]) != m:
        raise ValueError("target specification count does not match")
    assignment = arrays["initial_assignments"]
    if assignment.dtype.kind not in "iu" or np.any((assignment < -1) | (assignment >= m)):
        raise ValueError("invalid initial membership")
    for j in range(m):
        count = int(np.sum(assignment == j))
        if count not in (0, 3, 4, 5, 6):
            raise ValueError("initial coalition must have 3..6 members")
    cfg = scene["config"]
    if not (0 < cfg["r_safe"] < cfg["r_min"] < cfg["radius"] < cfg["r_max"]):
        raise ValueError("invalid geometric configuration")
    if not (0 < cfg["dt_sim"] <= cfg["dt_control"] <= cfg["dt_config"] < cfg["horizon"]):
        raise ValueError("invalid physical timing configuration")
    boats, targets = arrays["usv_state"][:, :2], arrays["target_pos"]
    if _minimum_pair_distance(boats) <= cfg["r_safe"]:
        raise ValueError("initial boat-boat collision")
    if np.linalg.norm(boats[:, None] - targets, axis=2).min() <= cfg["r_safe"]:
        raise ValueError("initial boat-target collision")
    if m == 1 and np.any(np.linalg.norm(boats - targets[0], axis=1) <= cfg["r_max"]):
        raise ValueError("single-target evaluation must start outside the ring")
    for j, spec in enumerate(scene["targets"]):
        if spec['id'] != j:
            raise ValueError('target id must equal its observable array index')
        if spec["mode"] not in MODES:
            raise ValueError("unsupported target mode")
        for key in ("max_speed", "max_turn_rate", "agility", "deadline", "response_time"):
            if not np.isfinite(spec[key]) or spec[key] <= 0:
                raise ValueError(f"invalid target parameter {key}")
    if scene.get("design", {}).get("generator_version", 1) >= 2:
        from .targets import validate_target_parameters
        for spec in scene["targets"]:
            validate_target_parameters(spec)
    canonical_bytes(scene)  # rejects any nonfinite value in nested metadata
    return scene


def load_scene(path, expected_sha256=None):
    raw = Path(path).read_bytes()
    if expected_sha256 and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(f"frozen scene hash changed: {path}")
    return validate_scene(json.loads(raw))


def freeze_benchmarks(root, count=100, split="eval"):
    if split not in {"train", "dev", "eval"}:
        raise ValueError("only train/dev/eval sets can be frozen")
    seed_start = {"train": TRAIN_SEED_START, "dev": DEV_SEED_START, "eval": EVAL_SEED_START}[split]
    """Write exactly 100 per group once; reject any changed existing byte stream."""
    if count != 100:
        raise ValueError("the frozen benchmark requires exactly 100 scenes per group")
    root = Path(root)
    planned, groups = {}, []
    for g, (n, m) in enumerate(GROUPS):
        group = f"{n}_{m}"
        paths = []
        for i in range(count):
            seed = seed_start + (0 if m == 1 else g * 10_000) + i
            tier = ("low", "medium", "high")[i % 3]
            scene = generate_scene(n, m, seed, split=split, difficulty=tier)
            relative = f"{group}/{i:03d}.json"
            raw = canonical_bytes(scene)
            planned[relative] = raw
            paths.append({"path": relative, "sha256": hashlib.sha256(raw).hexdigest(),
                          "id": scene["id"], "seed": seed, "difficulty": tier})
        groups.append({"group": group, "n_usv": n, "n_targets": m, "count": count, "scenes": paths})
    # Complete preflight before writing even one file.
    for relative, raw in planned.items():
        path = root / relative
        if path.exists() and path.read_bytes() != raw:
            raise FileExistsError(f"refusing to overwrite changed frozen scene: {path}")
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("groups") != groups or existing.get("count") != len(planned):
            raise FileExistsError("existing frozen manifest differs; it will not be overwritten")
        manifest = existing
    else:
        manifest = {"schema": "usv-benchmark-manifest-v1", "count": len(planned),
                    "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
                    "split": split, "seed_reservation": [seed_start, seed_start + 60000],
                    "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    "selection": "fixed before policy evaluation; no outcome-based filtering",
                    "groups": groups}
    for relative, raw in planned.items():
        path = root / relative
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(raw)
        os.replace(temporary, path)
    if not manifest_path.exists():
        temporary = manifest_path.with_suffix(".tmp")
        temporary.write_bytes(canonical_bytes(manifest))
        os.replace(temporary, manifest_path)
    return manifest


def benchmark_scenes(root, groups=None):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    selected = set(groups) if groups else {g["group"] for g in manifest["groups"]}
    found = set()
    for group in manifest["groups"]:
        if group["group"] not in selected:
            continue
        found.add(group["group"])
        for entry in group["scenes"]:
            yield entry, load_scene(root / entry["path"], entry["sha256"])
    if found != selected:
        raise ValueError(f"unknown benchmark groups: {selected - found}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["freeze"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "dev", "eval"], default="eval")
    options = parser.parse_args()
    result = freeze_benchmarks(options.root, split=options.split)
    print(json.dumps({"count": result["count"], "frozen_at_utc": result["frozen_at_utc"],
                      "manifest": str(options.root / "manifest.json")}, ensure_ascii=False))
