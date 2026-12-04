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
EVAL_SEED_START, EVAL_SEED_STOP = 8_100_000, 8_160_000
DEFAULT_CONFIG = {
    "dt_sim": 0.05, "dt_control": 0.2, "dt_config": 1.0,
    "scheduling_period": 12.0, "horizon": 420.0,
    "radius": 16.0, "r_min": 13.0, "r_max": 19.0,
    "r_safe": 5.0, "phi_gap_max": math.radians(160.0), "T_hold": 8.0,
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
    """Construct a scene without evaluating any policy.

    Seeds 8,100,000..8,159,999 are reserved for the frozen benchmark and are
    rejected for training/validation. Scene randomness has no global RNG state.
    """
    n_usv, n_targets, seed = int(n_usv), int(n_targets), int(seed)
    split = {"test": "eval", "evaluation": "eval"}.get(split, split)
    if split not in {"train", "validation", "eval"}:
        raise ValueError("split must be train, validation or eval")
    if seed < 0 or (split != "eval" and EVAL_SEED_START <= seed < EVAL_SEED_STOP):
        raise ValueError("training/validation cannot use frozen evaluation seeds")
    if not 3 <= n_usv <= 12 or n_targets < 1 or (n_targets == 1 and n_usv > 6):
        raise ValueError("expected 3..12 boats; a single coalition has at most six")
    rng = np.random.default_rng(seed)
    tier, level = _difficulty(difficulty, rng)
    family = ("random", "inbound", "outbound", "crossing")[seed % 4]
    target_pos = np.zeros((n_targets, 2), dtype=float)
    if n_targets > 1:
        for _ in range(500):
            phase = rng.uniform(-np.pi, np.pi)
            bearings = phase + np.arange(n_targets) * 2 * np.pi / n_targets
            bearings += rng.uniform(-0.18, 0.18, n_targets) * (2 * np.pi / n_targets)
            radii = rng.uniform(60.0, 140.0, n_targets)
            target_pos = radii[:, None] * _direction(bearings)
            if _minimum_pair_distance(target_pos) >= 48.0:
                break
        else:
            raise RuntimeError("could not sample separated observation targets")
    else:
        target_pos[0] = rng.uniform(-8.0, 8.0, 2)

    state = np.zeros((n_usv, 6), dtype=float)
    if n_targets == 1:
        spacing = 2 * np.pi / n_usv
        bearings = rng.uniform(-np.pi, np.pi) + np.arange(n_usv) * spacing
        bearings += rng.uniform(-0.22, 0.22, n_usv) * spacing
        radius = rng.uniform(28.0, 42.0, n_usv)
        state[:, :2] = target_pos[0] + radius[:, None] * _direction(bearings)
        grid_spacing = None
    else:
        columns = int(np.ceil(np.sqrt(n_usv)))
        grid = np.column_stack((np.arange(n_usv) % columns, np.arange(n_usv) // columns)).astype(float)
        grid -= grid.mean(axis=0)
        grid_spacing = float(rng.uniform(10.0, 14.0))
        angle = rng.uniform(-np.pi, np.pi)
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        state[:, :2] = grid_spacing * grid @ rotation.T
        state[:, :2] += rng.uniform(-0.35, 0.35, (n_usv, 2))
    nearest = np.argmin(np.linalg.norm(state[:, None, :2] - target_pos, axis=2), axis=1)
    toward = np.arctan2(target_pos[nearest, 1] - state[:, 1], target_pos[nearest, 0] - state[:, 0])
    if family == "random":
        state[:, 2] = rng.uniform(-np.pi, np.pi, n_usv)
    elif family == "inbound":
        state[:, 2] = toward + rng.uniform(-0.75, 0.75, n_usv)
    elif family == "outbound":
        state[:, 2] = toward + np.pi + rng.uniform(-0.45, 0.45, n_usv)
    else:
        state[:, 2] = toward + np.where(np.arange(n_usv) % 2, np.pi / 2, -np.pi / 2)
        state[:, 2] += rng.uniform(-0.45, 0.45, n_usv)
    state[:, 2] = (state[:, 2] + np.pi) % (2 * np.pi) - np.pi
    state[:, 3] = rng.uniform(0.0, 0.3, n_usv)
    state[:, 4] = rng.uniform(-0.06, 0.06, n_usv)
    state[:, 5] = rng.uniform(-0.015, 0.015, n_usv)

    specs, velocities, headings = [], [], []
    for j in range(n_targets):
        if isinstance(difficulty, str) or difficulty is None:
            speed = 0.3 if tier == "low" else 0.6 if tier == "medium" else float(rng.uniform(0.9, 0.95))
            turn = {"low": 0.04, "medium": 0.08, "high": 0.12}[tier]
        else:
            speed, turn = 0.3 + 0.65 * level, 0.04 + 0.08 * level
        # Multi-target instances retain distinct capability bounds and phases.
        if n_targets > 1:
            speed *= float(rng.uniform(0.88, 1.0))
            turn *= float(rng.uniform(0.85, 1.0))
        heading = float(rng.uniform(-np.pi, np.pi))
        if n_targets > 1 and family in {"outbound", "crossing"}:
            toward_origin = math.atan2(-target_pos[j, 1], -target_pos[j, 0])
            heading = toward_origin + (0.0 if j % 2 == 0 else np.pi)
            heading += float(rng.uniform(-0.35, 0.35))
        heading = float((heading + np.pi) % (2 * np.pi) - np.pi)
        mode = MODES[(seed + j) % len(MODES)]
        phase = float(rng.uniform(-np.pi, np.pi))
        specs.append({
            "id": j, "mode": mode, "max_speed": float(speed),
            "max_turn_rate": float(turn), "agility": 1.0,
            "deadline": float(rng.uniform(360.0, 480.0)),
            "phase": phase, "cruise_heading": heading, "rho_target": 25.0,
            "response_time": 1.8, "acceleration_max": float(0.16 + 0.24 * level),
            "cruise_speed": float(speed * rng.uniform(0.65, 0.85)),
            "apf_gain": 0.75, "turn_sign": -1 if (seed + j) % 2 else 1,
            "sine_frequency": float(rng.uniform(0.015, 0.035)),
            "bearing_amplitude": float(rng.uniform(0.45, 1.1)),
        })
        headings.append(heading)
        velocities.append([specs[-1]["cruise_speed"] * math.cos(heading),
                           specs[-1]["cruise_speed"] * math.sin(heading)])
    current_angle = float(rng.uniform(-np.pi, np.pi))
    current_speed = float(rng.uniform(0.0, 0.06))
    scene = {
        "schema": SCHEMA, "id": f"{split}-{n_usv}_{n_targets}-{seed}",
        "seed": seed, "split": split, "n_usv": n_usv, "n_targets": n_targets,
        "config": dict(DEFAULT_CONFIG), "usv_state": state.tolist(),
        "target_pos": target_pos.tolist(), "target_velocity": velocities,
        "target_heading": headings, "targets": specs,
        "current": [current_speed * math.cos(current_angle), current_speed * math.sin(current_angle)],
        "initial_assignments": ([0] * n_usv if n_targets == 1 else [-1] * n_usv),
        "design": {"difficulty": tier, "difficulty_value": level, "heading_family": family,
                   "geometry": "jittered_annulus" if n_targets == 1 else "fleet_grid_target_annulus",
                   "fleet_grid_spacing_m": grid_spacing, "frozen_before_policy_evaluation": split == "eval",
                   "generator_version": 1},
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
    for spec in scene["targets"]:
        if spec["mode"] not in MODES:
            raise ValueError("unsupported target mode")
        for key in ("max_speed", "max_turn_rate", "agility", "deadline", "rho_target", "response_time"):
            if not np.isfinite(spec[key]) or spec[key] <= 0:
                raise ValueError(f"invalid target parameter {key}")
    canonical_bytes(scene)  # rejects any nonfinite value in nested metadata
    return scene


def load_scene(path, expected_sha256=None):
    raw = Path(path).read_bytes()
    if expected_sha256 and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(f"frozen scene hash changed: {path}")
    return validate_scene(json.loads(raw))


def freeze_benchmarks(root, count=100):
    """Write exactly 100 per group once; reject any changed existing byte stream."""
    if count != 100:
        raise ValueError("the frozen benchmark requires exactly 100 scenes per group")
    root = Path(root)
    planned, groups = {}, []
    for g, (n, m) in enumerate(GROUPS):
        group = f"{n}_{m}"
        paths = []
        for i in range(count):
            seed = EVAL_SEED_START + g * 10_000 + i
            tier = ("low", "medium", "high")[i % 3]
            scene = generate_scene(n, m, seed, split="eval", difficulty=tier)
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
                    "seed_reservation": [EVAL_SEED_START, EVAL_SEED_STOP],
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
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "data/benchmarks")
    options = parser.parse_args()
    result = freeze_benchmarks(options.root)
    print(json.dumps({"count": result["count"], "frozen_at_utc": result["frozen_at_utc"],
                      "manifest": str(options.root / "manifest.json")}, ensure_ascii=False))
