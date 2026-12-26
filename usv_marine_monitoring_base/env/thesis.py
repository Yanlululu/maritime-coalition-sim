"""Prospective train/dev task protocol. Frozen v1.2 inputs remain unchanged."""
from __future__ import annotations

import math

from .scenarios import generate_scene, validate_scene

PROTOCOL = "thesis-joint-deadline-v1"
SEEDS = {"train": 28_400_000, "dev": 29_400_000}


def generate_batch(n_usv, n_targets, index, *, split, deadline):
    """Draw one geometry with a budget declared before the run.

    Varying D preserves all motion and initial states. Use the source group,
    never the budget-specific ID, for splitting trajectories or resampling.
    """
    if split not in SEEDS or type(index) is not int or not 0 <= index < 10000:
        raise ValueError("Only dedicated train/dev scenario indices 0..9999")
    if n_targets < 2 or not math.isfinite(deadline) or deadline <= 0:
        raise ValueError("Require multiple targets and a finite positive batch deadline")
    seed = SEEDS[split] + index
    scene = generate_scene(n_usv, n_targets, seed, split=split)
    group = f"{PROTOCOL}-{split}-{n_usv}_{n_targets}-{seed}"
    scene["id"] = f"{group}-D{float(deadline)!r}"
    scene["design"].update(deadline_protocol=PROTOCOL, source_group=group)
    scene["config"].update(horizon=float(deadline), deadline_protocol=PROTOCOL)
    for target in scene["targets"]:
        target["deadline"] = float(deadline)
    return validate_scene(scene)


def check_batch(scene, config):
    protocol = scene.get("design", {}).get("deadline_protocol")
    if protocol is None and "deadline_protocol" not in config:
        return  # historical environment
    if protocol not in (PROTOCOL, "thesis-batch-horizon-v1") or config.get("deadline_protocol", protocol) != protocol:
        raise ValueError("Conflicting deadline protocols")
    deadline = float(config["horizon"])
    if (not math.isfinite(deadline) or deadline != scene["config"]["horizon"]
            or any(float(t["deadline"]) != deadline for t in scene["targets"])):
        raise ValueError("Thesis batches require one unchanged deadline")
