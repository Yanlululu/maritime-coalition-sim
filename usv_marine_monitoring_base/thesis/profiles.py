"""Versioned physical execution profiles; never rewrite legacy settings or weights.

The new profile is a task-adapted Boids baseline, not an original ARBoids result.
Speed/phase settings were selected using development cases only. Closing-speed
anticipation addresses observed external-target/crew collisions, not a future
trajectory oracle. Pure SAC still does not compute or receive Boids features.
"""
from copy import deepcopy
import hashlib
from data.records import canonical_json
from .protocol import validate_protocol

PROFILES = {
    "legacy-guidance-v1": {},
    "task-guidance-v2": {
        "boids_max_speed": 3.2,
        "boids_phase_gain": .2,
        "boids_closing_avoidance": True,
        "boids_anticipation_range": 32.,
    },
}
PROFILES["task-guidance-v3"] = {**PROFILES["task-guidance-v2"],
    "boids_tangent_avoidance": True, "boids_encounter_lookahead": 5.0}


def profile_digest(name):
    if name not in PROFILES:
        raise ValueError("Unknown execution profile")
    return hashlib.sha256(canonical_json({"name": name, "parameters": PROFILES[name]})).hexdigest()


def apply_profile(scene, name):
    validate_protocol(scene)
    if "control_profile" in scene["config"]:
        raise ValueError("Profile is already declared; build a new source scene")
    result = deepcopy(scene)
    result["config"].update(PROFILES[name], control_profile=name,
                            control_profile_sha256=profile_digest(name))
    result["id"] += "/" + profile_digest(name)[:12]
    return result
