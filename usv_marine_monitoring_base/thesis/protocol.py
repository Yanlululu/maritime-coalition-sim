"""One explicit batch deadline, without rewriting frozen v1.2 scenes.

A new experimental protocol is a new object, identity, and provenance record.
Changing a task definition must never silently relabel old evaluation evidence.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import math
from numbers import Real
from typing import Any, Mapping

from env.scenarios import canonical_bytes, validate_scene

PROTOCOL = "thesis-foundation-v1"


def _positive_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def adapt_scene(scene: Mapping[str, Any], *, batch_deadline_s: float,
                purpose: str = "development",
                guard_version: str = "intermediate-projection-v2") -> dict[str, Any]:
    """Copy an initial scene into the explicitly versioned thesis protocol.

    The deadline is chosen by the experiment definition *before* outcomes are
    observed. This function neither derives it from performance nor modifies the
    source. Frozen eval/holdout scenes cannot be converted for development use.
    Existing dynamics, initial poses, target speeds and task geometry are kept.
    """
    if purpose not in {"development", "training", "evaluation"}:
        raise ValueError("purpose must be development, training, or evaluation")
    split = scene.get("split")
    if split not in {"train", "dev", "eval"}:
        raise ValueError("A declared train/dev/eval source split is required")
    if split == "eval" and purpose != "evaluation":
        raise ValueError("Evaluation scenes cannot be reused for development")
    if purpose == "training" and split != "train":
        raise ValueError("Training must use the train split")
    if purpose == "evaluation" and split != "eval":
        raise ValueError("Formal evaluation must use the eval split")
    if scene.get("config", {}).get("task_protocol") == PROTOCOL:
        raise ValueError("Already-versioned scenes must not be re-adapted")
    if guard_version not in {"legacy-endpoint-v1", "intermediate-projection-v2"}:
        raise ValueError("Unknown short-horizon safety guard version")
    deadline = _positive_finite(batch_deadline_s, "batch_deadline_s")
    if deadline <= float(scene["config"]["dt_config"]):
        raise ValueError("The deadline must exceed the configuration period")
    result = deepcopy(dict(scene))
    parent_digest = hashlib.sha256(canonical_bytes(scene)).hexdigest()
    result["protocol_provenance"] = {
        "source_scene_id": scene.get("id"), "source_sha256": parent_digest,
        "source_task_deadlines_s": [t["deadline"] for t in scene["targets"]],
        "source_horizon_s": scene["config"]["horizon"],
        "purpose": purpose, "conversion": "common_batch_deadline_and_declared_short_guard",
        "safety_guard_version": guard_version,
    }
    result["config"].update(task_protocol=PROTOCOL, batch_start_time=0.0,
                            batch_deadline=deadline, horizon=deadline,
                            objective_rule="strict_search_final_tolerance",
                            safety_guard_version=guard_version, safety_projection_margin=.1)
    for target in result["targets"]:
        target["deadline"] = deadline
    suffix = hashlib.sha256(canonical_bytes({"parent": parent_digest,
        "protocol": PROTOCOL, "deadline": deadline, "guard": guard_version})).hexdigest()[:16]
    result["id"] = f"{PROTOCOL}/{scene['id']}/{suffix}"
    validate_scene(result)
    validate_protocol(result)
    return result


def validate_protocol(scene: Mapping[str, Any], config: Mapping[str, Any] | None = None) -> None:
    """Validate the actual merged config, including constructor overrides."""
    cfg = scene.get("config", {}) if config is None else config
    if cfg.get("task_protocol") != PROTOCOL:
        raise ValueError("Not a thesis protocol scene")
    deadline = _positive_finite(cfg.get("batch_deadline"), "batch_deadline")
    start = cfg.get("batch_start_time")
    if isinstance(start, bool) or not isinstance(start, Real) or not math.isfinite(float(start)) or start != 0.0:
        raise ValueError("World starts at t=0; batch_start_time must be exactly 0")
    if float(cfg.get("horizon", -1)) != deadline:
        raise ValueError("Physical horizon must equal the common batch deadline")
    if any(float(t.get("deadline", -1)) != deadline for t in scene["targets"]):
        raise ValueError("Every target must use exactly the common batch deadline")
    if cfg.get("objective_rule") != "strict_search_final_tolerance":
        raise ValueError("Thesis searches require strict lexicographic comparison")
    p_min = float(cfg.get("p_min", 0.8))
    epsilon = float(cfg.get("epsilon_p", 0.01))
    if not math.isfinite(p_min) or not 0.0 <= p_min <= 1.0:
        raise ValueError("p_min must be a finite probability")
    if not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError("The predeclared final-selection tolerance must be nonnegative")
    if cfg.get("safety_guard_version") not in {"legacy-endpoint-v1", "intermediate-projection-v2"}:
        raise ValueError("A declared guard version is required")
    for key in ("dt_sim", "dt_control", "dt_config", "T_hold", "scheduling_period"):
        _positive_finite(cfg.get(key), key)
    if cfg.get("safety_enabled", True) is not True:
        raise ValueError("Thesis research episodes require the common safety guard")
    if not scene.get("protocol_provenance", {}).get("source_sha256"):
        raise ValueError("The source-scene provenance is required")
