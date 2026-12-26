"""Development-only batch deadline and event observations for the thesis.

Keep v1.2 freezes, historical records and official evaluation untouched.
These are observational diagnostics, never independent calibration samples.
"""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import math

from env.scenarios import canonical_bytes, validate_scene

BATCH = "thesis-batch-horizon-v1"
LEGACY = "v12-per-target"


def with_batch_deadline(source):
    """Create a distinct development scene, with the *existing* horizon as D.

    This is a paired protocol sensitivity check. The horizon is unchanged and
    is not proposed as the final choice of mission budget. No eval conversion.
    """
    if source["split"] not in {"dev", "train"} or source["n_targets"] < 2:
        raise ValueError("Only train/dev multi-task scenarios can be derived")
    if "deadline_protocol" in source["design"]:
        raise ValueError("Expected an original scene, not an already derived one")
    deadlines = [float(t["deadline"]) for t in source["targets"]]
    budget = float(source["config"]["horizon"])
    if not math.isfinite(budget) or budget != max(deadlines):
        raise ValueError("Expected the original v1.2 episode horizon")
    scene = deepcopy(source)
    scene["id"] = source["id"] + "-" + BATCH
    scene["design"].update(deadline_protocol=BATCH, source_scene_id=source["id"],
                           source_canonical_sha256=sha256(canonical_bytes(source)).hexdigest(),
                           original_deadlines_s=deadlines)
    for target in scene["targets"]:
        target["deadline"] = budget
    return validate_scene(scene)


def collision_context(collision, assignments):
    """Joint exposure at the physical terminal, including idle vessels."""
    if not collision:
        return None
    first = int(assignments[collision["first"]])
    other = collision["second"]
    if collision["reason"] == "target_collision":
        return "idle_target" if first < 0 else "own_target" if first == other else "other_target"
    second = int(assignments[other])
    if min(first, second) < 0:
        return "idle_boat"
    return "same_crew" if first == second else "different_crews"


def task_followup(sample, dispatches, completion, collision, assignments, stop):
    """Keep observational follow-up separate from a fixed-crew model target.

    A later reinforcement, other task's earlier deadline or unrelated collision
    can interrupt a sample. Never assign a synthetic duration or binary zero in
    that case. A confirmed task retains its own outcome if the batch fails later.
    """
    j, start = sample["target_id"], sample["time_s"]
    change = next((d["time"] for d in dispatches if d["target_id"] == j
                   and d["kind"] == "reinforcement" and d["time"] > start), None)
    if change is not None:
        end, outcome, success = change, "crew_changed", None
    elif completion is not None:
        end, outcome, success = completion, "confirmed", True
    elif collision:
        involved = {int(assignments[collision["first"]])}
        if collision["reason"] == "target_collision":
            involved.add(collision["second"])
        else:
            involved.add(int(assignments[collision["second"]]))
        local = j in involved
        end, outcome, success = stop, ("involved_collision" if local else "other_collision"), (False if local else None)
    elif stop >= sample["deadline_s"] - 1e-8:
        end, outcome, success = stop, "deadline_failure", False
    else:
        end, outcome, success = stop, "other_deadline", None
    if end < start or end > stop + 1e-8:
        raise ValueError("Follow-up time lies outside the observed mission")
    return dict(observation=outcome, observed_s=end-start, safe_confirmation=success,
                conditional_time_s=end-start if success else None, censored=success is None)
