"""Genuine shared SAC training for the independent foundation environment.

Optional rule imitation initializes the Decision network from executed Boids
rollouts. It is explicitly logged and followed by off-policy SAC; it is never
reported as reinforcement-learning updates or as independent validation data.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import shutil
from pathlib import Path
from time import monotonic
from datetime import datetime, timezone
from functools import lru_cache

import numpy as np
import torch
from torch.nn import functional as F

from .constants import BOIDS_FEATURES, EGO_DIM, NEIGHBOR_DIM
from .controller import FusionController
from .features import observe
from .sac import (BOIDS_END, CHECKPOINT_FORMAT, OBS_DIM, WIDTH, SharedSAC,
                  actions_from_joint, pack_observation, read_checkpoint)


MODES = ("linear", "circle", "sine", "apf", "bearing")
DEFAULTS = {
    "seed": 41, "steps": 200000, "device": "cpu", "threads": 2, "policy_mode": "fusion",
    "batch_size": 256, "capacity": 120000, "warmup": 1024,
    "update_every": 1, "updates_per_step": 1, "learning_rate": 1e-4,
    "gamma": 0.99, "tau": 0.005, "grad_clip": 10.0,
    "theta_init": 0.5, "trim_action": -1.0 / 3.0, "theta_noise": "gaussian",
    "initial_adapter_log_std": -1.0, "initial_adapter_alpha": 0.1,
    "adapter_target_entropy": -0.5, "decision_target_entropy": -2.0,
    "initial_alpha": 0.1, "initial_log_std": -0.5,
    "worlds": 8, "workers": 8, "horizon": None, "difficulty": None,
    "mission_training": False,
    "mission_training_schedulers": ["Fixed3Parallel", "NearestDistance"],
    "agility_start": 0.35, "agility_end": 1.0, "agility_jitter": 0.05,
    "curriculum_steps": None, "checkpoint_every": 10000, "save_replay": True,
    "log_every": 250, "validation_every": 10000, "validation_episodes": 60,
    "validation_workers": 1,
    "validation_difficulties": ["low", "medium", "high"],
    "validation_horizon": None, "imitation_steps": 0, "imitation_updates": 0,
    "plateau_window": 5, "plateau_success_threshold": 0.8,
    "plateau_max_collision_rate": 0.05, "plateau_success_span": 0.05,
    "plateau_return_rtol": 0.05, "plateau_time_rtol": 0.08,
    "early_stop_plateau": False,
    "world_config": {}, "validate_initial": True,
    "experiment_role": "main", "train_library": None, "dev_library": None,
    "cuda_memory_fraction": 0.12,
    "plateau_min_steps": 0, "plateau_min_updates": 0,
}

RESUME_RESOURCE_KEYS = frozenset({
    "steps", "device", "threads", "workers", "worlds", "validation_workers",
    "cuda_memory_fraction", "log_every", "checkpoint_every", "save_replay",
    "train_library", "dev_library",
})
_DERIVED_SETTINGS = frozenset({
    "baseline", "observation_schema", "foundation_version",
    "training_source_sha256", "library_evidence",
})


def core_source_hashes():
    root = Path(__file__).resolve().parents[1]
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ("env", "control", "scheduling") for p in sorted((root / folder).glob("*.py"))}


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def library_digests(settings):
    """Path-independent identity; no evaluation scene/outcome is read."""
    evidence = settings.get("library_evidence") or {}
    if settings.get("experiment_role") == "main":
        try:
            return {"train": evidence["train"]["manifest_sha256"],
                    "dev": evidence["dev"]["manifest_sha256"],
                    "eval": evidence["eval_manifest_only"]["sha256"]}
        except KeyError as exc:
            raise ValueError("Main training lacks verified frozen-library identities") from exc
    return {}


def validate_resume_origin(restored, settings, current_source=None):
    """Fail before learner allocation or evidence writes on identity drift.

    Old v3 snapshots remain readable for inference, but a missing immutable
    origin is not reconstructed from today's source and called a safe resume.
    """
    origin = restored.get("run_origin")
    if not isinstance(origin, dict) or origin.get("schema") != "usv-training-origin-v1":
        raise ValueError("Resume requires an immutable run_origin; archive this old checkpoint and start a new run")
    expected = origin.get("core_source_sha256")
    current_source = core_source_hashes() if current_source is None else current_source
    if not expected or expected != current_source or restored["config"].get("training_source_sha256") != expected:
        raise ValueError("Resume core env/control source SHA-256 mismatch")
    for key in ("policy_mode", "seed", "experiment_role"):
        if settings.get(key) != origin.get(key) or restored["config"].get(key) != origin.get(key):
            raise ValueError(f"Resume identity mismatch: {key}")
    if library_digests(settings) != origin.get("library_digests"):
        raise ValueError("Resume frozen-library manifest SHA-256 mismatch")
    if library_digests(restored["config"]) != origin.get("library_digests"):
        raise ValueError("Checkpoint library identities contradict its immutable origin")
    original = origin.get("initial_settings")
    if not isinstance(original, dict) or _json_digest(origin.get("requested_config")) != origin.get("requested_config_sha256"):
        raise ValueError("Resume immutable original configuration is missing or inconsistent")
    fixed_keys = (set(original) | set(settings)) - RESUME_RESOURCE_KEYS - _DERIVED_SETTINGS
    changes = sorted(key for key in fixed_keys if original.get(key) != settings.get(key))
    if changes:
        raise ValueError(f"Resume cannot alter scientific training configuration: {changes}")
    return origin


class Replay:
    def __init__(self, capacity, observation_dim=OBS_DIM):
        self.capacity = int(capacity)
        self.observation_dim = int(observation_dim)
        self.state = np.empty((self.capacity, self.observation_dim), dtype=np.float32)
        self.action = np.empty((self.capacity, 3), dtype=np.float32)
        self.reward = np.empty((self.capacity, 1), dtype=np.float32)
        self.successor = np.empty((self.capacity, self.observation_dim), dtype=np.float32)
        self.terminal = np.empty((self.capacity, 1), dtype=np.float32)
        self.size, self.cursor = 0, 0

    def add(self, state, action, reward, successor, terminal):
        count = len(state)
        if count > self.capacity:
            raise ValueError("Replay capacity is smaller than one fleet transition")
        terminal_values = np.asarray(terminal, dtype=np.float32)
        if terminal_values.ndim == 0:
            terminal_values = np.full(count, terminal_values.item(), dtype=np.float32)
        if terminal_values.shape != (count,) or not np.all((terminal_values == 0) | (terminal_values == 1)):
            raise ValueError('Replay needs one binary option-terminal value per inserted vessel')
        indices = (self.cursor + np.arange(count)) % self.capacity
        self.state[indices], self.action[indices] = state, action
        self.reward[indices, 0] = reward
        self.successor[indices] = successor
        self.terminal[indices, 0] = terminal_values
        self.cursor = int((self.cursor + count) % self.capacity)
        self.size = min(self.capacity, self.size + count)

    def sample(self, count, rng, device):
        indices = rng.integers(0, self.size, size=count)
        return tuple(torch.as_tensor(array[indices], device=device) for array in
                     (self.state, self.action, self.reward, self.successor, self.terminal))

    def state_dict(self):
        # Tensors keep checkpoints compatible with torch.load(weights_only=True).
        return {"capacity": self.capacity, "observation_dim": self.observation_dim, "size": self.size, "cursor": self.cursor,
                **{key: torch.from_numpy(getattr(self, key)[:self.size].copy())
                   for key in ("state", "action", "reward", "successor", "terminal")}}

    def restore(self, data):
        if self.capacity != data["capacity"] or self.observation_dim != data.get("observation_dim"):
            raise ValueError("Replay capacity must match the resumed checkpoint")
        self.size, self.cursor = int(data["size"]), int(data["cursor"])
        for key in ("state", "action", "reward", "successor", "terminal"):
            getattr(self, key)[:self.size] = data[key].cpu().numpy()


def add_collected_transition(replay, transition):
    """Insert only actions controlled by the policy, with lower-option terminals.

    Raw physical fleet rows remain in the collector response. Unassigned IDLE
    vessels use the common execution adapter and are excluded from policy
    Replay. Ending a confirmed lower-control option never ends the real mission.
    Legacy single-target responses retain their ordinary scalar World terminal.
    """
    count = len(transition['state'])
    if 'replay_mask' in transition:
        mask = np.asarray(transition['replay_mask'])
        assignments = np.asarray(transition['action_time_assignments'])
        successor_assignments = np.asarray(transition['successor_assignments'])
        terminal = np.asarray(transition['policy_terminal'])
        if (mask.shape != (count,) or mask.dtype.kind != 'b' or
                assignments.shape != (count,) or successor_assignments.shape != (count,) or
                terminal.shape != (count,) or terminal.dtype.kind != 'b'):
            raise ValueError('Malformed action-time Replay mask or per-vessel option terminal')
        if not np.array_equal(mask, assignments >= 0):
            raise ValueError('Replay mask must select exactly the active policy-controlled vessels')
        expected = bool(transition['terminal']) | (successor_assignments != assignments)
        if not np.array_equal(terminal[mask], expected[mask]):
            raise ValueError('Option terminal disagrees with the physical mission/assignment transition')
        replay.add(transition['state'][mask], transition['joint'][mask], transition['rewards'][mask],
                   transition['successor'][mask], terminal[mask])
        return int(mask.sum())
    if any(key in transition for key in ('action_time_assignments', 'policy_terminal')):
        raise ValueError('A mission response cannot omit its explicit policy Replay mask')
    replay.add(transition['state'], transition['joint'], transition['rewards'],
               transition['successor'], transition['terminal'])
    return count


@lru_cache(maxsize=8)
def _frozen_library(root, expected_split):
    """Hash-verify immutable scenes once per process; return unmodified sources."""
    from env.scenarios import benchmark_scenes
    root = Path(root).resolve()
    raw = (root / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    if manifest.get("split") != expected_split or not manifest.get("frozen_at_utc"):
        raise ValueError("Training requires a frozen manifest with the expected split")
    groups = ("3_1", "4_1", "5_1", "6_1")
    by_group = {g: [] for g in groups}
    for entry, scene in benchmark_scenes(root, groups=groups):
        group = f"{scene['n_usv']}_{scene['n_targets']}"
        if scene.get("split") != expected_split:
            raise ValueError("Frozen scene split contradicts its manifest")
        by_group[group].append((entry, scene))
    if any(len(rows) != 100 for rows in by_group.values()):
        raise ValueError("Main training requires all 100 frozen scenes in each single-target group")
    # A prefix development subset stays balanced across all four sizes.
    scenes = tuple(by_group[g][i] for i in range(100) for g in groups)
    return scenes, {"path": str(root), "manifest_sha256": hashlib.sha256(raw).hexdigest(),
                    "frozen_at_utc": manifest["frozen_at_utc"], "split": expected_split,
                    "available_single_scenes": len(scenes)}


def validate_training_contract(settings):
    """Reject teacher-initialized pure SAC and unfrozen main experiments."""
    if not isinstance(settings.get('mission_training', False), bool):
        raise ValueError('mission_training must be an explicit Boolean')
    if settings.get('mission_training', False):
        workers = min(int(settings['workers']), int(settings['worlds']))
        if workers < 2 or workers % 2:
            raise ValueError('Mixed mission collection requires equal single/multi process strata')
        if not settings.get('train_library'):
            raise ValueError('Mixed mission collection requires the original frozen training library')
        if not settings.get('mission_training_schedulers') or any(name not in {'Fixed3Parallel', 'NearestDistance'}
                for name in settings['mission_training_schedulers']):
            raise ValueError('Choose the declared ordinary mission-training schedulers')
        from .mission_collectors import frozen_multi_library
        frozen_multi_library.cache_clear()
        frozen_multi_library(str(settings['train_library']))
    if settings["policy_mode"] == "sac" and any(float(settings.get(k, 0)) != 0
            for k in ("imitation_steps", "imitation_updates", "bc_updates")):
        raise ValueError("Pure SAC requires bc_updates == 0, zero teacher collection and random initialization")
    for key in ("imitation_steps", "imitation_updates"):
        value = settings.get(key, 0)
        if int(value) != value or value < 0:
            raise ValueError("BC counts must be nonnegative integers")
    if bool(settings["imitation_steps"]) != bool(settings["imitation_updates"]):
        raise ValueError("BC collection and supervised updates must be configured together")
    if settings.get("experiment_role", "main") not in ("main", "pilot"):
        raise ValueError("experiment_role must be main or explicitly labelled pilot")
    if settings.get("experiment_role", "main") == "main":
        if not settings.get("validate_initial", True):
            raise ValueError("Main training must record initial validation before the first RL update")
        if not settings.get("train_library") or not settings.get("dev_library"):
            raise ValueError("v1.2 main training requires --train-library and --dev-library")
        if settings.get("horizon") is not None or settings.get("validation_horizon") is not None or settings.get("world_config"):
            raise ValueError("Main training uses natural frozen deadlines/config; only training L_agi curriculum may vary")
        if float(settings["agility_end"]) != 1.0:
            raise ValueError("The final curriculum and validation must use L_agi=1")
        train_rows, train_meta = _frozen_library(str(settings["train_library"]), "train")
        dev_rows, dev_meta = _frozen_library(str(settings["dev_library"]), "dev")
        if {x[1]["seed"] for x in train_rows} & {x[1]["seed"] for x in dev_rows}:
            raise ValueError("Train and development scenario seeds overlap")
        if settings["validation_episodes"] > len(dev_rows):
            raise ValueError("Validation cannot repeat the frozen development set to inflate sample count")
        eval_path = Path(settings["train_library"]).resolve().parent / "eval" / "manifest.json"
        raw = eval_path.read_bytes()  # identities/timing only; no eval outcomes or scenes
        eval_manifest = json.loads(raw)
        if eval_manifest.get("split") != "eval" or not eval_manifest.get("frozen_at_utc"):
            raise ValueError("Eval manifest must already be frozen before main training")
        now = datetime.now(timezone.utc)
        for meta in (train_meta, dev_meta, eval_manifest):
            frozen = datetime.fromisoformat(meta["frozen_at_utc"].replace("Z", "+00:00"))
            if frozen.tzinfo is None or frozen > now:
                raise ValueError("Frozen library time must precede main training")
        settings["library_evidence"] = {"train": train_meta, "dev": dev_meta,
            "eval_manifest_only": {"path": str(eval_path), "sha256": hashlib.sha256(raw).hexdigest(),
                                   "frozen_at_utc": eval_manifest["frozen_at_utc"]},
            "validation_selection": "interleaved size groups, first declared N scene indices",
            "validated_at_utc": now.isoformat()}
        if settings.get('mission_training', False):
            rows, manifest_sha = frozen_multi_library(str(settings['train_library']))
            settings['library_evidence']['train_missions'] = {
                'manifest_sha256': manifest_sha, 'available_multi_scenes': len(rows),
                'groups': ['6_3', '9_4'], 'worker_strata': 'equal single and multi workers',
                'sampling': 'uniform source cases within each stratum at episode reset',
                'schedulers': list(settings['mission_training_schedulers']),
                'scheduler_selection': 'uniform at episode reset',
                'replay_unit': 'uniform active-vessel option transitions; not balanced by mission or outcome',
                'idle_rows': 'retained in raw collector response but excluded from learned-policy Replay',
                'lower_option_terminal': 'physical mission terminal OR confirmed task release/reassignment',
            }


def _factory(settings, rng, episode_id, step, *, validation=False):
    from env.scenarios import generate_scene
    from env.world import World
    if not validation:
        budget = settings["curriculum_steps"] or settings["steps"]
        stage = min(3, 4 * step // budget)
        center = settings["agility_start"] + stage * (settings["agility_end"] - settings["agility_start"]) / 3.0
        jitter = 0.0 if stage == 3 else min(settings["agility_jitter"], center * 0.5)
        agility = float(rng.uniform(center - jitter, center + jitter)) if jitter else float(center)
    else:
        agility = 1.0
    library = settings.get("dev_library" if validation else "train_library")
    provenance = {}
    if library:
        rows, meta = _frozen_library(str(library), "dev" if validation else "train")
        index = int(episode_id) if validation else int(rng.integers(len(rows)))
        if index >= len(rows):
            raise ValueError("Validation index exceeds declared independent development scenes")
        entry, source = rows[index]
        scene = copy.deepcopy(source)
        provenance = {"scenario_id": entry["id"], "scenario_sha256": entry["sha256"],
                      "scenario_path": entry["path"], "library_manifest_sha256": meta["manifest_sha256"]}
    else:
        if settings.get("experiment_role", "main") != "pilot":
            raise ValueError("Generated scenes are permitted only for explicitly labelled development pilots")
        size = 3 + episode_id % 4
        # Separate calibration space; no main train/dev/eval/holdout reservation.
        seed = int(24_000_000 + episode_id) if validation else int(rng.integers(25_000_000, 26_000_000))
        scene = generate_scene(size, 1, seed, split="dev", difficulty=settings.get("difficulty"))
    size, n_targets, seed = int(scene["n_usv"]), int(scene["n_targets"]), int(scene["seed"])
    mode = scene['targets'][0]['mode']
    scene["initial_assignments"] = [0] * size if n_targets == 1 else [0, 0, 0, -1, -1, -1]
    config = {"L_agi": agility}
    if settings.get("experiment_role") == "pilot":
        config.update(settings.get("world_config", {}))
        horizon = settings.get("validation_horizon" if validation else "horizon")
        if horizon is not None:
            config["horizon"] = float(horizon)
    world = World(scene, config=config)
    return {"world": world, "episode_id": episode_id, "seed": seed, "mode": mode,
            "L_agi": agility, "difficulty": scene["design"]["difficulty"],
            "return": 0.0, "steps": 0, "mixed": n_targets > 1, **provenance}


def record_policy_weights(slot, theta):
    """Record actual active-vessel samples, including within-member time variance."""
    world = slot["world"]
    values = np.asarray(theta, dtype=np.float64).reshape(-1)
    if values.shape != (world.n_usv,) or not np.isfinite(values).all():
        raise ValueError("Policy weight record must contain one finite value per real vessel")
    active = np.asarray(world.assignments) >= 0
    selected = values[active]
    slot["theta_sum"] = slot.get("theta_sum", 0.0) + float(selected.sum())
    slot["theta_sq_sum"] = slot.get("theta_sq_sum", 0.0) + float(np.square(selected).sum())
    slot["theta_count"] = slot.get("theta_count", 0) + len(selected)
    for key in ("theta_member_sum", "theta_member_sq_sum", "theta_member_count"):
        if key not in slot:
            slot[key] = np.zeros(world.n_usv, dtype=np.float64)
    slot["theta_member_sum"][active] += selected
    slot["theta_member_sq_sum"][active] += np.square(selected)
    slot["theta_member_count"][active] += 1


def _continue_training_coalition(slot):
    world = slot["world"]
    if not slot["mixed"] or world.done or np.any(world.assignments >= 0):
        return
    pending = np.flatnonzero(~world.confirmed)
    if len(pending):
        target = int(pending[0])
        members = np.argsort(np.linalg.norm(world.state[:, :2] - world.target_pos[target], axis=1))[:3]
        from scheduling.base import ScheduleDecision
        world.apply_decision(ScheduleDecision(new_coalitions=[{"target_id": target, "members": members.tolist()}]))


def _episode_record(slot, step, event="episode"):
    world = slot["world"]
    count = slot.get("theta_count", 0)
    mean = slot.get("theta_sum", 0.0) / count if count else None
    std = float(np.sqrt(max(0.0, slot.get("theta_sq_sum", 0.0) / count - mean**2))) if count else None
    counts = slot.get("theta_member_count", np.zeros(world.n_usv))
    members = counts > 0
    member_std = np.zeros(world.n_usv)
    if np.any(members):
        member_mean = slot["theta_member_sum"][members] / counts[members]
        member_std[members] = np.sqrt(np.maximum(0.0, slot["theta_member_sq_sum"][members] / counts[members] - member_mean**2))
    return {"event": event, "step": step, "episode_id": slot["episode_id"],
            "scenario_seed": slot["seed"], "mode": slot["mode"], "L_agi": slot["L_agi"],
            "difficulty": slot["difficulty"],
            "n_usv": world.n_usv, "n_targets": world.n_targets, "return": slot["return"],
            "policy_steps": slot["steps"], "elapsed_s": float(world.time), "reason": world.reason,
            "terminal": bool(world.done), "confirmed": int(world.confirmed.sum()),
            "safety_interventions": int(world.safety_filter.interventions),
            "fusion_weight_mean": mean, "fusion_weight_std": std,
            "fusion_weight_temporal_std_mean": float(member_std[members].mean()) if np.any(members) else None,
            "fusion_weight_member_std": [float(member_std[i]) if members[i] else None for i in range(world.n_usv)],
            "fusion_weight_sample_count": int(count),
            **{key: slot[key] for key in ("scenario_id", "scenario_sha256", "scenario_path", "library_manifest_sha256") if key in slot},
            "hold_resets": world.hold_resets.tolist()}


def validate(actor, settings, step):
    if int(settings.get('validation_workers', 1)) > 1:
        from .validation import parallel_records
        records = parallel_records(actor, settings, step)
    else:
        baseline = "SAC" if settings["policy_mode"] == "sac" else "ARBoids"
        controller = FusionController(baseline=baseline, device=settings["device"], actor=actor, training=True)
        records = []
        rng = np.random.default_rng(0)
        for index in range(settings["validation_episodes"]):
            slot = _factory(settings, rng, index, step, validation=True)
            world = slot["world"]
            while not world.done:
                details = controller.action_details(world)
                record_policy_weights(slot, details['theta'])
                reward = world.step(details['action'])
                slot["return"] += float(np.mean(reward))
                slot["steps"] += 1
            records.append(_episode_record(slot, step, event="validation_episode"))
    success = [x for x in records if x["reason"] == "safe_success"]
    count = len(records)
    return {"event": "validation", "step": step, "episodes": count, "policy_mode": settings["policy_mode"],
            "successes": len(success), "collisions": sum(x["reason"].endswith("collision") for x in records),
            "timeouts": sum(x["reason"] == "timeout" for x in records),
            "safe_completion_rate": len(success) / count,
            "success_mean_completion_s": float(np.mean([x["elapsed_s"] for x in success])) if success else None,
            "mean_return": float(np.mean([x["return"] for x in records])),
            "fusion_weight_mean": float(np.mean([x['fusion_weight_mean'] for x in records])),
            "fusion_weight_std_mean": float(np.mean([x['fusion_weight_std'] for x in records])),
            "fusion_weight_temporal_std_mean": float(np.mean([x['fusion_weight_temporal_std_mean'] for x in records])),
            "final_curriculum": bool(step >= 0.75 * (settings["curriculum_steps"] or settings["steps"])),
            "records": records, "split": "validation", "independent_test_claim": False,
            "validation_workers": int(settings.get('validation_workers', 1)),
            "inference_device": 'cpu' if settings.get('validation_workers', 1) > 1 else settings['device']}


def empirical_plateau(history, settings):
    """Declared, finite-sample stability criterion on final-curriculum validation."""
    window = int(settings["plateau_window"])
    eligible = [row for row in history if row.get("final_curriculum", False)]
    report = {"met": False, "status": "insufficient_final_curriculum_points",
              "window": window, "eligible_points": len(eligible),
              "mathematical_convergence_claim": False}
    if len(eligible) < window:
        return report
    recent = eligible[-window:]
    rates = np.asarray([row["safe_completion_rate"] for row in recent])
    collisions = np.asarray([row["collisions"] / row["episodes"] for row in recent])
    returns = np.asarray([row["mean_return"] for row in recent])
    times = [row["success_mean_completion_s"] for row in recent]
    return_span = float(np.ptp(returns) / max(1.0, abs(float(returns.mean()))))
    time_span = None if any(value is None for value in times) else float(np.ptp(times) / max(1.0, float(np.mean(times))))
    checks = {"success_floor": bool(rates.min() >= settings["plateau_success_threshold"]),
              "collision_ceiling": bool(collisions.max() <= settings["plateau_max_collision_rate"]),
              "success_stability": bool(np.ptp(rates) <= settings["plateau_success_span"]),
              "return_stability": bool(return_span <= settings["plateau_return_rtol"]),
              "completion_time_stability": bool(time_span is not None and time_span <= settings["plateau_time_rtol"]),
              "minimum_rl_steps": bool(recent[-1]["step"] >= settings.get("plateau_min_steps", 0)),
              "minimum_rl_updates": bool(recent[-1].get("SAC_updates", 0) >= settings.get("plateau_min_updates", 0))}
    met = all(checks.values())
    report.update(met=met, status="empirical_plateau" if met else "not_stable", checks=checks,
                  first_step=recent[0]["step"], last_step=recent[-1]["step"],
                  minimum_success_rate=float(rates.min()), maximum_collision_rate=float(collisions.max()),
                  success_rate_span=float(np.ptp(rates)), return_relative_span=return_span,
                  completion_time_relative_span=time_span)
    return report


def _validation_rank(row):
    duration = row["success_mean_completion_s"]
    return (row["safe_completion_rate"], -row["collisions"] / row["episodes"],
            -duration if duration is not None else -math.inf)


def train(config, out, resume=None, observer=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint_path, log_path = out / "lower.pt", out / "train.jsonl"
    restored = read_checkpoint(resume, memory_map=False) if resume else None
    if restored and restored.get('checkpoint_kind') == 'inference_only':
        raise ValueError('Resume from lower.pt: selected policy snapshots intentionally omit optimizers/replay')
    settings = {**DEFAULTS, **(restored["config"] if restored else {}), **config}
    if settings["policy_mode"] not in ("fusion", "sac"):
        raise ValueError("policy_mode must be fusion or sac")
    # A second train() call in the same process must not rely on a cached
    # manifest or cached scene verification from before an attempted resume.
    _frozen_library.cache_clear()
    validate_training_contract(settings)
    settings["baseline"] = "SAC" if settings["policy_mode"] == "sac" else "ARBoids"
    if settings["device"] == "auto":
        settings["device"] = "cuda:0" if torch.cuda.is_available() else "cpu"
    if torch.device(settings["device"]).type == "cuda":
        fraction = float(settings["cuda_memory_fraction"])
        if not math.isfinite(fraction) or not 0 < fraction <= 1:
            raise ValueError("cuda_memory_fraction must lie in (0,1]")
        # Apply before Actor/critic/optimizer allocation; other researchers'
        # contexts are neither changed nor interrupted by this process cap.
        torch.cuda.set_per_process_memory_fraction(fraction, torch.device(settings["device"]))
    if settings["curriculum_steps"] is None:
        # Preserve the original curriculum schedule when extending a run.
        settings["curriculum_steps"] = restored["config"]["steps"] if restored else settings["steps"]
    for key in ("steps", "batch_size", "capacity", "worlds", "workers", "threads", "update_every", "updates_per_step", "log_every", "validation_episodes", "plateau_window"):
        if int(settings[key]) != settings[key] or settings[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if settings["capacity"] < max(6, settings["batch_size"]):
        raise ValueError("Replay capacity is too small")
    if not settings["validation_difficulties"]:
        raise ValueError("At least one validation difficulty is required")
    if not 3 <= settings["plateau_window"] <= 5:
        raise ValueError("Empirical plateau requires a window of 3..5 validation points")
    if not 0 < settings["agility_start"] <= settings["agility_end"] or settings["agility_jitter"] < 0:
        raise ValueError("Curriculum requires positive increasing agility and nonnegative jitter")
    if not resume and any((out / name).exists() for name in ("lower.pt", "train.jsonl", "config.json")):
        raise FileExistsError("Use a new output directory or an explicit --resume checkpoint")
    current_source = core_source_hashes()
    resume_chain = []
    resume_record = None
    if restored:
        run_origin = copy.deepcopy(validate_resume_origin(restored, settings, current_source))
        resume_chain = copy.deepcopy(restored.get("resume_chain", []))
        if not isinstance(resume_chain, list):
            raise ValueError("Checkpoint resume_chain must be an append-only list")
        chain_path = out / "resume_chain.jsonl"
        if chain_path.exists():
            attempted_chain = [json.loads(line) for line in chain_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if attempted_chain[:len(resume_chain)] != resume_chain:
                raise ValueError("Resume journal contradicts checkpoint history")
            resume_chain = attempted_chain  # Retain interrupted attempts too.
        if any(entry.get("index") != index or entry.get("core_source_sha256") != current_source
               or entry.get("library_digests") != run_origin["library_digests"]
               for index, entry in enumerate(resume_chain, 1)):
            raise ValueError("Resume chain contains inconsistent segment identities")
        original_config_path = out / "config.json"
        if original_config_path.exists() and json.loads(original_config_path.read_text(encoding="utf-8")) != run_origin["initial_settings"]:
            raise ValueError("Resume output config.json contradicts the immutable run origin")
        resume_record = {
            "index": len(resume_chain) + 1, "resumed_at_utc": datetime.now(timezone.utc).isoformat(),
            "parent_checkpoint": str(Path(resume).resolve()), "parent_checkpoint_sha256": file_sha256(resume),
            "parent_step": int(restored["step"]), "core_source_sha256": current_source,
            "library_digests": library_digests(settings),
            "requested_changes": {key: {"previous": restored["config"].get(key), "resumed": settings.get(key)}
                                  for key in sorted(RESUME_RESOURCE_KEYS)
                                  if restored["config"].get(key) != settings.get(key)},
        }
        resume_chain.append(resume_record)
        # Keep the first validation timestamp/paths as origin evidence; the
        # new segment's checked manifest digests are recorded above.
        if "library_evidence" in restored["config"]:
            settings["library_evidence"] = copy.deepcopy(restored["config"]["library_evidence"])
    torch.set_num_threads(int(settings["threads"]))
    torch.manual_seed(int(settings["seed"]))
    rng = np.random.default_rng(int(settings["seed"]))
    sac = SharedSAC(settings)
    settings["observation_schema"] = sac.actor.observation_schema
    settings["foundation_version"] = "v1.2-foundation"
    settings["training_source_sha256"] = current_source
    if not restored:
        run_origin = {
            "schema": "usv-training-origin-v1", "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "policy_mode": settings["policy_mode"], "seed": settings["seed"],
            "experiment_role": settings["experiment_role"], "core_source_sha256": current_source,
            "library_digests": library_digests(settings), "initial_settings": copy.deepcopy(settings),
            "requested_config": copy.deepcopy(config), "requested_config_sha256": _json_digest(config),
        }
    replay = Replay(settings["capacity"], sac.actor.observation_dim)
    step, episode_id, vessel_transitions = 0, 0, 0
    replay_vessel_insertions = 0
    imitation_env_steps, imitation_updates = 0, 0
    validations = []
    stable_selection = None
    if restored:
        sac.restore(restored["training"])
        if restored.get("replay") is not None:
            replay.restore(restored["replay"])
        rng.bit_generator.state = restored["numpy_rng"]
        torch.set_rng_state(restored["torch_cpu_rng"])
        if sac.device.type == "cuda" and restored.get("torch_device_rng") is not None:
            torch.cuda.set_rng_state(restored["torch_device_rng"], device=sac.device)
        step = int(restored["step"])
        episode_id = int(restored["episodes_started"])
        vessel_transitions = int(restored["vessel_transitions"])
        replay_vessel_insertions = int(restored.get('replay_vessel_insertions', vessel_transitions))
        imitation_env_steps = int(restored.get("imitation_env_steps", 0))
        imitation_updates = int(restored.get("imitation_updates", 0))
        if settings["policy_mode"] == "sac" and (imitation_env_steps or imitation_updates):
            raise ValueError("A teacher-initialized checkpoint cannot resume as v1.2 pure SAC")
        validations = restored.get("validation_history", [])
        stable_selection = restored.get("stable_selection")
        if settings["steps"] <= step:
            raise ValueError("Resumed total step budget must exceed the saved step")
    slots = [None] * settings["worlds"]
    started = monotonic()
    original_config_path = out / "config.json"
    if not original_config_path.exists():
        original_config_path.write_text(json.dumps(run_origin["initial_settings"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if resume_record is not None:
        segment_path = out / f"resume_config_{resume_record['index']:04d}.json"
        with segment_path.open("x", encoding="utf-8") as segment:
            json.dump({"resume": resume_record, "effective_settings": settings}, segment, ensure_ascii=False, indent=2)
            segment.write("\n")
        chain_path = out / "resume_chain.jsonl"
        existing_chain = chain_path.exists()
        with chain_path.open("a", encoding="utf-8") as chain_log:
            for entry in ([resume_record] if existing_chain else resume_chain):
                chain_log.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
    with log_path.open("a" if resume else "w", encoding="utf-8", buffering=1) as log:
        def emit(record):
            log.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

        def save(path=checkpoint_path, include_replay=None, inference_only=False):
            use_replay = settings["save_replay"] if include_replay is None else include_replay
            learning_state = sac.training_state()
            if inference_only:
                learning_state = {key: learning_state[key] for key in (
                    'actor', 'actor_config', 'policy_distribution', 'policy_mode',
                    'updates', 'target_entropy', 'decision_target_entropy', 'adapter_target_entropy', 'observation_contract')}
            state = {"format": CHECKPOINT_FORMAT, "observation_contract": sac.actor.spec.metadata(),
                     "width": WIDTH, "training": learning_state, "config": settings,
                     "run_origin": run_origin, "resume_chain": resume_chain,
                     "checkpoint_kind": 'inference_only' if inference_only else 'full_training_state',
                     "step": step, "episodes_started": episode_id, "vessel_transitions": vessel_transitions,
                     "replay_vessel_insertions": replay_vessel_insertions,
                     "imitation_env_steps": imitation_env_steps, "imitation_updates": imitation_updates,
                     "numpy_rng": rng.bit_generator.state, "torch_cpu_rng": torch.get_rng_state(),
                     "torch_device_rng": torch.cuda.get_rng_state(sac.device) if sac.device.type == "cuda" else None,
                     "replay": replay.state_dict() if use_replay else None,
                     "validation_history": validations, "stable_selection": stable_selection,
                     "resume_rollout_semantics": "new episodes; replay and optimizer retained"}
            temporary = path.with_suffix(".pt.tmp")
            torch.save(state, temporary)
            os.replace(temporary, path)

        emit({"event": "resume" if resume else "start", "step": step, "settings": settings,
              "python": platform.python_version(), "torch": str(torch.__version__), "numpy": str(np.__version__),
              "rollouts_restart_on_resume": bool(resume),
              "policy_mode": settings["policy_mode"], "target_entropy": sac.target_entropy,
              "observation_contract": sac.actor.spec.metadata(), "training_origin": "random_initialization" if not resume else "explicit_v3_resume",
              "run_origin_sha256": _json_digest(run_origin), "resume_record": resume_record,
              "bc_updates": imitation_updates, "SAC_updates": sac.updates,
              "physical_workers": min(settings["workers"], settings["worlds"]),
              "worker_threads": 1, "learner_threads": settings["threads"]})

        # Observers may measure/save policies and manage shared resources;
        # they never provide actions, rewards or synthetic physical transitions.
        if observer is not None:
            observer("initialized", sac, settings, step, out, None)

        if not resume and settings["imitation_steps"]:
            slot = None
            for index in range(int(settings["imitation_steps"])):
                if slot is None:
                    imitation_stage = int((settings['curriculum_steps'] or settings['steps']) * index / max(1, settings['imitation_steps'] - 1)) if settings.get('imitation_full_curriculum', False) else 0
                    slot = _factory(settings, rng, episode_id, imitation_stage)
                    episode_id += 1
                world = slot["world"]
                _continue_training_coalition(slot)
                packed = pack_observation(observe(world, mode=settings["policy_mode"], schema=settings['observation_schema']))
                boids = packed[:, EGO_DIM:BOIDS_END].copy()
                # a_DRL == a_Boids gives exactly the executed teacher thrust
                # for every sampled lambda. Cover its full interval so critic
                # prefill does not spuriously identify all good returns with 0.
                joint = np.column_stack((boids, rng.uniform(0., 1., world.n_usv).astype(np.float32)))
                record_policy_weights(slot, joint[:, 2])
                reward = world.step(boids)
                _continue_training_coalition(slot)
                replay.add(packed, joint, reward, pack_observation(observe(world, mode=settings["policy_mode"], schema=settings['observation_schema'])), world.done)
                vessel_transitions += world.n_usv
                replay_vessel_insertions += world.n_usv
                imitation_env_steps += 1
                slot["return"] += float(np.mean(reward))
                slot["steps"] += 1
                if world.done:
                    emit(_episode_record(slot, step, "imitation_episode"))
                    slot = None
            if slot is not None:
                emit(_episode_record(slot, step, "imitation_budget_boundary"))
            imitation_optimizer = (torch.optim.Adam(sac.actor.parameters(), lr=settings['imitation_learning_rate'], eps=1e-5)
                                   if settings.get('imitation_learning_rate') else sac.actor_optimizer)
            for update in range(int(settings["imitation_updates"])):
                states, *_ = replay.sample(settings["batch_size"], rng, sac.device)
                decision, _ = sac.actor(states, deterministic=True, with_logprob=False)
                loss = F.mse_loss(decision[:, :2], states[:, EGO_DIM:BOIDS_END])
                imitation_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(sac.actor.parameters(), settings["grad_clip"], error_if_nonfinite=True)
                imitation_optimizer.step()
                imitation_updates += 1
                if (update + 1) % settings["log_every"] == 0 or update + 1 == settings["imitation_updates"]:
                    emit({"event": "rule_imitation", "imitation_env_steps": imitation_env_steps,
                          "imitation_updates": imitation_updates, "decision_mse": float(loss.detach()),
                          "teacher": "executed_Boids", "SAC_updates": sac.updates})

        if not resume and settings.get('validate_initial', False):
            measured = validate(sac.actor, settings, 0)
            measured['event'] = 'initial_validation'
            measured.update(initialization_phase="after_behavior_cloning" if imitation_updates else "random_initialization",
                            BC_updates=imitation_updates, BC_env_steps=imitation_env_steps, SAC_updates=sac.updates)
            with (out/'initial_validation.json').open('w', encoding='utf8') as output:
                json.dump(measured, output, allow_nan=False)
            emit({key:value for key,value in measured.items() if key != 'records'})
            save(out/'initial.pt', include_replay=False, inference_only=True)

        losses = {}
        emit({"event": "rl_phase_start", "step": step, "BC_updates": imitation_updates,
              "BC_env_steps": imitation_env_steps, "SAC_updates": sac.updates,
              "teacher_loss_during_rl": False, "observation_schema": sac.actor.observation_schema})
        collector = None
        stopping_reason = "budget_exhausted"
        try:
            if min(settings["workers"], settings["worlds"]) >= 2:
                from .collectors import ProcessCollector
                collector = ProcessCollector(settings, rng, sac.actor, episode_id)
            while step < settings["steps"]:
                if observer is not None and step % settings["log_every"] == 0:
                    observer("boundary", sac, settings, step, out, None)
                previous_step = step
                stop_for_plateau = False
                if collector is not None:
                    transitions = collector.batch(step, settings["steps"] - step)
                    episode_id = collector.episodes_started
                else:
                    slot_index = step % len(slots)
                    slot = slots[slot_index]
                    if slot is None:
                        slot = _factory(settings, rng, episode_id, step)
                        episode_id += 1
                        slots[slot_index] = slot
                    world = slot["world"]
                    _continue_training_coalition(slot)
                    packed = pack_observation(observe(world, mode=settings["policy_mode"], schema=settings['observation_schema']))
                    if step < settings["warmup"]:
                        joint = rng.uniform(-1.0, 1.0, (world.n_usv, 3)).astype(np.float32)
                        joint[:, 2] = 0.5 * (joint[:, 2] + 1.0)
                    else:
                        joint = sac.actor.behavior(packed, explore=True)
                    if settings["policy_mode"] == "sac":
                        joint[:, 2] = 1.0
                    record_policy_weights(slot, joint[:, 2])
                    rewards = world.step(actions_from_joint(packed, joint, settings["policy_mode"], observation_schema=settings['observation_schema']))
                    slot["return"] += float(np.mean(rewards))
                    slot["steps"] += 1
                    _continue_training_coalition(slot)
                    successor = pack_observation(observe(world, mode=settings["policy_mode"], schema=settings['observation_schema']))
                    transitions = [{"state": packed, "joint": joint, "rewards": rewards,
                                    "successor": successor, "terminal": bool(world.done),
                                    "record": _episode_record(slot, step + 1), "n_usv": world.n_usv,
                                    "L_agi": slot["L_agi"], "mode": slot["mode"]}]
                    if world.done:
                        slots[slot_index] = None
                # One counter increment per real World.step, not per worker
                # round or per vessel. Update frequency retains that unit.
                for transition in transitions:
                    if not np.isfinite(transition["rewards"]).all() or not np.isfinite(transition["successor"]).all():
                        raise FloatingPointError(f"Nonfinite physical transition at step {step}")
                    replay_vessel_insertions += add_collected_transition(replay, transition)
                    vessel_transitions += transition["n_usv"]
                    step += 1
                    if transition["terminal"]:
                        emit(transition["record"])
                    if step >= settings["warmup"] and replay.size >= settings["batch_size"] and step % settings["update_every"] == 0:
                        for _ in range(settings["updates_per_step"]):
                            losses = sac.update(replay.sample(settings["batch_size"], rng, sac.device))
                        if not all(math.isfinite(value) for value in losses.values()):
                            raise FloatingPointError(f"Nonfinite SAC update at step {step}")
                # Snapshots and validation occur only after consuming the
                # whole physical batch: no executed transitions are omitted.
                if step // settings["log_every"] != previous_step // settings["log_every"] or step == settings["steps"]:
                    emit({"event": "progress", "step": step, "SAC_updates": sac.updates,
                          "vessel_transitions": vessel_transitions, "replay_size": replay.size,
                          "replay_vessel_insertions": replay_vessel_insertions,
                          "L_agi": transition["L_agi"], "mode": transition["mode"],
                          "theta_mean": float(np.concatenate([row["joint"][:, 2] for row in transitions]).mean()),
                          "physics_batch_worlds": len(transitions),
                          "elapsed_wall_s": monotonic() - started, **losses})
                interval = settings["validation_every"]
                if interval and (step // interval != previous_step // interval or step == settings["steps"]):
                    # Persist replay/optimizers before potentially long validation.
                    # A restart can recover this exact learner state even if an
                    # evaluation process is interrupted; rollout restart is explicit.
                    save()
                    measured = validate(sac.actor, settings, step)
                    measured.update(SAC_updates=sac.updates, BC_updates=imitation_updates)
                    compact = {key: value for key, value in measured.items() if key != "records"}
                    eligible_previous = [row for row in validations if row.get("final_curriculum", False)]
                    best_previous = max((_validation_rank(row) for row in eligible_previous), default=None)
                    validations.append(compact)
                    plateau = empirical_plateau(validations, settings)
                    measured["empirical_plateau"] = plateau
                    with (out / "validation.jsonl").open("a", encoding="utf-8") as output:
                        output.write(json.dumps(measured, ensure_ascii=False, allow_nan=False) + "\n")
                    emit({**compact, "empirical_plateau": plateau})
                    checkpoint_directory = out / "checkpoints"
                    checkpoint_directory.mkdir(exist_ok=True)
                    save(checkpoint_directory / f"validation_{step:09d}.pt", include_replay=False, inference_only=True)
                    if observer is not None:
                        observer("validation", sac, settings, step, out, measured)
                    if compact["final_curriculum"] and (best_previous is None or _validation_rank(compact) > best_previous):
                        save(out / "best.pt", include_replay=False, inference_only=True)
                    elif not compact["final_curriculum"]:
                        save(out / "preliminary.pt", include_replay=False, inference_only=True)
                    if plateau["met"]:
                        eligible = [row for row in validations if row.get("final_curriculum", False)]
                        winner = max(eligible[-settings["plateau_window"]:], key=_validation_rank)
                        if stable_selection is None or _validation_rank(winner) > _validation_rank(stable_selection["validation"]):
                            stable_selection = {"checkpoint": "stable_best.pt", "validation": winner,
                                                "plateau_window": plateau, "criterion": "success, fewer collisions, shorter successful time"}
                            shutil.copyfile(checkpoint_directory / f"validation_{winner['step']:09d}.pt", out / "stable_best.pt")
                            (out / "selection.json").write_text(json.dumps(stable_selection, indent=2) + "\n", encoding="utf-8")
                        stop_for_plateau = bool(settings["early_stop_plateau"])
                interval = settings["checkpoint_every"]
                if interval and step // interval != previous_step // interval:
                    save()
                if stop_for_plateau:
                    stopping_reason = "empirical_plateau_criterion"
                    break
            if collector is not None:
                for record in collector.unfinished_records(step):
                    emit(record)
            else:
                for slot in slots:
                    if slot is not None:
                        emit(_episode_record(slot, step, "budget_boundary"))
        finally:
            if collector is not None:
                collector.close()
        save()
        plateau = empirical_plateau(validations, settings)
        summary = {"event": "finish", "step": step, "SAC_updates": sac.updates,
                   "policy_mode": settings["policy_mode"], "target_entropy": sac.target_entropy,
                   "vessel_transitions": vessel_transitions, "episodes_started": episode_id,
                   "replay_vessel_insertions": replay_vessel_insertions,
                   "imitation_env_steps": imitation_env_steps, "imitation_updates": imitation_updates,
                   "bc_updates": imitation_updates, "observation_contract": sac.actor.spec.metadata(),
                   "bc_env_steps": imitation_env_steps, "foundation_version": "v1.2-foundation",
                   "experiment_role": settings["experiment_role"], "library_evidence": settings.get("library_evidence"),
                   "run_origin_sha256": _json_digest(run_origin), "resume_chain": resume_chain,
                   "wall_seconds": monotonic() - started, "checkpoint": checkpoint_path.name,
                   "validation_history": validations, "empirical_plateau": plateau,
                   "stable_selection": stable_selection,
                   "selected_checkpoint": "stable_best.pt" if stable_selection else "best.pt" if any(row.get("final_curriculum", False) for row in validations) else "lower.pt",
                   "stopping_reason": stopping_reason, "physical_workers": min(settings["workers"], settings["worlds"]),
                   "convergence_proven": False}
        emit(summary)
        if observer is not None:
            observer("finished", sac, settings, step, out, summary)
        (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--train-library", type=str)
    parser.add_argument("--dev-library", type=str)
    parser.add_argument("--experiment-role", choices=("main", "pilot"))
    for name in ("seed", "steps", "threads", "batch-size", "capacity", "warmup", "worlds", "workers",
                 "update-every", "updates-per-step", "checkpoint-every", "log-every",
                 "validation-every", "validation-episodes", "imitation-steps", "imitation-updates", "plateau-window"):
        parser.add_argument("--" + name, type=int)
    parser.add_argument("--device", choices=("cpu", "cuda", "cuda:0", "auto"))
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--cuda-memory-fraction", type=float)
    parser.add_argument("--policy-mode", choices=("fusion", "sac"))
    parser.add_argument("--observation-schema", type=str)
    parser.add_argument("--initial-alpha", type=float)
    parser.add_argument("--initial-log-std", type=float)
    parser.add_argument("--early-stop-plateau", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--mission-training", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--no-replay-checkpoint", action="store_true")
    args = parser.parse_args()
    config = {}
    if args.config:
        text = args.config.read_text(encoding="utf-8")
        if args.config.suffix.lower() in (".yaml", ".yml"):
            import yaml
            config = yaml.safe_load(text)
        else:
            config = json.loads(text)
        if "lower" in config:
            config = config["lower"]
    config.update({key: value for key, value in vars(args).items()
                   if key not in ("config", "out", "resume", "no_replay_checkpoint") and value is not None})
    if args.no_replay_checkpoint:
        config["save_replay"] = False
    print(json.dumps(train(config, args.out, args.resume), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
