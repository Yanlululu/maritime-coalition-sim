"""Shared-policy SAC trainer for simulated APF marine observation.

Adapted from ARBoids train/train.py and train/policy/SAC.py (Apache-2.0).
Four locally simulated teams take turns collecting transitions in one process.
No model for elapsed time or sampling completion is used in replay collection.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .lower import (
    BOIDS_END, BOIDS_FEATURES, CHECKPOINT_FORMAT, EGO_DIM, NEIGHBOR_DIM, OBS_DIM,
    WIDTH, SharedSAC, fuse_actions, pack_observation, read_checkpoint,
)
from .world import World


DEFAULTS = {
    "seed": 42,
    "steps": 4000,
    "warmup": 128,
    "batch_size": 64,
    "capacity": 32768,
    "horizon": 130.0,
    "agility_start": 0.25,
    "agility_end": 1.0,
    "agility_jitter": 0.25,
    "curriculum_steps": None,
    "device": "cpu",
    "threads": 1,
    "update_every": 2,
    "learning_rate": 1.0e-4,
    "gamma": 0.99,
    "tau": 0.005,
    "grad_clip": 10.0,
    "theta_init": 0.5,
    "trim_action": 0.0,
    "theta_noise": "uniform",
    "log_every": 100,
    "checkpoint_every": 0,
}


class Replay:
    """A bounded ring of individual transitions storing the applied joint action."""

    def __init__(self, capacity: int) -> None:
        self.rows = np.empty((capacity, 2 * OBS_DIM + 5), dtype=np.float32)
        self.size = 0
        self.cursor = 0

    def add(
        self,
        state: np.ndarray,
        joint: np.ndarray,
        reward: np.ndarray,
        successor: np.ndarray,
        terminal: bool,
    ) -> None:
        count = len(state)
        rows = (self.cursor + np.arange(count)) % len(self.rows)
        self.rows[rows, :OBS_DIM] = state
        self.rows[rows, OBS_DIM:OBS_DIM + 3] = joint
        self.rows[rows, OBS_DIM + 3] = reward
        self.rows[rows, OBS_DIM + 4:-1] = successor
        self.rows[rows, -1] = terminal
        self.cursor = (self.cursor + count) % len(self.rows)
        self.size = min(self.size + count, len(self.rows))

    def sample(self, batch_size: int, rng: np.random.Generator, device: torch.device) -> tuple:
        indices = rng.integers(0, self.size, size=batch_size)
        batch = torch.from_numpy(self.rows[indices]).to(device)
        return (
            batch[:, :OBS_DIM], batch[:, OBS_DIM:OBS_DIM + 3],
            batch[:, OBS_DIM + 3:OBS_DIM + 4], batch[:, OBS_DIM + 4:-1], batch[:, -1:],
        )

    def state_dict(self) -> dict:
        return {"rows": torch.from_numpy(self.rows[:self.size]), "cursor": self.cursor}

    def restore(self, state: dict) -> None:
        rows = state["rows"].numpy()
        self.size = len(rows)
        self.cursor = state["cursor"]
        self.rows[:self.size] = rows


@dataclass
class Rollout:
    world: World
    scenario_seed: int
    size: int
    agility: float
    start_step: int
    episode_id: int
    mean_return: float = 0.0
    world_steps: int = 0

    def record(self, reason: str, global_step: int) -> dict:
        return {
            "record": "rollout", "episode": self.episode_id, "scenario_seed": self.scenario_seed,
            "size": self.size, "L_agi": self.agility, "start_step": self.start_step,
            "step": global_step, "world_steps": self.world_steps,
            "simulation_seconds": float(self.world.time), "team_mean_return": self.mean_return,
            "terminal": bool(self.world.done), "reason": reason,
        }


def train_lower(config: dict, out: Path) -> dict:
    """Train and checkpoint. With resume, steps is the new total interaction budget.

    A resumed run keeps replay, optimizer state and random generators. It starts
    fresh seeded worlds when the previous run ended during a survey. Incomplete
    rollouts are logged separately and retain their true nonterminal bootstrap.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out / "lower.pt"
    log_path = out / "lower_train.jsonl"
    config = dict(config)
    resume = config.pop("resume", None)
    restored = read_checkpoint(checkpoint_path if resume is True else resume, memory_map=False) if resume else None
    settings = {**DEFAULTS, **(restored["config"] if restored else {}), **config}
    unknown = settings.keys() - DEFAULTS.keys()
    if unknown:
        raise ValueError(f"Unknown lower training configuration keys: {sorted(unknown)}")
    for key in ("steps", "batch_size", "capacity", "threads", "update_every", "log_every"):
        if int(settings[key]) != settings[key] or settings[key] < 1:
            raise ValueError(f"{key} must be a positive integer.")
    if settings["capacity"] < max(6, settings["batch_size"]):
        raise ValueError("Replay capacity must accommodate a six-vessel step and a minibatch.")
    if settings["warmup"] < 0 or settings["checkpoint_every"] < 0 or settings["horizon"] <= 0:
        raise ValueError("Invalid warmup, checkpoint interval or episode horizon.")
    if not 0 < settings["agility_start"] <= settings["agility_end"]:
        raise ValueError("Use positive, nondecreasing drift multipliers.")
    if settings["agility_jitter"] < 0:
        raise ValueError("agility_jitter is a nonnegative uniform half-width.")
    if not 0 < settings["tau"] <= 1 or not 0 <= settings["gamma"] <= 1:
        raise ValueError("SAC discount and Polyak update fractions must lie in [0,1].")
    torch.set_num_threads(settings["threads"])
    torch.manual_seed(settings["seed"])
    rng = np.random.default_rng(settings["seed"])
    sac = SharedSAC(settings)
    replay = Replay(settings["capacity"])
    step = 0
    episode_count = 0
    transitions = 0
    if restored:
        if settings["capacity"] != restored["config"]["capacity"]:
            raise ValueError("Use the checkpoint's replay capacity when resuming.")
        step = restored["step"]
        if settings["steps"] <= step:
            raise ValueError(f"Resume requires a total step budget above {step}.")
        sac.restore(restored["training"])
        replay.restore(restored["replay"])
        episode_count = restored["episodes_started"]
        transitions = restored["vessel_transitions"]
        rng.bit_generator.state = restored["numpy_rng"]
        torch.set_rng_state(restored["torch_cpu_rng"])
        if sac.device.type == "cuda" and restored["torch_device_rng"] is not None:
            torch.cuda.set_rng_state(restored["torch_device_rng"], device=sac.device)
        del restored

    budget = settings["steps"]
    curriculum_steps = settings["curriculum_steps"] or budget
    if curriculum_steps <= 0:
        raise ValueError("curriculum_steps must be positive.")
    slots: list[Rollout | None] = [None] * 5
    previous_stage = -1
    started = monotonic()
    last_losses: dict = {}
    log_mode = "a" if resume and log_path.exists() else "w"
    with log_path.open(log_mode, encoding="utf-8", buffering=1) as stream:
        def emit(record: dict) -> None:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

        def save() -> None:
            state = {
                "format": CHECKPOINT_FORMAT, "observation_dims": [EGO_DIM, BOIDS_FEATURES, NEIGHBOR_DIM],
                "width": WIDTH, "training": sac.training_state(), "config": settings, "step": step,
                "episodes_started": episode_count, "vessel_transitions": transitions,
                "numpy_rng": rng.bit_generator.state, "torch_cpu_rng": torch.get_rng_state(),
                "torch_device_rng": torch.cuda.get_rng_state(sac.device) if sac.device.type == "cuda" else None,
                "replay": replay.state_dict(),
            }
            temporary = checkpoint_path.with_suffix(".pt.tmp")
            torch.save(state, temporary)
            os.replace(temporary, checkpoint_path)

        emit({"record": "resume" if resume else "start", "step": step, "width": WIDTH,
              "settings": settings, "target_entropy": sac.target_entropy,
              "torch": str(torch.__version__), "numpy": str(np.__version__)})
        while step < budget:
            stage = min(3, (4 * step) // curriculum_steps)
            previous_stage = stage
            # Curriculum changes only newly reset episodes, as in upstream.
            slot = step % 5
            episode = slots[slot]
            if episode is None:
                size = 3 + slot if slot < 4 else 6
                scenario_seed = int(rng.integers(0, 2**31))
                center = settings["agility_start"] + stage * (settings["agility_end"] - settings["agility_start"]) / 3
                half_width = min(settings["agility_jitter"], center)
                agility = float(rng.uniform(max(np.finfo(float).eps, center - half_width), center + half_width))
                world = World(size, 1 if slot < 4 else 2, scenario_seed, agility=agility, horizon=settings["horizon"])
                if slot == 4:
                    # A training coalition plus three idle vessels; all actions
                    # still pass through the same learned Actor and fusion.
                    target = int(np.argmin(np.linalg.norm(world.state[:3, None, :2] - world.target_pos, axis=2).sum(axis=0)))
                    assignment = np.full(world.n_usv, -1, dtype=np.int64)
                    assignment[:3] = target
                    world.set_assignments(assignment)
                episode_count += 1
                episode = Rollout(world, scenario_seed, size, agility, step, episode_count)
                slots[slot] = episode
            world = episode.world
            if slot == 4 and not world.done and np.all(world.assignments < 0):
                pending = np.flatnonzero(~world.confirmed)
                if len(pending):
                    target = int(pending[0])
                    nearest = np.argsort(np.linalg.norm(world.state[:, :2] - world.target_pos[target], axis=1))[:3]
                    assignment = np.full(world.n_usv, -1, dtype=np.int64)
                    assignment[nearest] = target
                    world.set_assignments(assignment)
            packed = pack_observation(world.observation())
            if step < settings["warmup"]:
                joint = rng.uniform(-1.0, 1.0, size=(episode.size, 3)).astype(np.float32)
                joint[:, 2] = 0.5 * (joint[:, 2] + 1.0)
            else:
                joint = sac.actor.behavior(packed, explore=True)
            thrust = fuse_actions(packed[:, EGO_DIM:BOIDS_END], joint)
            reward = np.asarray(world.step(thrust), dtype=np.float32)
            successor = pack_observation(world.observation())
            if not (np.isfinite(reward).all() and np.isfinite(successor).all()):
                raise FloatingPointError(f"Non-finite transition at step {step}, scenario {episode.scenario_seed}.")
            replay.add(packed, joint, reward, successor, bool(world.done))
            transitions += episode.size
            episode.mean_return += float(reward.mean())
            episode.world_steps += 1
            step += 1
            if world.done:
                emit(episode.record(world.reason, step))
                slots[slot] = None
            if step >= settings["warmup"] and replay.size >= settings["batch_size"] and step % settings["update_every"] == 0:
                batch = replay.sample(settings["batch_size"], rng, sac.device)
                last_losses = sac.update(batch)
                if not all(math.isfinite(value) for value in last_losses.values()):
                    raise FloatingPointError(f"Non-finite SAC update at world step {step}.")
            if step % settings["log_every"] == 0 or step == budget:
                emit({"record": "progress", "step": step, "stage": int(stage),
                      "L_agi": episode.agility, "updates": sac.updates, "replay_size": replay.size,
                      "vessel_transitions": transitions, "elapsed_seconds": monotonic() - started,
                      "behavior_theta_mean": float(joint[:, 2].mean()), **last_losses})
            interval = settings["checkpoint_every"]
            if interval and step % interval == 0 and step < budget:
                save()
        for active in slots:
            if active is not None:
                emit(active.record("budget_boundary", step))
        save()
        summary = {
            "record": "finish", "step": step, "updates": sac.updates,
            "vessel_transitions": transitions, "episodes_started": episode_count,
            "checkpoint": checkpoint_path.name, "elapsed_seconds": monotonic() - started,
        }
        emit(summary)
    return summary
