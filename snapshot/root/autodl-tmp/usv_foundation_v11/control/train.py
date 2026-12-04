"""Genuine shared SAC training for the independent foundation environment.

Optional rule imitation initializes the Decision network from executed Boids
rollouts. It is explicitly logged and followed by off-policy SAC; it is never
reported as reinforcement-learning updates or as independent validation data.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from .constants import BOIDS_FEATURES, EGO_DIM, NEIGHBOR_DIM
from .controller import FusionController
from .features import observe
from .sac import (BOIDS_END, CHECKPOINT_FORMAT, OBS_DIM, WIDTH, SharedSAC,
                  fuse_actions, pack_observation, read_checkpoint)


MODES = ("linear", "circle", "sine", "apf", "bearing")
DEFAULTS = {
    "seed": 41, "steps": 200000, "device": "cpu", "threads": 2, "policy_mode": "fusion",
    "batch_size": 256, "capacity": 120000, "warmup": 1024,
    "update_every": 1, "updates_per_step": 1, "learning_rate": 1e-4,
    "gamma": 0.99, "tau": 0.005, "grad_clip": 10.0,
    "theta_init": 0.5, "trim_action": -1.0 / 3.0, "theta_noise": "gaussian",
    "initial_adapter_log_std": -1.0, "initial_adapter_alpha": 0.1,
    "adapter_target_entropy": -0.5, "decision_target_entropy": -2.0,
    "initial_alpha": 1.0, "initial_log_std": 0.0,
    "worlds": 8, "workers": 8, "horizon": 420.0, "difficulty": None,
    "agility_start": 0.35, "agility_end": 1.0, "agility_jitter": 0.05,
    "curriculum_steps": None, "checkpoint_every": 10000, "save_replay": True,
    "log_every": 250, "validation_every": 10000, "validation_episodes": 60,
    "validation_workers": 1,
    "validation_difficulties": ["low", "medium", "high"],
    "validation_horizon": 420.0, "imitation_steps": 0, "imitation_updates": 0,
    "plateau_window": 5, "plateau_success_threshold": 0.8,
    "plateau_max_collision_rate": 0.05, "plateau_success_span": 0.05,
    "plateau_return_rtol": 0.05, "plateau_time_rtol": 0.08,
    "early_stop_plateau": False,
    "world_config": {},
}


class Replay:
    def __init__(self, capacity):
        self.capacity = int(capacity)
        self.state = np.empty((self.capacity, OBS_DIM), dtype=np.float32)
        self.action = np.empty((self.capacity, 3), dtype=np.float32)
        self.reward = np.empty((self.capacity, 1), dtype=np.float32)
        self.successor = np.empty((self.capacity, OBS_DIM), dtype=np.float32)
        self.terminal = np.empty((self.capacity, 1), dtype=np.float32)
        self.size, self.cursor = 0, 0

    def add(self, state, action, reward, successor, terminal):
        count = len(state)
        if count > self.capacity:
            raise ValueError("Replay capacity is smaller than one fleet transition")
        indices = (self.cursor + np.arange(count)) % self.capacity
        self.state[indices], self.action[indices] = state, action
        self.reward[indices, 0] = reward
        self.successor[indices], self.terminal[indices] = successor, float(terminal)
        self.cursor = int((self.cursor + count) % self.capacity)
        self.size = min(self.capacity, self.size + count)

    def sample(self, count, rng, device):
        indices = rng.integers(0, self.size, size=count)
        return tuple(torch.as_tensor(array[indices], device=device) for array in
                     (self.state, self.action, self.reward, self.successor, self.terminal))

    def state_dict(self):
        # Tensors keep checkpoints compatible with torch.load(weights_only=True).
        return {"capacity": self.capacity, "size": self.size, "cursor": self.cursor,
                **{key: torch.from_numpy(getattr(self, key)[:self.size].copy())
                   for key in ("state", "action", "reward", "successor", "terminal")}}

    def restore(self, data):
        if self.capacity != data["capacity"]:
            raise ValueError("Replay capacity must match the resumed checkpoint")
        self.size, self.cursor = int(data["size"]), int(data["cursor"])
        for key in ("state", "action", "reward", "successor", "terminal"):
            getattr(self, key)[:self.size] = data[key].cpu().numpy()


def _factory(settings, rng, episode_id, step, *, validation=False):
    from env.scenarios import EVAL_SEED_START, EVAL_SEED_STOP, DEV_SEED_START, DEV_SEED_STOP, generate_scene
    from env.world import World
    if validation:
        size = 3 + episode_id % 4
        n_targets = 1
        mode = MODES[(episode_id // 4) % len(MODES)]
        tiers = settings["validation_difficulties"]
        difficulty = tiers[(episode_id // 4) % len(tiers)]
        # Paired independent development conditions are identical for all
        # training seeds. This reservation is rejected by training sampling.
        seed = int(DEV_SEED_START + 1000 + episode_id)
        agility = settings["agility_end"]
        split = "validation"
        horizon = settings["validation_horizon"]
    else:
        mixed = episode_id % 5 == 4
        size, n_targets = (6, 2) if mixed else (3 + episode_id % 5, 1)
        mode = MODES[(episode_id // 5) % len(MODES)]
        seed = int(rng.integers(0, 2**31 - 1))
        while (EVAL_SEED_START <= seed < EVAL_SEED_STOP or DEV_SEED_START <= seed < DEV_SEED_STOP
               or 8_100_000 <= seed < 8_160_000):
            seed = int(rng.integers(0, 2**31 - 1))
        budget = settings["curriculum_steps"] or settings["steps"]
        stage = min(3, 4 * step // budget)
        center = settings["agility_start"] + stage * (settings["agility_end"] - settings["agility_start"]) / 3.0
        jitter = min(settings["agility_jitter"], center * 0.5)
        agility = float(rng.uniform(center - jitter, center + jitter))
        split, horizon = "train", settings["horizon"]
        difficulty = settings["difficulty"]
    scene = generate_scene(size, n_targets, seed, split=split, difficulty=difficulty)
    # The generator owns mode-specific parameters. Overwriting just mode here
    # would create inactive/missing fields and change the declared motion.
    mode = scene['targets'][0]['mode']
    scene["initial_assignments"] = [0] * size if n_targets == 1 else [0, 0, 0, -1, -1, -1]
    config = {**settings["world_config"], "horizon": horizon, "L_agi": agility}
    world = World(scene, config=config)
    return {"world": world, "episode_id": episode_id, "seed": seed, "mode": mode,
            "L_agi": agility, "difficulty": scene["design"]["difficulty"],
            "return": 0.0, "steps": 0, "mixed": n_targets > 1}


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
    return {"event": event, "step": step, "episode_id": slot["episode_id"],
            "scenario_seed": slot["seed"], "mode": slot["mode"], "L_agi": slot["L_agi"],
            "difficulty": slot["difficulty"],
            "n_usv": world.n_usv, "n_targets": world.n_targets, "return": slot["return"],
            "policy_steps": slot["steps"], "elapsed_s": float(world.time), "reason": world.reason,
            "terminal": bool(world.done), "confirmed": int(world.confirmed.sum()),
            "safety_interventions": int(world.safety_filter.interventions),
            "fusion_weight_mean": (slot['theta_sum'] / slot['theta_count']) if slot.get('theta_count', 0) else None,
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
                slot['theta_sum'] = slot.get('theta_sum', 0.) + float(details['theta'].sum())
                slot['theta_count'] = slot.get('theta_count', 0) + details['theta'].size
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
              "completion_time_stability": bool(time_span is not None and time_span <= settings["plateau_time_rtol"])}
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


def train(config, out, resume=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint_path, log_path = out / "lower.pt", out / "train.jsonl"
    restored = read_checkpoint(resume, memory_map=False) if resume else None
    if restored and restored.get('checkpoint_kind') == 'inference_only':
        raise ValueError('Resume from lower.pt: selected policy snapshots intentionally omit optimizers/replay')
    settings = {**DEFAULTS, **(restored["config"] if restored else {}), **config}
    if settings["policy_mode"] not in ("fusion", "sac"):
        raise ValueError("policy_mode must be fusion or sac")
    settings["baseline"] = "SAC" if settings["policy_mode"] == "sac" else "ARBoids"
    if settings["device"] == "auto":
        settings["device"] = "cuda:0" if torch.cuda.is_available() else "cpu"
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
    if not resume and (checkpoint_path.exists() or log_path.exists()):
        raise FileExistsError("Use a new output directory or an explicit --resume checkpoint")
    torch.set_num_threads(int(settings["threads"]))
    torch.manual_seed(int(settings["seed"]))
    rng = np.random.default_rng(int(settings["seed"]))
    sac = SharedSAC(settings)
    replay = Replay(settings["capacity"])
    step, episode_id, vessel_transitions = 0, 0, 0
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
        imitation_env_steps = int(restored.get("imitation_env_steps", 0))
        imitation_updates = int(restored.get("imitation_updates", 0))
        validations = restored.get("validation_history", [])
        stable_selection = restored.get("stable_selection")
        if settings["steps"] <= step:
            raise ValueError("Resumed total step budget must exceed the saved step")
    slots = [None] * settings["worlds"]
    started = monotonic()
    (out / "config.json").write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with log_path.open("a" if resume else "w", encoding="utf-8", buffering=1) as log:
        def emit(record):
            log.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

        def save(path=checkpoint_path, include_replay=None, inference_only=False):
            use_replay = settings["save_replay"] if include_replay is None else include_replay
            learning_state = sac.training_state()
            if inference_only:
                learning_state = {key: learning_state[key] for key in (
                    'actor', 'actor_config', 'policy_distribution', 'policy_mode',
                    'updates', 'target_entropy', 'decision_target_entropy', 'adapter_target_entropy')}
            state = {"format": CHECKPOINT_FORMAT, "observation_dims": [EGO_DIM, BOIDS_FEATURES, NEIGHBOR_DIM],
                     "width": WIDTH, "training": learning_state, "config": settings,
                     "checkpoint_kind": 'inference_only' if inference_only else 'full_training_state',
                     "step": step, "episodes_started": episode_id, "vessel_transitions": vessel_transitions,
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
              "physical_workers": min(settings["workers"], settings["worlds"]),
              "worker_threads": 1, "learner_threads": settings["threads"]})

        if not resume and settings["imitation_steps"]:
            slot = None
            for index in range(int(settings["imitation_steps"])):
                if slot is None:
                    imitation_stage = int((settings['curriculum_steps'] or settings['steps']) * index / max(1, settings['imitation_steps'] - 1)) if settings.get('imitation_full_curriculum', False) else 0
                    slot = _factory(settings, rng, episode_id, imitation_stage)
                    episode_id += 1
                world = slot["world"]
                _continue_training_coalition(slot)
                packed = pack_observation(observe(world))
                boids = packed[:, EGO_DIM:BOIDS_END].copy()
                # a_DRL == a_Boids gives exactly the executed teacher thrust
                # for every sampled lambda. Cover its full interval so critic
                # prefill does not spuriously identify all good returns with 0.
                joint = np.column_stack((boids, rng.uniform(0., 1., world.n_usv).astype(np.float32)))
                if settings["policy_mode"] == "sac":
                    joint[:, 2] = 1.0
                slot['theta_sum'] = slot.get('theta_sum', 0.) + float(joint[:, 2].sum())
                slot['theta_count'] = slot.get('theta_count', 0) + len(joint)
                reward = world.step(boids)
                _continue_training_coalition(slot)
                replay.add(packed, joint, reward, pack_observation(observe(world)), world.done)
                vessel_transitions += world.n_usv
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
            with (out/'initial_validation.json').open('w', encoding='utf8') as output:
                json.dump(measured, output, allow_nan=False)
            emit({key:value for key,value in measured.items() if key != 'records'})
            save(out/'initial.pt', include_replay=False, inference_only=True)

        losses = {}
        collector = None
        stopping_reason = "budget_exhausted"
        try:
            if min(settings["workers"], settings["worlds"]) >= 2:
                from .collectors import ProcessCollector
                collector = ProcessCollector(settings, rng, sac.actor, episode_id)
            while step < settings["steps"]:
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
                    packed = pack_observation(observe(world))
                    if step < settings["warmup"]:
                        joint = rng.uniform(-1.0, 1.0, (world.n_usv, 3)).astype(np.float32)
                        joint[:, 2] = 0.5 * (joint[:, 2] + 1.0)
                    else:
                        joint = sac.actor.behavior(packed, explore=True)
                    if settings["policy_mode"] == "sac":
                        joint[:, 2] = 1.0
                    slot['theta_sum'] = slot.get('theta_sum', 0.) + float(joint[:, 2].sum())
                    slot['theta_count'] = slot.get('theta_count', 0) + len(joint)
                    rewards = world.step(fuse_actions(packed[:, EGO_DIM:BOIDS_END], joint))
                    slot["return"] += float(np.mean(rewards))
                    slot["steps"] += 1
                    _continue_training_coalition(slot)
                    successor = pack_observation(observe(world))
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
                    replay.add(transition["state"], transition["joint"], transition["rewards"],
                               transition["successor"], transition["terminal"])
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
                   "imitation_env_steps": imitation_env_steps, "imitation_updates": imitation_updates,
                   "wall_seconds": monotonic() - started, "checkpoint": checkpoint_path.name,
                   "validation_history": validations, "empirical_plateau": plateau,
                   "stable_selection": stable_selection,
                   "selected_checkpoint": "stable_best.pt" if stable_selection else "best.pt" if any(row.get("final_curriculum", False) for row in validations) else "lower.pt",
                   "stopping_reason": stopping_reason, "physical_workers": min(settings["workers"], settings["worlds"]),
                   "convergence_proven": False}
        emit(summary)
        (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    for name in ("seed", "steps", "threads", "batch-size", "capacity", "warmup", "worlds", "workers",
                 "update-every", "updates-per-step", "checkpoint-every", "log-every",
                 "validation-every", "validation-episodes", "imitation-steps", "imitation-updates", "plateau-window"):
        parser.add_argument("--" + name, type=int)
    parser.add_argument("--device", choices=("cpu", "cuda", "cuda:0", "auto"))
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--policy-mode", choices=("fusion", "sac"))
    parser.add_argument("--initial-alpha", type=float)
    parser.add_argument("--initial-log-std", type=float)
    parser.add_argument("--early-stop-plateau", action=argparse.BooleanOptionalAction, default=None)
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
