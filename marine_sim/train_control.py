"""Train a fleet-shared cruise-speed actor on the pinned WAM-V simulation."""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector

from third_party.arboids.train import policy
from third_party.arboids.train.envs.modules import WAMV
from third_party.arboids.train.policy import networks

from .control import (
    ACTION_DIM, DEFAULT_CHECKPOINT, FEATURE_DIMS, FORCE_LIMIT_N, HIDDEN, ROOT,
    SCHEMA, actor_actions, observation, projected_command,
)

# The original SAC module uses an absolute import of its own policy.networks.
with patch.dict(sys.modules, {"policy": policy, "policy.networks": networks}):
    from third_party.arboids.train.policy.SAC import ReplayBuffer, SAC


BATCH_SIZE = 32
EPISODE_TICKS = 80
TRAIN_REFERENCES = (0.0, 0.15, 0.35, 0.55, 0.8, 1.2, 1.6)
SPEED_ERROR_UNIT_M_S = 0.08
SOURCE_REVISION = "67bfd8577c94b1e3a52deca4e77006eba1739c82"


class CompactReplay(ReplayBuffer):
    """Use the original store and sample methods with bounded float32 storage."""

    def __init__(self, capacity, state_dim=sum(FEATURE_DIMS) + 2):
        self.max_size = capacity
        self.size = self.count = 0
        self.s = np.empty((capacity, state_dim), dtype=np.float32)
        self.s_ = np.empty_like(self.s)
        self.a = np.empty((capacity, ACTION_DIM), dtype=np.float32)
        self.r = np.empty(capacity, dtype=np.float32)
        self.dw = np.empty(capacity, dtype=np.float32)


class CruisePair:
    def __init__(self, reference, initial_speeds):
        self.references = np.full(len(initial_speeds), reference)
        self.previous = np.zeros(len(initial_speeds))
        self.models = []
        for i, speed in enumerate(initial_speeds):
            model = WAMV()
            model.init_velocity_r = np.array([speed, 0.0, 0.0])
            model.reset(np.array([0.0, 10.0 * i]), 0.0)
            self.models.append(model)

    def speeds(self):
        # Each plant starts with heading zero. Equal left and right inputs give
        # zero turning moment, so world x is the preassigned cruise direction.
        return np.array([model.velocity[0] for model in self.models])

    def state(self):
        speeds = self.speeds()
        group = (speeds.sum() - speeds) / (len(speeds) - 1)
        return observation(self.references, speeds, group, self.previous)

    def step(self, command):
        for model, value in zip(self.models, command):
            symmetric_thrust = FORCE_LIMIT_N * float(value)
            model.step((symmetric_thrust, symmetric_thrust))
            model.update_velocity()
        error = np.abs(self.references - self.speeds())
        reward = -error / SPEED_ERROR_UNIT_M_S - 0.02 * np.square(command - self.previous)
        self.previous = np.array(command, copy=True)
        return error, reward


def heldout_evaluation(actor):
    """Pair each deterministic actor rollout with the alignment rule on identical plants."""
    cases = (
        (0.25, (1.35, 0.75)), (0.65, (0.0, 1.30)),
        (1.05, (0.15, 0.45)), (1.45, (0.85, 1.25)),
    )
    rows = []
    for reference, initial in cases:
        row = {"reference_m_s": reference, "initial_m_s": list(initial)}
        for mode in ("learned", "rule"):
            pair = CruisePair(reference, initial)
            errors = []
            gates = []
            for _ in range(EPISODE_TICKS):
                features, rule = pair.state()
                command = rule
                if mode == "learned":
                    raw = actor_actions(actor, features, deterministic=True)
                    command, gate, _ = projected_command(raw, rule)
                    gates.extend(gate)
                error, _ = pair.step(command)
                errors.extend(error)
            row[f"{mode}_mae_m_s"] = float(np.mean(errors))
            if gates:
                row["mean_learned_gate"] = float(np.mean(gates))
        rows.append(row)
    return {
        "cases": rows, "ticks_per_case": EPISODE_TICKS, "vessels_per_case": 2,
        "learned_mae_m_s": float(np.mean([r["learned_mae_m_s"] for r in rows])),
        "rule_mae_m_s": float(np.mean([r["rule_mae_m_s"] for r in rows])),
    }


def train(steps, seed):
    if steps < BATCH_SIZE // 2:
        raise ValueError(f"At least {BATCH_SIZE // 2} ticks are needed for a SAC update")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    settings = SimpleNamespace(rl=SimpleNamespace(
        batch_size=BATCH_SIZE, GAMMA=0.98, TAU=0.005, learning_rate=0.0003, hidden_dim=HIDDEN,
    ))
    learner = SAC(settings, *FEATURE_DIMS, ACTION_DIM, adaptive=True, device=torch.device("cpu"))
    actor_before = parameters_to_vector(learner.actor.parameters()).detach().clone()
    critic_before = parameters_to_vector(learner.critic.parameters()).detach().clone()
    replay = CompactReplay(min(2 * steps, 8192))
    updates = 0
    for tick in range(steps):
        if tick % EPISODE_TICKS == 0:
            initial = (np.zeros(2) if (tick // EPISODE_TICKS) % 3 == 0
                       else rng.uniform(0.0, 1.6, size=2))
            pair = CruisePair(rng.choice(TRAIN_REFERENCES), initial)
        state, rule = pair.state()
        action = actor_actions(learner.actor, state, deterministic=False)
        command, _, _ = projected_command(action, rule)
        _, reward = pair.step(command)
        following, _ = pair.state()
        for s, a, r, next_s in zip(state, action, reward, following):
            # Fixed-duration rollouts truncate a continuing cruise task.
            replay.store(s, a, r, next_s, False)
        if replay.size >= BATCH_SIZE:
            learner.learn(replay)
            updates += 1
    actor_change = torch.linalg.vector_norm(parameters_to_vector(learner.actor.parameters()).detach()
                                          - actor_before).item()
    critic_change = torch.linalg.vector_norm(parameters_to_vector(learner.critic.parameters()).detach()
                                           - critic_before).item()
    if not (np.isfinite(actor_change) and np.isfinite(critic_change)
            and actor_change > 0 and critic_change > 0):
        raise RuntimeError("SAC training produced non-finite or unchanged parameters")
    learner.actor.eval()
    metrics = {
        "schema": SCHEMA, "source_commit": SOURCE_REVISION, "seed": seed,
        "steps": steps, "vessel_transitions": 2 * steps, "updates": updates,
        "native_learner": "SAC.learn", "actor": type(learner.actor).__name__,
        "critic": type(learner.critic).__name__, "hidden_units": HIDDEN,
        "batch_size": BATCH_SIZE, "replay_capacity": replay.max_size,
        "train_references_m_s": list(TRAIN_REFERENCES),
        "speed_error_reward_unit_m_s": SPEED_ERROR_UNIT_M_S,
        "episode_ticks": EPISODE_TICKS, "tick_s": pair.models[0].dt * pair.models[0].N,
        "actor_parameter_change_l2": actor_change, "critic_parameter_change_l2": critic_change,
        "heldout": heldout_evaluation(learner.actor),
    }
    checkpoint = {"schema": SCHEMA, "source_commit": SOURCE_REVISION, "seed": seed,
                  "updates": updates, "actor_state_dict": learner.actor.state_dict()}
    return checkpoint, metrics


def _write_atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(prefix=path.name + ".", suffix=".tmp",
                                         dir=path.parent, delete=False)
    try:
        with handle:
            writer(handle)
        os.replace(handle.name, path)
    finally:
        Path(handle.name).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--metrics", type=Path, default=ROOT / "results" / "control_training.json")
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--steps", type=int, default=1800, help="Simulated ticks, two vessels per tick")
    args = parser.parse_args()
    if args.output.resolve() == args.metrics.resolve():
        parser.error("Checkpoint and metrics paths must differ")
    checkpoint, metrics = train(args.steps, args.seed)
    data = (json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    _write_atomic(args.output, lambda handle: torch.save(checkpoint, handle))
    _write_atomic(args.metrics, lambda handle: handle.write(data))
    print(json.dumps({"seed": args.seed, "updates": metrics["updates"],
                      "learned_mae_m_s": metrics["heldout"]["learned_mae_m_s"],
                      "rule_mae_m_s": metrics["heldout"]["rule_mae_m_s"]}))


if __name__ == "__main__":
    main()
