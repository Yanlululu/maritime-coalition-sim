"""Train the native adaptive SAC on time-scheduled survey speed/heading changes."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector

from third_party.arboids.train.envs.modules import WAMV

from .control import ACTION_DIM, FORCE_LIMIT_N, HIDDEN, ROOT, actor_actions
from .course_control import (
    DEFAULT_CHECKPOINT, FEATURE_DIMS, SCHEMA, blended_commands, course_observation, wrapped,
)
from .train_control import BATCH_SIZE, CompactReplay, SAC, SOURCE_REVISION, TRAIN_REFERENCES, _write_atomic


EPISODE_TICKS = 100
SPEED_UNIT = 0.10  # m/s per reward unit
HEADING_UNIT = np.deg2rad(8.0)  # radians per reward unit


@dataclass(frozen=True)
class SurveyPlan:
    speed_m_s: float
    initial_course_deg: float
    change_deg: float
    change_start_s: float
    change_duration_s: float

    def courses(self, time_s):
        """A timed, smooth change of survey line. Both entries are absolute headings."""
        phase = np.clip((time_s - self.change_start_s) / self.change_duration_s, 0.0, 1.0)
        blend = phase**2 * (3 - 2 * phase)
        centre = self.initial_course_deg + self.change_deg * blend
        return np.deg2rad(np.array([centre - 12.0, centre + 12.0]))


class SurveyPair:
    def __init__(self, plan, initial_speeds, initial_errors_deg):
        self.plan = plan
        self.refs = np.full(2, plan.speed_m_s)
        self.tick = 0
        self.previous = np.zeros((2, 2))
        self.models = []
        headings = plan.courses(0.0) - np.deg2rad(initial_errors_deg)
        for i, (speed, heading) in enumerate(zip(initial_speeds, headings)):
            model = WAMV()
            # init_velocity_r is a world-frame vector. Initialize surge along
            # each vessel's own initial orientation.
            model.init_velocity_r = np.array([speed * np.cos(heading), speed * np.sin(heading), 0.0])
            model.reset(np.array([0.0, 10.0 * i]), float(heading))
            self.models.append(model)
        self.dt = self.models[0].dt * self.models[0].N

    def measurements(self):
        heads = np.array([model.theta for model in self.models])
        vx, vy, yaw = np.stack([model.velocity for model in self.models]).T
        speed = vx * np.cos(heads) + vy * np.sin(heads)
        errors = wrapped(self.plan.courses(self.tick * self.dt) - heads)
        return speed, errors, yaw

    def observation(self):
        speeds, errors, yaw = self.measurements()
        # With two independent survey vessels the other member is the peer mean.
        return course_observation(self.refs, speeds, speeds[::-1], errors, yaw, self.previous)

    def step(self, command):
        for model, pair in zip(self.models, command):
            model.step(FORCE_LIMIT_N * pair)
            model.update_velocity()
        self.tick += 1
        speeds, angles, _ = self.measurements()
        speed_errors = np.abs(self.refs - speeds)
        angle_errors = np.abs(angles)
        smoothness = np.square(command - self.previous).mean(axis=1)
        reward = -speed_errors / SPEED_UNIT - angle_errors / HEADING_UNIT - 0.02 * smoothness
        self.previous = np.array(command, copy=True)
        return speed_errors, angle_errors, reward


def evaluate(actor):
    cases = (
        (SurveyPlan(0.25, 15, 0, 4, 8), (0.0, 0.65), (28, -24)),
        (SurveyPlan(0.65, 348, 32, 4, 7), (1.35, 0.25), (-19, 16)),
        (SurveyPlan(1.05, 8, -36, 5, 9), (0.20, 0.45), (18, -23)),
        (SurveyPlan(1.45, 144, 28, 2, 10), (1.30, 0.90), (-14, 20)),
    )
    records = []
    for plan, speeds, errors_deg in cases:
        record = {"plan": asdict(plan), "initial_speeds_m_s": list(speeds),
                  "initial_heading_errors_deg": list(errors_deg)}
        for mode in ("learned", "rule"):
            pair = SurveyPair(plan, speeds, errors_deg)
            measurements = []
            for _ in range(EPISODE_TICKS):
                state, rule = pair.observation()
                applied = rule
                gate = np.zeros(2)
                if mode == "learned":
                    action = actor_actions(actor, state, deterministic=True)
                    applied, gate, _ = blended_commands(action, rule)
                speed_error, angle_error, _ = pair.step(applied)
                diff = FORCE_LIMIT_N * np.abs(applied[:, 0] - applied[:, 1])
                measurements.extend(np.column_stack((speed_error, np.rad2deg(angle_error), diff, gate)))
            values = np.array(measurements)
            record[mode] = {"speed_mae_m_s": float(values[:, 0].mean()),
                            "heading_mae_deg": float(values[:, 1].mean()),
                            "mean_abs_left_minus_right_n": float(values[:, 2].mean()),
                            "max_abs_left_minus_right_n": float(values[:, 2].max())}
            if mode == "learned":
                record[mode]["mean_gate"] = float(values[:, 3].mean())
        records.append(record)
    aggregate = {}
    for mode in ("learned", "rule"):
        aggregate[mode] = {
            metric: float(np.mean([record[mode][metric] for record in records]))
            for metric in ("speed_mae_m_s", "heading_mae_deg", "mean_abs_left_minus_right_n")
        }
    return {"cases": records, "ticks_per_case": EPISODE_TICKS, "vessels_per_case": 2,
            "aggregate": aggregate}


def train(steps, seed):
    if steps < BATCH_SIZE // 2:
        raise ValueError(f"At least {BATCH_SIZE // 2} simulated ticks are required")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    cfg = SimpleNamespace(rl=SimpleNamespace(
        batch_size=BATCH_SIZE, GAMMA=0.98, TAU=0.005, learning_rate=0.0003, hidden_dim=HIDDEN))
    learner = SAC(cfg, *FEATURE_DIMS, ACTION_DIM, adaptive=True, device=torch.device("cpu"))
    actor_start = parameters_to_vector(learner.actor.parameters()).detach().clone()
    critic_start = parameters_to_vector(learner.critic.parameters()).detach().clone()
    replay = CompactReplay(min(2 * steps, 8192), state_dim=sum(FEATURE_DIMS) + 2)
    updates = 0
    for tick in range(steps):
        if tick % EPISODE_TICKS == 0:
            plan = SurveyPlan(float(rng.choice(TRAIN_REFERENCES)), rng.uniform(0, 360),
                              rng.uniform(-45, 45), rng.uniform(2, 6), rng.uniform(6, 12))
            initial = (np.zeros(2) if (tick // EPISODE_TICKS) % 3 == 0 else rng.uniform(0, 1.6, 2))
            pair = SurveyPair(plan, initial, rng.uniform(-35, 35, 2))
        state, rule = pair.observation()
        action = actor_actions(learner.actor, state, deterministic=False)
        applied, _, _ = blended_commands(action, rule)
        _, _, reward = pair.step(applied)
        following, _ = pair.observation()
        for s, a, r, next_s in zip(state, action, reward, following):
            replay.store(s, a, r, next_s, False)
        if replay.size >= BATCH_SIZE:
            learner.learn(replay)
            updates += 1
    actor_change = torch.linalg.vector_norm(parameters_to_vector(learner.actor.parameters()).detach()
                                          - actor_start).item()
    critic_change = torch.linalg.vector_norm(parameters_to_vector(learner.critic.parameters()).detach()
                                           - critic_start).item()
    if not (0 < actor_change < np.inf and 0 < critic_change < np.inf):
        raise RuntimeError("SAC produced non-finite or unchanged parameters")
    learner.actor.eval()
    metrics = {
        "schema": SCHEMA, "source_commit": SOURCE_REVISION, "seed": seed, "steps": steps,
        "vessel_transitions": 2 * steps, "updates": updates, "native_learner": "SAC.learn",
        "actor": type(learner.actor).__name__, "critic": type(learner.critic).__name__,
        "hidden_units": HIDDEN, "batch_size": BATCH_SIZE, "replay_capacity": replay.max_size,
        "episode_ticks": EPISODE_TICKS, "tick_s": pair.dt,
        "train_references_m_s": list(TRAIN_REFERENCES), "force_limit_n": FORCE_LIMIT_N,
        "speed_error_reward_unit_m_s": SPEED_UNIT, "heading_error_reward_unit_deg": float(np.rad2deg(HEADING_UNIT)),
        "actor_parameter_change_l2": actor_change, "critic_parameter_change_l2": critic_change,
        "heldout": evaluate(learner.actor),
    }
    checkpoint = {"schema": SCHEMA, "source_commit": SOURCE_REVISION, "seed": seed,
                  "updates": updates, "actor_state_dict": learner.actor.state_dict()}
    return checkpoint, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=6400, help="Simulation ticks, two vessels per tick")
    parser.add_argument("--seed", type=int, default=53)
    parser.add_argument("--output", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--metrics", type=Path, default=ROOT / "results" / "course_training.json")
    args = parser.parse_args()
    if args.output.resolve() == args.metrics.resolve():
        parser.error("Checkpoint and metrics paths must differ")
    checkpoint, metrics = train(args.steps, args.seed)
    payload = (json.dumps(metrics, indent=2, allow_nan=False) + "\n").encode("utf-8")
    _write_atomic(args.output, lambda handle: torch.save(checkpoint, handle))
    _write_atomic(args.metrics, lambda handle: handle.write(payload))
    print(json.dumps({"seed": args.seed, "updates": metrics["updates"],
                      "heldout": metrics["heldout"]["aggregate"]}))


if __name__ == "__main__":
    main()
