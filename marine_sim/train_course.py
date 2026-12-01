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
    CourseController, DEFAULT_CHECKPOINT, FEATURE_DIMS, SCHEMA, blended_commands, course_observation,
    wrapped,
)
from .tracks import _number, _records, _sample_course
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


@dataclass(frozen=True)
class AnnouncedSegment:
    speed_m_s: tuple[float, float]
    headings_rad: np.ndarray  # Local tick by vessel, already sampled at the absolute scene times.
    dt_s: float
    ends_task_window: bool

    def courses(self, time_s):
        return self.headings_rad[round(time_s / self.dt_s)]


class MissionReferences:
    """Read only job IDs, availability windows and each vessel's published references."""

    def __init__(self, path):
        with Path(path).open(encoding="utf-8-sig") as handle:
            raw = json.load(handle)
        self.name = raw.get("name", Path(path).stem)
        self.dt = _number(raw.get("dt_s"), "dt_s")
        duration = _number(raw.get("duration_s"), "duration_s")
        native = WAMV()
        if not np.isclose(self.dt, native.dt * native.N, rtol=0, atol=1e-10) or duration <= 0:
            raise ValueError("Mission training requires the native WAM-V tick and a positive duration")
        ticks = round(duration / self.dt)
        if ticks < 1 or not np.isclose(ticks * self.dt, duration, rtol=0, atol=1e-9):
            raise ValueError("Mission duration must span a whole number of WAM-V ticks")
        self.grid = np.linspace(0, duration, ticks + 1)
        self.windows = {}
        self.unsampled = {}
        tasks = _records(raw, "tasks")
        for task, record in tasks.items():
            release = _number(record.get("release_s", 0), f"{task}.release_s")
            end = record.get("deadline_s")
            deadline = duration if end is None else _number(end, f"{task}.deadline_s")
            start = int(self.grid.searchsorted(release - 1e-9))
            stop = int(self.grid.searchsorted(deadline + 1e-9, side="right")) - 1
            if release < 0 or (end is not None and deadline < release):
                raise ValueError(f"{task} has an invalid sampling window")
            if start >= stop:
                self.unsampled[task] = "No complete WAM-V step inside this job's window and mission horizon"
                continue
            self.windows[task] = (start, stop)
        if not self.windows:
            raise ValueError("No job has a full WAM-V training interval inside this mission")

        self.tables = {task: {} for task in self.windows}
        for vessel, record in _records(raw, "vessels").items():
            if "survey_speeds_m_s" not in record:
                continue
            speeds = record["survey_speeds_m_s"]
            if not isinstance(speeds, dict) or set(speeds) != set(tasks):
                raise ValueError(f"{vessel}.survey_speeds_m_s must cover all declared tasks")
            courses = record.get("survey_courses_rad", {})
            if not isinstance(courses, dict) or not set(courses).issubset(tasks):
                raise ValueError(f"{vessel}.survey_courses_rad must map declared tasks to headings")
            default = None
            if "course_track_rad" in record:
                default = _sample_course(record["course_track_rad"], f"{vessel}.course_track_rad", self.grid)
            for task in self.windows:
                speed = _number(speeds[task], f"{vessel}.survey_speeds_m_s.{task}")
                if speed < 0:
                    raise ValueError(f"{vessel}.{task} has a negative reference speed")
                source, headings = "course_track_rad", default
                if task in courses:
                    source = f"survey_courses_rad.{task}"
                    headings = _sample_course(courses[task], f"{vessel}.{source}", self.grid)
                if headings is None:
                    raise ValueError(f"{vessel}.{task} has no announced absolute heading schedule")
                self.tables[task][vessel] = (speed, headings, source)
        if any(len(vessels) < 2 for vessels in self.tables.values()):
            raise ValueError("Each mission task needs a pair of vessels with published references")
        self.pending_tasks = []
        self.segments = []
        self.counts = {
            task: {"segments": 0, "pair_ticks": 0, "window_s": self.grid[[start, stop]].tolist(),
                   "vessels": {v: {"ticks": 0, "reference_m_s": row[0], "course_source": row[2]}
                               for v, row in self.tables[task].items()}}
            for task, (start, stop) in self.windows.items()
        }

    def draw(self, rng, budget):
        # Visit every task once per shuffled round; choose distinct vessels and a global window.
        if not self.pending_tasks:
            self.pending_tasks = list(self.windows)
            rng.shuffle(self.pending_tasks)
        task = self.pending_tasks.pop()
        first, last = self.windows[task]
        maximum = min(EPISODE_TICKS, last - first)
        length = min(budget, int(rng.integers(max(1, maximum // 2), maximum + 1)))
        start = int(rng.integers(first, last - length + 1))
        stop = start + length
        table = self.tables[task]
        a, b = rng.choice(list(table), 2, replace=False).tolist()
        speeds = table[a][0], table[b][0]
        headings = np.column_stack((table[a][1][start:stop + 1], table[b][1][start:stop + 1]))
        counts = self.counts[task]
        counts["segments"] += 1
        counts["pair_ticks"] += length
        for vessel in (a, b):
            counts["vessels"][vessel]["ticks"] += length
        self.segments.append({"task": task, "vessels": [a, b], "global_start_s": float(self.grid[start]),
                              "global_end_s": float(self.grid[stop]), "ticks": length})
        return AnnouncedSegment(speeds, headings, self.dt, stop == last), length


class SurveyPair:
    def __init__(self, plan, initial_speeds, initial_errors_deg):
        self.plan = plan
        self.refs = np.broadcast_to(np.asarray(plan.speed_m_s, dtype=float), (2,))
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


def train(steps, seed, scenario=None):
    if steps < BATCH_SIZE // 2:
        raise ValueError(f"At least {BATCH_SIZE // 2} simulated ticks are required")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    mission = MissionReferences(scenario) if scenario is not None else None
    cfg = SimpleNamespace(rl=SimpleNamespace(
        batch_size=BATCH_SIZE, GAMMA=0.98, TAU=0.005, learning_rate=0.0003, hidden_dim=HIDDEN))
    learner = SAC(cfg, *FEATURE_DIMS, ACTION_DIM, adaptive=True, device=torch.device("cpu"))
    actor_start = parameters_to_vector(learner.actor.parameters()).detach().clone()
    critic_start = parameters_to_vector(learner.critic.parameters()).detach().clone()
    replay = CompactReplay(min(2 * steps, 8192), state_dim=sum(FEATURE_DIMS) + 2)
    updates = 0
    next_episode = 0
    episode = 0
    for tick in range(steps):
        if tick == next_episode:
            if mission is None:
                plan = SurveyPlan(float(rng.choice(TRAIN_REFERENCES)), rng.uniform(0, 360),
                                  rng.uniform(-45, 45), rng.uniform(2, 6), rng.uniform(6, 12))
                length = EPISODE_TICKS
                max_initial_speed = 1.6
            else:
                plan, length = mission.draw(rng, steps - tick)
                max_initial_speed = np.asarray(plan.speed_m_s) + 0.2
            initial = np.zeros(2) if episode % 3 == 0 else rng.uniform(0, max_initial_speed, 2)
            pair = SurveyPair(plan, initial, rng.uniform(-35, 35, 2))
            next_episode = tick + length
            episode += 1
        state, rule = pair.observation()
        action = actor_actions(learner.actor, state, deterministic=False)
        applied, _, _ = blended_commands(action, rule)
        _, _, reward = pair.step(applied)
        following, _ = pair.observation()
        # A random crop is a training truncation. A real task-window endpoint has no successor.
        terminal = mission is not None and tick + 1 == next_episode and plan.ends_task_window
        for s, a, r, next_s in zip(state, action, reward, following):
            replay.store(s, a, r, next_s, terminal)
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
        "tick_s": pair.dt, "force_limit_n": FORCE_LIMIT_N,
        "speed_error_reward_unit_m_s": SPEED_UNIT, "heading_error_reward_unit_deg": float(np.rad2deg(HEADING_UNIT)),
        "actor_parameter_change_l2": actor_change, "critic_parameter_change_l2": critic_change,
    }
    checkpoint = {"schema": SCHEMA, "source_commit": SOURCE_REVISION, "seed": seed,
                  "updates": updates, "actor_state_dict": learner.actor.state_dict()}
    if mission is None:
        metrics.update(episode_ticks=EPISODE_TICKS, train_references_m_s=list(TRAIN_REFERENCES),
                       heldout=evaluate(learner.actor))
    else:
        metrics.update(
            scenario=Path(scenario).as_posix(), scenario_name=mission.name,
            sampling="One distinct vessel pair on one published job, one occurrence per shuffled job round. "
                     "Global-time intervals stay inside the job release/deadline and simulation horizon.",
            initial_conditions="Each third segment starts at zero speed, others start uniformly from zero "
                               "to each vessel's published speed plus 0.2 m/s. Initial errors from the "
                               "published heading are uniform in [-35, 35] degrees.",
            segments=len(mission.segments), task_counts=mission.counts, training_segments=mission.segments,
        )
        if mission.unsampled:
            metrics["unsampled_task_windows"] = mission.unsampled
        checkpoint["training_scenario"] = metrics["scenario"]
    return checkpoint, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", type=Path,
                        help="Train on published per-vessel speeds and absolute heading tables for this mission")
    parser.add_argument("--steps", type=int, default=6400, help="Simulation ticks, two vessels per tick")
    parser.add_argument("--seed", type=int, default=53)
    parser.add_argument("--output", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--metrics", type=Path, default=ROOT / "results" / "course_training.json")
    args = parser.parse_args()
    if args.output.resolve() == args.metrics.resolve():
        parser.error("Checkpoint and metrics paths must differ")
    if args.scenario is not None:
        torch.set_num_interop_threads(1)
    checkpoint, metrics = train(args.steps, args.seed, args.scenario)
    _write_atomic(args.output, lambda handle: torch.save(checkpoint, handle))
    if args.scenario is not None:
        restored = CourseController(args.output).actor
        weights = restored.state_dict()
        if not all(torch.equal(weights[k], v) for k, v in checkpoint["actor_state_dict"].items()):
            raise RuntimeError("Strictly reloaded actor tensors differ from the trained actor")
        metrics["checkpoint_reload"] = {"actor": type(restored).__name__, "strict": True,
                                        "exact_state_tensors": len(weights)}
    payload = (json.dumps(metrics, indent=2, allow_nan=False) + "\n").encode("utf-8")
    _write_atomic(args.metrics, lambda handle: handle.write(payload))
    summary = {"seed": args.seed, "updates": metrics["updates"]}
    if args.scenario is None:
        summary["heldout"] = metrics["heldout"]["aggregate"]
    else:
        summary.update(scenario=metrics["scenario"], steps=metrics["steps"], segments=metrics["segments"],
                       checkpoint_reload=metrics["checkpoint_reload"])
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
