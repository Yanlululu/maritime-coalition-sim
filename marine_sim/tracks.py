"""Read sampled positions or run offline WAM-V observation trials.

Each input tape contains time, left thrust and right thrust. A vessel can use a
global tape, a task-specific tape, or feedback on a predefined survey course.
Times are in seconds, positions in metres, headings in radians and thrust in newtons.
"""

import importlib.util
import math
from functools import lru_cache
from numbers import Integral, Real
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def _wamv_class():
    source = (Path(__file__).resolve().parents[1] / "third_party" / "arboids"
              / "train" / "envs" / "modules.py")
    if not source.is_file():
        raise FileNotFoundError(f"Missing pinned ARBoids source at {source}. "
                                "Initialize the repository's submodules first.")
    spec = importlib.util.spec_from_file_location("_marine_replay_arboids", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.WAMV


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def _records(raw, label):
    items = raw.get(label)
    if not isinstance(items, list) or not items:
        raise ValueError(f"{label} must be a nonempty list")
    result = {}
    for item in items:
        if not isinstance(item, dict):
            raise ValueError(f"Each item in {label} must be an object")
        name = item.get("id")
        if not isinstance(name, str) or not name.strip() or name in result:
            raise ValueError(f"{label} must have unique, nonempty string IDs")
        result[name] = item
    return result


def _samples(values, label, columns=3):
    try:
        data = np.asarray(values, dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{label} must contain rows of {columns} numbers") from exc
    if data.ndim != 2 or data.shape[1] != columns or len(data) == 0:
        raise ValueError(f"{label} must contain rows of {columns} numbers")
    if not np.all(np.isfinite(data)) or np.any(np.diff(data[:, 0]) <= 0):
        raise ValueError(f"{label} needs finite values and strictly increasing times")
    return data


def _sample_xy(record, grid):
    rows = _samples(record.get("track"), f"{record['id']}.track")
    times = rows[:, 0]
    if times[0] > grid[0] or times[-1] < grid[-1]:
        raise ValueError(f"{record['id']}.track must cover the whole replay window")
    return np.column_stack((np.interp(grid, times, rows[:, 1]),
                            np.interp(grid, times, rows[:, 2])))


def _new_vessel(record, dt):
    model = _wamv_class()()
    native_dt = model.dt * model.N
    if not math.isclose(dt, native_dt, rel_tol=0, abs_tol=1e-10):
        raise ValueError(f"WAM-V input replay requires dt_s={native_dt:g}")
    xy0 = np.asarray(record.get("xy0"), dtype=float)
    if xy0.shape != (2,) or not np.isfinite(xy0).all():
        raise ValueError(f"{record['id']}.xy0 must contain two finite coordinates")
    heading = _number(record.get("heading_rad"), f"{record['id']}.heading_rad")
    model.reset(xy0.copy(), heading % math.tau)
    return model


def _input_tape(values, label, dt):
    rows = _samples(values, label)
    ticks = np.rint(rows[:, 0] / dt)
    on_grid = np.allclose(rows[:, 0], ticks * dt, rtol=0, atol=1e-9)
    if ticks[0] != 0 or np.any(np.diff(ticks) <= 0) or not on_grid:
        raise ValueError(f"{label} must start at zero, with changes on native action ticks")
    return ticks, rows[:, 1:]


def _sample_course(values, label, grid):
    """Sample an announced absolute heading on the global time grid, across angle wrap."""
    rows = _samples(values, label, columns=2)
    if rows[0, 0] != 0 or rows[-1, 0] < grid[-1]:
        raise ValueError(f"{label} must start at zero and cover the entire scene")
    return np.interp(grid, rows[:, 0], np.unwrap(rows[:, 1]))


def _model_frame(model):
    # The last native substep has advanced velocity_r; refresh its world-frame cache.
    model.update_velocity()
    return np.array([model.pos[0], model.pos[1], model.theta, *model.velocity], dtype=float)


def _replay_inputs(record, grid, dt):
    model = _new_vessel(record, dt)
    ticks, forces = _input_tape(record["inputs"], f"{record['id']}.inputs", dt)
    positions = np.empty((len(grid), 6), dtype=float)
    positions[0] = _model_frame(model)
    interval_starts = np.arange(len(grid) - 1)
    active_samples = np.searchsorted(ticks, interval_starts, side="right") - 1
    for tick, input_index in enumerate(active_samples):
        model.step(forces[input_index])
        positions[tick + 1] = _model_frame(model)
    if not np.isfinite(positions).all():
        raise ValueError(f"Non-finite WAM-V response in {record['id']}")
    return positions


class _TaskVessel:
    """Play the selected experiment tape against the vessel's continuous state."""

    def __init__(self, record, task_ids, dt):
        values = record["task_inputs"]
        name = record["id"]
        if not isinstance(values, dict) or set(values) != set(task_ids):
            raise ValueError(f"{name}.task_inputs must have one tape for every declared task")
        self.tapes = {
            task_id: _input_tape(tape, f"{name}.task_inputs.{task_id}", dt)
            for task_id, tape in values.items()
        }
        self.model = _new_vessel(record, dt)
        self.task = None
        self.started_at = 0

    def step(self, tick, task):
        if task != self.task:
            self.task = task
            self.started_at = tick
        force = (0.0, 0.0)
        if task is not None:
            ticks, forces = self.tapes[task]
            sample = np.searchsorted(ticks, tick - self.started_at, side="right") - 1
            force = forces[sample]
        self.model.step(force)
        return _model_frame(self.model)


class _SurveyVessel:
    """One continuous hull with task speed references and preannounced global-time courses."""

    def __init__(self, record, task_ids, dt, grid):
        speeds = record["survey_speeds_m_s"]
        label = f"{record['id']}.survey_speeds_m_s"
        if not isinstance(speeds, dict) or set(speeds) != set(task_ids):
            raise ValueError(f"{label} must have one reference speed for every declared task")
        self.references = {task: _number(speed, f"{label}.{task}") for task, speed in speeds.items()}
        if any(speed < 0.0 for speed in self.references.values()):
            raise ValueError(f"{label} reference speeds must be nonnegative")
        self.model = _new_vessel(record, dt)
        self.previous_command = 0.0
        self.previous_pair = (0.0, 0.0)
        self.default_course = None
        if "course_track_rad" in record:
            label = f"{record['id']}.course_track_rad"
            self.default_course = _sample_course(record["course_track_rad"], label, grid)
        self.task_courses = {}
        if "survey_courses_rad" in record:
            label = f"{record['id']}.survey_courses_rad"
            courses = record["survey_courses_rad"]
            if not isinstance(courses, dict) or not set(courses).issubset(task_ids):
                raise ValueError(f"{label} must map declared task IDs to heading schedules")
            if self.default_course is None and set(courses) != set(task_ids):
                raise ValueError(f"{label} must cover every task when course_track_rad is absent")
            self.task_courses = {
                task: _sample_course(values, f"{label}.{task}", grid)
                for task, values in courses.items()
            }
        self.has_course = self.default_course is not None or bool(self.task_courses)
        # Global-course-only records retain the original unassigned coasting behavior.
        self.follow_idle_course = "survey_courses_rad" in record and self.default_course is not None

    def course_reference(self, task, tick):
        if task in self.task_courses:
            return float(self.task_courses[task][tick]), f"survey_courses_rad.{task}"
        return float(self.default_course[tick]), "course_track_rad"

    def step(self, decision):
        left = right = 0.0
        self.previous_command = 0.0
        self.previous_pair = (0.0, 0.0)
        if decision is not None:
            if not self.has_course:
                left = right = decision["force_n"]
                self.previous_command = decision["command"]
            else:
                left, right = decision["left_n"], decision["right_n"]
                self.previous_pair = (decision["left"], decision["right"])
        self.model.step((left, right))
        if decision is not None:
            if not self.has_course:
                decision["force_n"] = float(self.model.left_thrust)
            else:
                decision["left_n"] = float(self.model.left_thrust)
                decision["right_n"] = float(self.model.right_thrust)
        return _model_frame(self.model)


class TraceScene:
    """Read recorded frames and advance task-dependent survey modes one tick at a time."""

    def __init__(self, raw: dict, controller=None):
        self.dt = _number(raw.get("dt_s"), "dt_s")
        self.duration = _number(raw.get("duration_s"), "duration_s")
        if self.dt <= 0 or self.duration <= 0:
            raise ValueError("dt_s and duration_s must both be positive")
        self.last_tick = round(self.duration / self.dt)
        aligned = math.isclose(self.last_tick * self.dt, self.duration, rel_tol=0, abs_tol=1e-9)
        if self.last_tick < 1 or not aligned:
            raise ValueError("duration_s must be a whole number of replay ticks")
        grid = np.linspace(0.0, self.duration, self.last_tick + 1)
        vessels = _records(raw, "vessels")
        sites = _records(raw, "tasks")
        self.vessel_ids = list(vessels)
        self.task_ids = list(sites)
        self._vessels = {}
        self._task_vessels = {}
        self._survey_vessels = {}
        self._controller = controller
        self._control_history = {}
        self._advanced_tick = 0
        self._failed = False
        self._sites = {name: _sample_xy(site, grid) for name, site in sites.items()}
        backends = set()
        for name, vessel in vessels.items():
            modes = {"inputs", "task_inputs", "track", "survey_speeds_m_s"}.intersection(vessel)
            if len(modes) != 1:
                raise ValueError(f"Vessel {name} must specify one motion mode: "
                                 "inputs, task_inputs, track or survey_speeds_m_s")
            course_fields = {"course_track_rad", "survey_courses_rad"}.intersection(vessel)
            if course_fields and "survey_speeds_m_s" not in vessel:
                raise ValueError(f"{name}: a course schedule requires survey_speeds_m_s")
            if "track" in vessel:
                self._vessels[name] = _sample_xy(vessel, grid)
                backends.add("sampled_xy")
            elif "inputs" in vessel:
                self._vessels[name] = _replay_inputs(vessel, grid, self.dt)
                backends.add("arboids_wamv")
            else:
                if "task_inputs" in vessel:
                    live = _TaskVessel(vessel, self.task_ids, self.dt)
                    self._task_vessels[name] = live
                    backends.add("arboids_wamv_task_replay")
                else:
                    live = _SurveyVessel(vessel, self.task_ids, self.dt, grid)
                    self._survey_vessels[name] = live
                    backends.add("arboids_wamv_adaptive_sac" if not live.has_course
                                 else "arboids_wamv_adaptive_course_sac")
                positions = np.empty((len(grid), 6), dtype=float)
                positions[0] = _model_frame(live.model)
                self._vessels[name] = positions
        course_flags = {survey.has_course for survey in self._survey_vessels.values()}
        if len(course_flags) > 1:
            raise ValueError("All survey-feedback vessels must use the same controller mode; "
                             "supply course schedules for all of them or for none")
        self._course_feedback = True in course_flags
        self.backend = "+".join(sorted(backends))
        self._needs_advance = bool(self._task_vessels or self._survey_vessels)
        if self._survey_vessels and self._controller is None:
            if self._course_feedback:
                from .course_control import CourseController
                self._controller = CourseController()
            else:
                from .control import SurveyController
                self._controller = SurveyController()

    def _course_speed(self, name, tick):
        samples = self._vessels[name]
        if samples.shape[1] == 6:
            heading = samples[tick if self._course_feedback else 0, 2]
            return (float(samples[tick, 3]) * math.cos(heading)
                    + float(samples[tick, 4]) * math.sin(heading))
        # A recorded XY peer has no velocity field. Use the last observed displacement.
        return float(np.linalg.norm(samples[tick] - samples[tick - 1]) / self.dt) if tick else 0.0

    def _survey_controls(self, tick, assignments):
        active = [name for name, vessel in self._survey_vessels.items()
                  if name in assignments or vessel.follow_idle_course]
        if not active:
            return {}
        speeds = {name: self._course_speed(name, tick) for name in assignments}
        groups = {}
        for name, task in assignments.items():
            groups.setdefault(task, []).append(name)

        records = {}
        for name in active:
            vessel = self._survey_vessels[name]
            task = assignments.get(name)
            speed = speeds[name] if task is not None else self._course_speed(name, tick)
            peers = [speeds[other] for other in groups.get(task, ()) if other != name]
            records[name] = {
                "vessel_id": name, "task_id": task,
                "speed_m_s": speed, "reference_m_s": vessel.references[task] if task is not None else 0.0,
                "peer_speed_m_s": sum(peers) / len(peers) if peers else speed,
            }
            if self._course_feedback:
                measured = float(self._vessels[name][tick, 2])
                reference, source = vessel.course_reference(task, tick)
                error = math.remainder(reference - measured, math.tau)
                records[name].update({
                    "course_source": source,
                    "measured_heading_rad": measured,
                    "reference_heading_rad": reference,
                    "heading_error_rad": error,
                    "yaw_rate_rad_s": float(self._vessels[name][tick, 5]),
                    "previous_pair": vessel.previous_pair,
                })
            else:
                records[name]["previous_command"] = vessel.previous_command
        features = ("reference_m_s", "speed_m_s", "peer_speed_m_s")
        if self._course_feedback:
            features += ("heading_error_rad", "yaw_rate_rad_s", "previous_pair")
            evaluate = self._controller.course_commands
            outputs = ("left_n", "right_n", "left", "right", "gate", "rule_left",
                       "rule_right", "learned_left", "learned_right")
        else:
            features += ("previous_command",)
            evaluate = self._controller.commands
            outputs = ("force_n", "command", "gate", "rule", "learned")
        decisions = evaluate(*[[r[key] for r in records.values()] for key in features])
        if len(decisions) != len(active):
            raise ValueError("Survey controller must return one decision per active vessel")
        for name, decision in zip(active, decisions):
            for key in outputs:
                records[name][key] = _number(decision.get(key), f"{name} control.{key}")
        return records

    def advance(self, tick: int, assignments: dict[str, str]) -> None:
        """Advance [tick, tick+1) while preserving each vessel's position and motion.

        A change of task ID restarts its prerecorded tape at local time zero and
        preserves all physical state. Speed feedback uses the current assignment's
        reference and measured speeds. Declared task-specific heading tables are
        selected by assignment and indexed by global simulation time. With a
        task-course map, an idle vessel follows its default course at zero target
        speed if one is present. Other unassigned vessels coast with zero thrust.
        """
        if isinstance(tick, bool) or not isinstance(tick, Integral) or not 0 <= tick < self.last_tick:
            raise IndexError(f"An advance must start at a tick from 0 through {self.last_tick - 1}")
        if not isinstance(assignments, dict):
            raise ValueError("assignments must map vessel IDs to task IDs")
        for name, task in assignments.items():
            if name not in self._vessels or task not in self._sites:
                raise ValueError(f"Unknown assignment {name!r} -> {task!r}")
        if not self._needs_advance:
            return
        if self._failed:
            raise RuntimeError("The input replay failed. Rebuild the scene to restart.")
        if tick != self._advanced_tick:
            raise ValueError(f"Expected advance from tick {self._advanced_tick}, got {tick}")
        try:
            controls = self._survey_controls(tick, assignments)
            for name, survey in self._survey_vessels.items():
                sample = survey.step(controls.get(name))
                if not np.isfinite(sample).all():
                    raise ValueError(f"Non-finite WAM-V state for {name} at tick {tick + 1}")
                self._vessels[name][tick + 1] = sample
            for name, playback in self._task_vessels.items():
                sample = playback.step(tick, assignments.get(name))
                if not np.isfinite(sample).all():
                    raise ValueError(f"Non-finite WAM-V state for {name} at tick {tick + 1}")
                self._vessels[name][tick + 1] = sample
        except Exception:
            self._failed = True
            raise
        if controls:
            self._control_history[tick] = list(controls.values())
        self._advanced_tick = tick + 1

    def control_step_records(self, tick: int) -> list[dict]:
        """Return the actual survey controller calls for the interval starting at tick."""
        if isinstance(tick, bool) or not isinstance(tick, Integral) or not 0 <= tick < self.last_tick:
            raise IndexError("Expected the start tick of an in-range interval")
        if self._needs_advance and tick >= self._advanced_tick:
            raise ValueError(f"Control records for interval {tick} are pending")
        return [record.copy() for record in self._control_history.get(tick, [])]

    def frame(self, tick: int) -> tuple[dict[str, tuple[float, float]], dict[str, tuple[float, float]]]:
        """Return a new snapshot. Tick 0 is the initial state; the last is inclusive."""
        if isinstance(tick, bool) or not isinstance(tick, Integral) or not 0 <= tick <= self.last_tick:
            raise IndexError(f"Tick must be an integer from 0 through {self.last_tick}")
        if self._needs_advance and tick > self._advanced_tick:
            raise ValueError(f"Frame {tick} is pending. Last advanced tick is {self._advanced_tick}.")
        vessels = {key: (float(xy[tick, 0]), float(xy[tick, 1])) for key, xy in self._vessels.items()}
        sites = {key: (float(xy[tick, 0]), float(xy[tick, 1])) for key, xy in self._sites.items()}
        return vessels, sites

    def model_motion(self, tick):
        """Return heading and world velocity for simulated vessels at an available sample."""
        self.frame(tick)
        return {
            vessel: {"heading_rad": float(samples[tick, 2]),
                     "velocity_xy_m_s": [float(v) for v in samples[tick, 3:5]],
                     "yaw_rate_rad_s": float(samples[tick, 5])}
            for vessel, samples in self._vessels.items() if samples.shape[1] == 6
        }

