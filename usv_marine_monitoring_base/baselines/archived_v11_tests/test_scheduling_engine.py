"""Event loop tests use observed world completion, never estimated duration."""

from copy import deepcopy

import pytest

from scheduling import BaseEfficacyEstimator, ConstraintViolation, EfficacyEstimate, Fixed3Parallel, GenericALNS, NearestDistance, ScheduleDecision, run_mission, validate_decision


class LongEstimator(BaseEfficacyEstimator):
    def estimate(self, global_state, target_id, members, *, start_time, arrival_times):
        return EfficacyEstimate(0.5, 9999.0)


class FakeWorld:
    def __init__(self, n_targets=2, duration=0.4, cooldown=False):
        self.time = 0.0
        self.done = False
        self.reason = "running"
        self.duration = duration
        self.cooldown = cooldown
        self.assignments = [-1, -1, -1]
        self.s = {
            "time": 0.0, "n_usv": 3, "n_targets": n_targets,
            "config": {"scheduling_period": 0.6, "dt_config": 0.2, "p_min": 0.8},
            "usvs": [{"id": i, "position": [0.0, 0.0], "status": "IDLE", "target_id": -1} for i in range(3)],
            "targets": [{"id": j, "position": [0.0, 0.0], "velocity": [0.0, 0.0],
                         "confirmed": False, "members": [], "effective": [], "T_hold": 0.4,
                         "hold": 0.0, "started_at": None} for j in range(n_targets)],
        }

    def global_state(self):
        return deepcopy(self.s)

    def apply_decision(self, decision):
        validate_decision(self.s, decision)
        for item in decision.new_coalitions:
            target = self.s["targets"][item["target_id"]]
            target.update(members=list(item["members"]), started_at=self.time)
            for uid in item["members"]:
                self.s["usvs"][uid].update(status="APPROACHING", target_id=item["target_id"])
                self.assignments[uid] = item["target_id"]

    def step(self, actions):
        assert len(actions) == 3
        self.time = round(self.time + 0.2, 10)
        self.s["time"] = self.time
        for usv in self.s["usvs"]:
            if usv["status"] == "RELEASED":
                usv["status"] = "IDLE"
        for target in self.s["targets"]:
            if target["members"] and self.time - target["started_at"] + 1e-9 >= self.duration:
                target["confirmed"] = True
                for uid in target["members"]:
                    self.s["usvs"][uid].update(status="RELEASED" if self.cooldown else "IDLE", target_id=-1)
                    self.assignments[uid] = -1
                target["members"] = []
        if all(t["confirmed"] for t in self.s["targets"]):
            self.done, self.reason = True, "safe_success"


class ZeroController:
    def act(self, world):
        return [[0.0, 0.0] for _ in range(3)]


def test_engine_schedules_at_start_and_observed_release():
    world = FakeWorld()
    result = run_mission(world, ZeroController(), Fixed3Parallel(LongEstimator()))
    starts = [e for e in result.events if e["kind"] == "task_started"]
    completions = [e for e in result.events if e["kind"] == "task_completed"]
    assert result.reason == "safe_success"
    assert [e["time"] for e in starts] == [0.0, 0.4]
    assert [e["time"] for e in completions] == [0.4, 0.8]
    assert result.completion_times == {0: 0.4, 1: 0.8}
    assert result.time == 0.8  # The surrogate's 9999 seconds never advances physics.
    assert result.steps == 4
    assert result.constraint_violations == []
    assert any("completion" in e["triggers"] and "release" in e["triggers"] for e in result.events if e["kind"] == "schedule")


def test_engine_observes_released_to_idle_before_immediate_reuse():
    world = FakeWorld(cooldown=True)
    result = run_mission(world, ZeroController(), Fixed3Parallel(LongEstimator()))
    starts = [e["time"] for e in result.events if e["kind"] == "task_started"]
    assert starts == [0.0, 0.6]
    assert result.reason == "safe_success"


def test_engine_has_periodic_and_risk_hooks_without_risk_storm():
    world = FakeWorld(n_targets=1, duration=2.0)
    result = run_mission(world, ZeroController(), Fixed3Parallel(LongEstimator()))
    schedule_events = [e for e in result.events if e["kind"] == "schedule"]
    assert schedule_events[0]["triggers"] == ["mission_start"]
    assert sum("risk" in e["triggers"] for e in schedule_events) == 1
    assert [e["time"] for e in schedule_events if "periodic" in e["triggers"]] == [0.6, 1.2, 1.8]
    assert len(result.schedule_latencies) == result.schedule_calls
    assert all(latency >= 0.0 for latency in result.schedule_latencies)


def test_callbacks_receive_real_snapshots_and_actions():
    world = FakeWorld(n_targets=1)
    observed_steps, observed_events = [], []
    result = run_mission(world, ZeroController(), Fixed3Parallel(),
                         step_callback=lambda before, after, actions: observed_steps.append((before, after, actions)),
                         event_callback=observed_events.append)
    assert len(observed_steps) == result.steps
    assert observed_steps[0][0]["time"] == 0.0
    assert observed_steps[0][1]["time"] == 0.2
    assert observed_events == result.events
    assert result.to_dict()["makespan"] == 0.4
    assert result.elapsed >= 0.0


def test_engine_records_and_can_raise_hard_constraint_failures():
    class InvalidScheduler:
        def schedule(self, state):
            return ScheduleDecision(new_coalitions=[{"target_id": 0, "members": [0, 1]}])

    with pytest.raises(ConstraintViolation):
        run_mission(FakeWorld(n_targets=1), ZeroController(), InvalidScheduler())
    result = run_mission(FakeWorld(n_targets=1), ZeroController(), InvalidScheduler(), max_steps=1, raise_on_violation=False)
    assert result.reason == "max_steps"
    assert len(result.constraint_violations) == 1
    assert any(e["kind"] == "constraint_violation" for e in result.events)


def test_engine_rejects_world_that_advances_time_during_apply():
    class BrokenWorld(FakeWorld):
        def apply_decision(self, decision):
            super().apply_decision(decision)
            self.s["time"] += 1.0

    with pytest.raises(RuntimeError, match="physical clock"):
        run_mission(BrokenWorld(), ZeroController(), Fixed3Parallel())


def test_optimized_current_dispatch_is_applied_by_event_engine():
    class DeadlineEstimator(BaseEfficacyEstimator):
        def estimate(self, global_state, target_id, members, *, start_time, arrival_times):
            return EfficacyEstimate(0.9 if target_id != 1 or start_time <= 3.0 else 0.1, 10.0)

    def run(scheduler):
        world = FakeWorld(n_targets=2)
        world.s["config"]["usv_max_speed"] = 1.0
        world.s["targets"][0]["position"] = [1.0, 0.0]
        world.s["targets"][1]["position"] = [2.0, 0.0]
        result = run_mission(world, ZeroController(), scheduler)
        return [e["target_id"] for e in result.events if e["kind"] == "task_started"], result

    nearest_order, _ = run(NearestDistance(DeadlineEstimator()))
    searched_order, result = run(GenericALNS(DeadlineEstimator(), iterations=1, seed=7))
    assert nearest_order == [0, 1]
    assert searched_order == [1, 0]
    assert result.reason == "safe_success"
    assert result.constraint_violations == []
    assert result.completion_times[1] < result.completion_times[0]
