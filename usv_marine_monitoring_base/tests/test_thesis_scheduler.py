"""Selection, plan support, version isolation and physical event boundaries."""
from copy import deepcopy

import pytest

from env.world import World
from scheduling import (Fixed3Parallel, GenericALNS, NearestDistance, NoReinforcement,
                        ScheduleDecision, decode_plan, EfficacyEstimate)
from scheduling.model_core import DispatchObjective, lexicographic_objective
from scheduling.thesis_scheduler import DispatchProxy, ThesisScheduler
from scheduling.thesis_selection import Entry, RoundArchive, strictly_better
from scripts.validate_relay import relay


def test_positive_round_boundary_includes_equal_decimal_difference():
    archive = RoundArchive(.01)
    for p, duration in ((.78, 100), (.77, 50), (.76999999, 20)):
        obj = DispatchObjective(*lexicographic_objective([p], duration, .8).as_tuple())
        archive.consider(Entry(obj, p, (p,)))
    assert archive.best.plan == .78 and archive.select().plan == .77
    assert DispatchObjective(0., 100.) < DispatchObjective(.005, 80.)
    with pytest.raises(ValueError):
        strictly_better(DispatchObjective(float("nan"), 100.), None)


def test_unsupported_whole_plan_waits_without_occupying_or_releasing_and_retries():
    class OptionalProxy(DispatchProxy):
        supported = False

        def estimate(self, *args, **kwargs):
            if self.supported:
                return super().estimate(*args, **kwargs)
            return EfficacyEstimate(.5, None)

    world = World(relay(4, .7))
    state = world.global_state()
    estimator = OptionalProxy()
    scheduler = ThesisScheduler(estimator=estimator, epsilon=.01, seed=42)
    decision = scheduler.schedule(state)
    assert decision.metadata["waiting_for_supported_plan"]
    assert not decision.new_coalitions and not decision.reinforcements
    assert not decision.metadata.get("wait_for_crew") and scheduler.last_decode is None
    world.apply_decision(decision)
    assert world.global_state() == state
    estimator.supported = True
    ready = scheduler.schedule(state)
    assert len(ready.new_coalitions) == 1 and len(ready.pending_order) == 1
    assert ready.metadata["valid"] and ready.metadata["selected"] == scheduler.last_decode.objective.as_tuple()
    assert world.global_state() == state
    world.apply_decision(ready)
    busy = world.global_state()
    estimator.supported = False
    decision = scheduler.schedule(busy)
    assert scheduler.last_decode is None
    world.apply_decision(decision)
    assert world.global_state() == busy


def test_dispatch_rejects_missing_tasks_release_buffer_and_conflicting_tolerance():
    state = World(relay(4, .7)).global_state()
    state["config"]["epsilon_p"] = .02
    saved = deepcopy(state)
    empty = decode_plan(state, ScheduleDecision(), DispatchProxy(), require_complete_plan=False)
    assert not empty.valid_for_selection and empty.objective is None
    assert empty.invalid_reasons == {0:"missing_task", 1:"missing_task"}
    assert ThesisScheduler(epsilon=.02).schedule(state).new_coalitions
    assert state == saved
    with pytest.raises(ValueError, match="v1.2"):
        decode_plan(state, ScheduleDecision(), require_complete_plan=False)
    with pytest.raises(ValueError, match="tolerance"):
        ThesisScheduler(epsilon=.01).schedule(state)
    state["config"]["release_buffer"] = 3.
    with pytest.raises(ValueError, match="immediate"):
        ThesisScheduler(epsilon=.02).schedule(state)
    state["targets"][0]["deadline"] -= 1.
    with pytest.raises(ValueError, match="deadline"):
        ThesisScheduler(epsilon=.02).schedule(state)


@pytest.mark.parametrize("legacy", [NearestDistance, Fixed3Parallel, NoReinforcement, GenericALNS])
def test_legacy_search_cannot_silently_consume_missing_dispatch_durations(legacy):
    with pytest.raises(ValueError, match="ThesisScheduler"):
        legacy(estimator=DispatchProxy())
