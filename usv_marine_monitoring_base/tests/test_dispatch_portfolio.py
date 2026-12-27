"""Candidate coverage, selection and physical dispatch use the same clock."""
from collections import Counter
from copy import deepcopy

import pytest

from env.thesis import generate_batch
from env.world import COURSE_FRAME, World
from scheduling.dispatch_alns import DispatchALNS
from scheduling.dispatch_baseline import DispatchBaseline
from scheduling.dispatch_portfolio import DispatchPortfolio
from scheduling.model_core import BaseEfficacyEstimator, EfficacyEstimate, validate_decision
from scripts.check_dispatch_alns import audit_decision


class Table(BaseEfficacyEstimator):
    time_origin = "dispatch"

    def __init__(self, values):
        self.values = values

    def estimate(self, global_state, target_id, members, *, start_time, arrival_times):
        return EfficacyEstimate(*self.values.get((target_id, len(members)), (.9, None)))


def scene(targets=3, *, active=False):
    batch = generate_batch(6, targets, 8100, split="dev", deadline=210.)
    if active:
        batch["initial_assignments"] = [0, 0, 0, -1, -1, -1]
    return World(batch, config=dict(integrator="midpoint", role_frame=COURSE_FRAME))


def test_portfolio_contains_every_rule_and_generic_candidate_scored_by_one_estimator():
    state = scene().global_state()
    untouched = deepcopy(state)
    model = Table({(j, 3): (.9, 17.+j) for j in range(3)})
    scheduler = DispatchPortfolio(estimator=model, iterations=2)
    decision = scheduler.schedule(state)
    assert state == untouched
    assert decision == DispatchPortfolio(estimator=model, iterations=2).schedule(state)
    meta = decision.metadata
    records = {r["key"]: r for r in meta["candidate_log"]}
    assert len(records) == meta["proposals"]
    # A proxy can supply useful structure even if its own probabilities and
    # durations differ. Independently decode the union on the fitted clock.
    audit_decision(state, decision, Counter(), model)
    for source, method in (("motion", DispatchBaseline()), ("baseline", DispatchBaseline(estimator=model)),
                           ("alns", DispatchALNS(estimator=model, iterations=2))):
        reference = method.schedule(state).metadata
        keys = {r["key"] for r in reference["candidate_log"]}
        assert keys == {k for k, r in records.items() if source in r["sources"]}
        assert meta["source_counts"][source] == len(keys)
        if source != "motion":
            assert meta["strict_best"] <= reference["strict_best"]
    assert any("parallel" in r["sources"] and "alns" not in r["sources"] for r in records.values())
    assert {k[1][0][0] for k, r in records.items() if "parallel" in r["sources"]} == {0, 1, 2}
    assert {len(m) for k in records for j, m in k[1]} == {3, 4, 5, 6}
    best = None
    for r in records.values():
        if r["valid"] and (best is None or r["objective"] < best):
            best = r["objective"]
        assert r["strict_best_after"] == best
    assert best == meta["strict_best"]


@pytest.mark.parametrize("p,size", [(.8, 3), (.78, 4)])
def test_global_zero_priority_and_one_fixed_positive_band(p, size):
    state = scene(2).global_state()
    state["targets"][1]["confirmed"] = True
    model = Table({(0, 3): (p, 100.), (0, 4): (p-.005, 80.), (0, 5): (p-.015, 50.)})
    result = DispatchPortfolio(estimator=model).schedule(state)
    audit_decision(state, result, Counter(), model)
    assert result.metadata["strict_best"] == pytest.approx((.8-p, 100.))
    assert len(result.new_coalitions[0]["members"]) == size


def test_reinforcement_precedes_waiting_crew_without_forcing_release():
    world = scene(2, active=True)
    model = Table({(0, 3): (.5, 39.), (0, 4): (.95, 18.), (1, 3): (.95, 14.), (1, 6): (.95, 9.)})
    scheduler = DispatchPortfolio(estimator=model)
    decision = scheduler.schedule(world.global_state())
    assert not decision.new_coalitions and decision.pending_coalitions == {1: list(range(6))}
    i, = decision.reinforcements[0]["members"]
    assert scheduler.last_decode.timings[1].dispatch_time == 18.
    assert scheduler.last_decode.timings[1].completion_time == 27.
    world.apply_decision(decision)
    assert all(world.assignments[j] == 0 for j in (0, 1, 2, i))
    assert world.time == 0. and (world.release_time < 0.).all()


def test_unsupported_round_sends_only_idle_triples_with_no_invented_clock():
    state = scene().global_state()
    model = Table({(j, 3): (.95, 12.) for j in range(3)})
    scheduler = DispatchPortfolio(estimator=model, iterations=1)
    scheduler.schedule(state)
    assert scheduler.last_decode is not None
    model.values.clear()
    result = scheduler.schedule(state)
    validate_decision(state, result, require_complete_plan=True)
    audit_decision(state, result, Counter(), model)
    meta = result.metadata
    assert scheduler.last_decode is None and meta["local_fallback"]
    assert all(r["objective"] is None and r["invalid_reasons"] for r in meta["candidate_log"])
    assert meta["fallback_rule"] == "speed_nearest"
    assert len(result.pending_order) == 1 and not result.reinforcements
    assert sorted(i for t in result.new_coalitions for i in t["members"]) == list(range(6))


def test_unknown_active_release_does_not_block_unrelated_physical_work():
    world = scene(2, active=True)
    model = Table({(1, 3): (.9, 20.)})
    scheduler = DispatchPortfolio(estimator=model, iterations=1)
    decision = scheduler.schedule(world.global_state())
    assert scheduler.last_decode is None and decision.metadata["local_fallback"]
    assert decision.new_coalitions == [dict(target_id=1, members=[3, 4, 5])]
    assert not decision.reinforcements
    world.apply_decision(decision)
    assert world.time == 0. and list(world.assignments) == [0]*3 + [1]*3
    maintain = scheduler.schedule(world.global_state())
    assert not maintain.new_coalitions and not maintain.reinforcements
    assert not maintain.pending_order and scheduler.last_decode is None
    assert maintain.metadata["iterations"] == 0
