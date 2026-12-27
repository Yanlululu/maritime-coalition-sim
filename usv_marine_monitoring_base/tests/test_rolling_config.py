"""Rolling decisions must reach real commands without altering mission time."""
import numpy as np
import pytest

from control.controller import FusionController
from control.matching import hungarian_assignment
from control.rolling_config import REFERENCE, REVIEW_AGE, RollingConfig, selection, shortlist
from control.rollout import RolloutCost
from data.records import snapshot_hash
from env.world import World
from scheduling.dispatch_baseline import DispatchBaseline
from scheduling.execution import ensure_fleet_execution_controller
from scripts.check_rolling_config import GRID, SETTINGS, sources, summarize


def test_shortlist_preserves_comparators_and_vetoes_bad_forecasts():
    pi = (0, 1, 2)
    incumbent = (pi, None)
    reference = (pi, REFERENCE)
    options = shortlist(incumbent, pi, reference, GRID, np.zeros(len(GRID)))
    assert list(options)[:2] == [incumbent, reference]
    assert options[incumbent] == ["current", "adaptive"]
    assert options[reference] == ["reference", "predicted"]
    assert any(p != pi for p, _ in options)
    bad = [dict(feasible=True, J=1., penalty=100.), dict(feasible=False, J=0., penalty=0.)]
    assert selection(bad) is None
    ok = dict(feasible=True, J=2., penalty=0.)
    assert selection([ok, *bad, ok]) == 0
    assert selection([*bad, ok]) == 2


def test_applied_mapping_hold_lock_and_once_per_landmark(monkeypatch):
    world = World(sources()[0], SETTINGS)
    actor = FusionController(baseline="Boids")
    pi = hungarian_assignment(world, 0)

    def fixture(self, state_t, p, values, horizon_H, target_id):
        ref = values == REFERENCE and list(p) == pi
        return dict(pi=list(p), lambdas=values, J=0. if ref else 1., penalty=0.,
                    components={}, elapsed=horizon_H, target_confirmed=False,
                    feasible=True, reason="running")

    monkeypatch.setattr(RolloutCost, "rollout_cost", fixture)
    selector = RollingConfig(actor, GRID, lambda w, t, g: np.zeros(len(g)))
    state = world.state.copy()
    choice = selector.update(world)
    assert choice["changed"] and choice["triggers"] == ["dispatch"]
    assert world.coalition_configs[0]["pi"] == pi
    assert world.coalition_configs[0]["lambdas"] == list(REFERENCE)
    np.testing.assert_array_equal(world.state, state)
    assert world.time == 0. and selector.update(world) is None
    world.time = REVIEW_AGE
    world.hold[0] = 1.
    identity = snapshot_hash(world.save_state())
    assert selector.update(world)["status"] == "hold_protected"
    assert snapshot_hash(world.save_state()) == identity
    world.hold[0] = 0.
    world.hold_resets[0] += 1
    recovery = selector.update(world)
    assert recovery["triggers"] == ["first_reset"] and recovery["status"] == "retained"
    assert "adaptive" in recovery["trials"][1]["labels"]
    world.hold_resets[0] += 1
    assert selector.update(world) is None


def test_parallel_rollouts_restore_both_crews_even_when_none_pass():
    # A one-step fixture forces the deadline veto, with two live crews.
    scene = sources()[8]
    scene["config"]["horizon"] = .1
    for target in scene["targets"]:
        target["deadline"] = .1
    world = World(scene, SETTINGS)
    world.apply_decision(DispatchBaseline().schedule(world.global_state()))
    fleet = ensure_fleet_execution_controller(FusionController(baseline="Boids"))
    selector = RollingConfig(fleet, GRID, lambda w, j, g: np.arange(len(g)))
    saved = snapshot_hash(world.save_state())
    policy = fleet.save_state()
    result = selector.update(world)
    assert result["active_crews"] == 2 and result["status"] == "none_passed"
    assert all(c["reason"] == "timeout" for c in result["trials"])
    assert snapshot_hash(world.save_state()) == saved and policy == fleet.save_state()
    world.step(fleet.act(world))
    assert world.done and world.reason == "timeout" and world.safety_filter.calls == 1
    with pytest.raises(ValueError, match="terminal"):
        selector.update(world)


def test_never_compare_censored_makespans_with_completed_missions():
    pairs = [dict(rolling="safe_success", feedback="timeout", delta_s=None),
             dict(rolling="inter_collision", feedback="safe_success", delta_s=None),
             dict(rolling="safe_success", feedback="safe_success", delta_s=3.)]
    result = summarize(pairs)
    assert result["gained"] == result["lost"] == result["both_success"] == 1
    assert result["mean_delta_s"] == 3. and result["slower"] == 1


def test_model_requires_matching_adaptive_actor_and_training_contract(tmp_path):
    from control.trained_course import TrainedCourseController
    from data.records import atomic_json, file_sha256
    from scripts.check_rolling_config import make_selector
    from scripts import fit_course_ranking as ranking
    # File identity and envelope only. No fabricated weights are loaded.
    actor = object.__new__(TrainedCourseController)
    actor.checkpoint, actor.weight = tmp_path/"identity", None
    actor.checkpoint.write_bytes(b"test-id")
    fleet = ensure_fleet_execution_controller(actor)
    model = dict(actor_sha256=file_sha256(actor.checkpoint),
                 script_sha256=file_sha256(ranking.__file__), features=ranking.FEATURES,
                 observed=ranking.OBSERVED, alpha=ranking.RIDGE, training_rows=1)
    path = tmp_path/"model.json"
    atomic_json(path, model)
    assert isinstance(make_selector(fleet, path), RollingConfig)
    actor.weight = .1
    with pytest.raises(ValueError, match="adaptive"):
        make_selector(fleet, path)
    actor.weight = None
    atomic_json(path, dict(model, observed=["future"]))
    with pytest.raises(ValueError, match="version"):
        make_selector(fleet, path)
    atomic_json(path, dict(model, actor_sha256="unrelated"))
    with pytest.raises(ValueError, match="adaptive"):
        make_selector(fleet, path)


def test_rule_only_decomposition_uses_same_three_way_denominator():
    from scripts.check_rolling_zero import THREE, summarize as summarize_zero

    def row(times):
        return dict(runs={arm: dict(reason="timeout" if t is None else "safe_success",
                                    elapsed=t, active_vessel_s=1., zero_vessel_s=float(arm == "zero"),
                                    confirmed=0, resets=0)
                          for arm, t in zip(THREE, times, strict=True)})

    report = summarize_zero([row([84., 78., 81.]), row([60., None, 30.])])
    assert report["all_three_success"] == 1
    comparisons = report["paired_outcomes_and_joint_success_times"]
    assert comparisons["zero_minus_feedback"]["mean_s"] == -6.
    assert comparisons["rolling_minus_zero"]["mean_s"] == 3.
    assert comparisons["rolling_minus_feedback"]["mean_s"] == -3.
    assert comparisons["rolling_minus_zero"]["gained"] == 1
