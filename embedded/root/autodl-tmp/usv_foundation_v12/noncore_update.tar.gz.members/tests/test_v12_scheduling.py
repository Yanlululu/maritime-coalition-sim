"""Twelve focused contracts. Fixtures are never claimed as research evidence."""
from copy import deepcopy
from itertools import permutations
import json
import os
from pathlib import Path

import numpy as np
import pytest

from scheduling import (BaseEfficacyEstimator, CalibratedEfficacyEstimator, ConstraintViolation,
    EfficacyEstimate, Fixed3Parallel, GenericALNS, HeteroMRTAWrapper, LexicographicObjective,
    NearestDistance, NoReinforcement, NominalStatePredictor, SADCHERWrapper, ScheduleDecision,
    TorchAttentionBackend, check_hard_constraints, compare_objectives, decode_plan,
    fit_efficacy_calibration, run_mission, smoke_attention_wrappers, validate_decision,
    EXECUTION_POLICY_VERSION, FleetExecutionController, ensure_fleet_execution_controller)
from scheduling.attention_baselines import nominal_attention_features
from scheduling.attention_smoke import load_upstream_smoke_backend
from scheduling.model_core import rank_objective_candidates


def state_fixture(n=6, tasks=3, active=False):
    state = {"time": 0.0, "n_usv": n, "n_targets": tasks,
             "config": {"p_min": .8, "epsilon_p": .01, "usv_max_speed": 3.0, "phi_gap_max": 2.8},
             "usvs": [{"id": i, "position": [0., 0.], "velocity": [0., 0.],
                       "heading": 0., "body_velocity": [0., 0., 0.],
                       "status": "IDLE", "target_id": -1} for i in range(n)],
             "targets": [{"id": j, "position": [float(j), 0.], "velocity": [0., 0.],
                          "max_speed": 0., "max_turn_rate": 0., "agility": 1., "difficulty": "low",
                          "deadline": 500., "confirmed": False, "members": [], "effective": [],
                          "hold": 0., "max_gap": 6.28, "radius": 0., "T_hold": 8.,
                          "hold_resets": 0, "started_at": None} for j in range(tasks)]}
    if active:
        state["targets"][0].update(members=[0, 1, 2], effective=[0, 1, 2], max_gap=2.1, started_at=0.)
        for uid in range(3):
            state["usvs"][uid].update(status="ENGAGED", target_id=0)
    return state


class FlatEstimator(BaseEfficacyEstimator):
    def estimate(self, global_state, target_id, members, *, start_time, arrival_times):
        return EfficacyEstimate(.9, 10.)


class NeedFiveEstimator(FlatEstimator):
    def estimate(self, global_state, target_id, members, *, start_time, arrival_times):
        return EfficacyEstimate(.9 if target_id == 0 or len(members) >= 5 else .3, 10.)


class UrgentEstimator(FlatEstimator):
    def estimate(self, global_state, target_id, members, *, start_time, arrival_times):
        return EfficacyEstimate(.9 if target_id != 1 or start_time <= 3. else .1, 10.)


def test_complete_initial_coalitions_wait_for_real_release_with_idle_triple():
    state = state_fixture(tasks=2, active=True)
    before = deepcopy(state)
    for scheduler in (NearestDistance(NeedFiveEstimator()), NoReinforcement(NeedFiveEstimator())):
        decision = scheduler.schedule(state)
        assert not decision.new_coalitions and not decision.reinforcements
        assert len(decision.pending_coalitions[1]) == 5
        assert decision.metadata["wait_for_crew"][0]["wait_despite_idle_triple"]
        assert set(decision.pending_coalitions[1]) & {0, 1, 2}
        validate_decision(state, decision, require_complete_plan=True)
        unreleased = deepcopy(state)
        unreleased["time"] = 100.
        assert not scheduler.schedule(unreleased).new_coalitions
        released = deepcopy(unreleased)
        released["targets"][0].update(confirmed=True, members=[], effective=[])
        for u in released["usvs"]:
            u.update(status="IDLE", target_id=-1)
        actual = scheduler.schedule(released)
        assert len(actual.new_coalitions[0]["members"]) == 5
        assert not actual.reinforcements
    assert state == before


def test_current_constraints_reject_withdrawal_mutex_and_size_overflow():
    state = state_fixture(n=9, tasks=2, active=True)
    invalid = [ScheduleDecision(new_coalitions=[{"target_id": 1, "members": [0, 3, 4]}]),
               ScheduleDecision(new_coalitions=[{"target_id": 1, "members": [3, 4]}]),
               ScheduleDecision(new_coalitions=[{"target_id": 0, "members": [3, 4, 5]}]),
               ScheduleDecision(reinforcements=[{"target_id": 0, "members": [3, 4, 5, 6]}]),
               ScheduleDecision(reinforcements=[{"target_id": 0, "members": [0]}]),
               ScheduleDecision(new_coalitions=[{"target_id": 1, "members": [3, 4, 5]}],
                                reinforcements=[{"target_id": 0, "members": [3]}])]
    for decision in invalid:
        with pytest.raises(ConstraintViolation):
            validate_decision(state, decision)
    legal = ScheduleDecision(reinforcements=[{"target_id": 0, "members": [3, 4, 5]}],
                             pending_order=[1], pending_coalitions={1: [0, 6, 7]})
    decoded = decode_plan(state, legal, FlatEstimator())
    assert decoded.timings[0].members == (0, 1, 2, 3, 4, 5)
    assert decoded.timings[1].dispatch_time >= decoded.timings[0].release_time
    assert not check_hard_constraints(state, legal, require_complete_plan=True)


def test_nominal_cv_at_dispatch_and_active_deadline_reference_never_rolls_physics():
    state = state_fixture(tasks=2, active=True)
    state["time"] = 10.
    state["targets"][1].update(position=[20., 0.], velocity=[1., 0.], deadline=100.)
    state["usvs"][3]["velocity"] = [.25, 0.]
    before = deepcopy(state)
    class RecordingEstimator(FlatEstimator):
        def __init__(self): self.seen = {}
        def estimate(self, global_state, target_id, members, **kwargs):
            self.seen[target_id] = deepcopy(global_state)
            return super().estimate(global_state, target_id, members, **kwargs)
    estimator = RecordingEstimator()
    plan = ScheduleDecision(pending_order=[1], pending_coalitions={1: [0, 1, 3]})
    decoded = decode_plan(state, plan, estimator)
    active, future = decoded.timings[0], decoded.timings[1]
    assert active.diagnostics["deadline_reference"] == "current_time"
    assert future.planned_start == future.dispatch_time == 20.
    assert future.start_time > future.planned_start  # b_j is not arrival.
    assert estimator.seen[1]["time"] == 20.
    assert future.nominal_state["target_position"] == [30., 0.]
    assert future.nominal_state["member_positions"][3] == [2.5, 0.]
    assert future.diagnostics["remaining_deadline_s"] == 80.
    assert state == before
    assert NominalStatePredictor().predict(state, 30.)["targets"][1]["position"] == [40., 0.]


def test_incremental_decode_matches_full_with_shared_members_and_reinforcement():
    state, estimator = state_fixture(active=True), FlatEstimator()
    plan = ScheduleDecision(pending_order=[1, 2], pending_coalitions={1: [0, 3, 4], 2: [1, 4, 5]})
    old = decode_plan(state, plan, estimator)
    plan.pending_coalitions[2] = [2, 3, 5]
    inc = decode_plan(state, plan, estimator, previous=old, changed_from=1)
    full = decode_plan(state, plan, estimator)
    assert inc.timings == full.timings and inc.objective == full.objective
    assert inc.reused_prefix == 1 and inc.recomputed_tasks == 1
    assert inc.timings[2].dispatch_time >= inc.timings[1].release_time
    plan.reinforcements = [{"target_id": 0, "members": [5]}]
    inc = decode_plan(state, plan, estimator, previous=inc, changed_from=2)
    assert inc.reused_prefix == 0 and inc.timings == decode_plan(state, plan, estimator).timings


def test_epsilon_lexical_tolerance_and_sa_use_same_preregistered_rule():
    a, b = LexicographicObjective(.10, 100.), LexicographicObjective(.105, 50.)
    assert compare_objectives(a, b) > 0 and b < a
    assert LexicographicObjective(.12, 1.) > a
    assert LexicographicObjective(.11, 50.) < a
    with pytest.raises(ValueError): compare_objectives(a, b, epsilon_p=.02)
    bad = state_fixture(tasks=1)
    bad["config"]["epsilon_p"] = .02
    with pytest.raises(ValueError): decode_plan(bad, ScheduleDecision(), require_complete_plan=False)
    scheduler = GenericALNS(FlatEstimator())
    assert scheduler._sa_accept(a, b, .1, 1., 100.)[-1] == "nonworsening"
    assert scheduler._sa_accept(b, a, .1, 1., 100.)[-1] == "makespan"
    assert scheduler._sa_accept(a, LexicographicObjective(.2, 1.), .1, 1., 100.)[-1] == "shortfall"
    cycle = [LexicographicObjective(0., 30.), LexicographicObjective(.006, 20.), LexicographicObjective(.012, 10.)]
    assert cycle[1] < cycle[0] and cycle[2] < cycle[1] and cycle[0] < cycle[2]
    for enumeration in permutations(cycle):
        assert rank_objective_candidates(enumeration) == [cycle[1], cycle[0], cycle[2]]
    class CycleEstimator(FlatEstimator):
        def estimate(self, global_state, target_id, members, **kwargs):
            objective = cycle[len(members) - 3]
            return EfficacyEstimate(.8 - objective.shortfall, objective.makespan)
    state = state_fixture(n=5, tasks=1)
    scheduler = GenericALNS(CycleEstimator(), iterations=3, seed=2)
    options = scheduler._insertion_options(state, ScheduleDecision(), 0)
    assert [len(option[2]) for option in options[:3]] == [4, 3, 5]
    repaired = scheduler.regret2_repair(state, ScheduleDecision(), [0])
    assert len(repaired.pending_coalitions[0]) == 4
    assert repaired.metadata["repair_trace"][0]["reference_shortfall"] == 0.
    assert repaired.metadata["repair_trace"][0]["regret_shortfall"] == 0.
    assert repaired.metadata["repair_trace"][0]["regret_makespan"] == 10.
    class ForcedCycleSearch(GenericALNS):
        def _search_seed(self, state):
            return ScheduleDecision(pending_order=[0], pending_coalitions={0: [0, 1, 2]})
        def _roulette(self, stats):
            name = "random_remove" if "random_remove" in stats else "greedy_repair"
            return name, 0., 1.
        def greedy_repair(self, state, partial, removed):
            self.next_size = getattr(self, "next_size", 3) + 1
            return ScheduleDecision(pending_order=[0], pending_coalitions={0: list(range(self.next_size))})
    searched = ForcedCycleSearch(CycleEstimator(), iterations=2).schedule(state)
    assert len(searched.new_coalitions[0]["members"]) == 4  # Current may drift to C; archive retains B.
    assert searched.metadata["reference_shortfall"] == 0.
    assert searched.metadata["archive_candidates"] == 3
    assert searched.metadata["alns_operator_history"][-1]["current_after"][0] == pytest.approx(.012)


def test_generic_alns_adapts_five_operators_and_changes_executed_dispatch():
    state = state_fixture(n=3, tasks=2)
    state["config"]["usv_max_speed"] = 1.
    state["targets"][0]["position"] = [1., 0.]
    state["targets"][1]["position"] = [2., 0.]
    estimator = UrgentEstimator()
    assert NearestDistance(estimator).schedule(state).new_coalitions[0]["target_id"] == 0
    scheduler = GenericALNS(estimator, iterations=32, seed=21)
    decision = scheduler.schedule(state)
    history = decision.metadata["alns_operator_history"]
    assert {r["destroy"] for r in history} == {"random_remove", "worst_remove", "related_remove"}
    assert {r["repair"] for r in history} == {"greedy_repair", "regret2_repair"}
    assert any(r["weights_before"] != r["weights_after"] for r in history)
    assert all(0 <= r["sa_probability"] <= 1 for r in history)
    assert history[-1]["temperature"] < history[0]["temperature"]
    assert decision.new_coalitions[0]["target_id"] == 1
    assert decode_plan(state, decision, estimator).objective.shortfall == 0.
    validate_decision(state, decision, require_complete_plan=True)


def test_no_reinforcement_differs_from_fixed_triples_and_keeps_active_members():
    state = state_fixture(tasks=2)
    no = NoReinforcement(NeedFiveEstimator()).schedule(state)
    fixed = Fixed3Parallel(NeedFiveEstimator()).schedule(state)
    assert sorted(len(c["members"]) for c in fixed.new_coalitions) == [3, 3]
    assert any(len(m) == 5 for m in [*[c["members"] for c in no.new_coalitions], *no.pending_coalitions.values()])
    active = state_fixture(tasks=1, active=True)
    active["time"] = 40.
    active["targets"][0].update(effective=[0, 1], max_gap=3.5, hold_resets=3)
    assert not NoReinforcement(FlatEstimator()).schedule(active).reinforcements
    decision = NearestDistance(FlatEstimator()).schedule(active)
    assert decision.reinforcements
    decoded = decode_plan(active, decision, FlatEstimator())
    assert {0, 1, 2} <= set(decoded.timings[0].members) and len(decoded.timings[0].members) <= 6


def calibration_rows():
    rows = []
    for tier in ("low", "medium", "high"):
        for size in range(3, 7):
            for success in (True, False):
                state = state_fixture(tasks=1)
                state["targets"][0]["difficulty"] = tier
                rows.append({"split": "dev", "planning_global_state": state, "target_id": 0,
                             "members": list(range(size)), "target_confirmed": success,
                             "remaining_confirmation_time_s": 12. if success else None,
                             "future_elapsed_s": 12. if success else 180., "future_horizon_s": 180.,
                             "physics_steps": 240 if success else 3600, "scene_id": f"unit-{len(rows)}",
                             "checkpoint_sha256": "a" * 64, "state_hash_before": f"{len(rows):064x}",
                             "state_hash_after": f"{len(rows):064x}"})
    return rows


def test_empirical_calibration_weights_correct_reference_distribution_and_keep_counts():
    plain = calibration_rows()
    weighted = deepcopy(plain)
    for index, row in enumerate(weighted):
        row.update(sampling_protocol="natural-landmarks-v12", natural_distribution_calibration_eligible=True,
                   sampling_weight=4. if row["target_confirmed"] else 1.,
                   reference_joint_probability=.4 if row["target_confirmed"] else .1,
                   proposal_joint_probability=.1, right_censored=False, future_horizon_s=180.+index)
        row["planning_global_state"]["targets"][0]["deadline"] = row["future_horizon_s"]
        row.update(source_deadline_s=row["future_horizon_s"], snapshot_time_s=0.,
                   target_spec={"deadline": row["future_horizon_s"]})
        if not row["target_confirmed"]: row["future_elapsed_s"] = row["future_horizon_s"]
    original = deepcopy(weighted)
    raw = fit_efficacy_calibration(plain)
    fitted = fit_efficacy_calibration(weighted)
    cell = fitted["parameters"]["bins"]["3:low"]
    assert cell["n"] == 2 and cell["success"] == cell["fail"] == 1
    assert cell["effective_n"] == pytest.approx(25/17)
    assert cell["probability"] > raw["parameters"]["bins"]["3:low"]["probability"]
    assert fitted["weighting"]["field"] == "sampling_weight" and weighted == original
    assert len(fitted["parameters"]["bins"]) == 12
    estimator = CalibratedEfficacyEstimator(fitted)
    assert estimator.horizon_policy == "natural_task_deadline"
    later = state_fixture(tasks=1)
    later["time"] = 10.; later["targets"][0]["deadline"] = 500.
    prediction = estimator.estimate(later, 0, [0, 1, 2], start_time=10., arrival_times={0: 10., 1: 10., 2: 10.})
    assert prediction.diagnostics["prediction_horizon_s"] == 490.  # No max-training-H cap.
    CalibratedEfficacyEstimator(raw)
    unsafe = deepcopy(weighted)
    unsafe[0].update(collision=True, safe_target_confirmation=False)
    unsafe_fit = fit_efficacy_calibration(unsafe)
    assert unsafe_fit["provenance"]["successes"] == fitted["provenance"]["successes"] - 1
    assert unsafe_fit["parameters"]["bins"]["3:low"]["success"] == 0
    bad_identity = deepcopy(weighted)
    bad_identity[0]["snapshot_time_s"] = 1.
    with pytest.raises(ValueError, match="identity"): fit_efficacy_calibration(bad_identity)
    weighted[0]["sampling_weight"] = 3.
    with pytest.raises(ValueError, match="ratio"): fit_efficacy_calibration(weighted)


def test_calibration_rejects_all_pressure_versions_even_with_eligible_flag():
    rows = calibration_rows()
    for protocol in ("pressure-v1", "pressure-v2", "pressure-future"):
        rows[0].update(sampling_protocol=protocol, natural_distribution_calibration_eligible=True)
        with pytest.raises(ValueError, match="ineligible"): fit_efficacy_calibration(rows)
    rows[0].update(sampling_protocol="natural-original", natural_distribution_calibration_eligible=False)
    with pytest.raises(ValueError, match="ineligible"): fit_efficacy_calibration(rows)
    rows[0].update(natural_distribution_calibration_eligible=True, sampling_weight=0.)
    with pytest.raises(ValueError, match="positive"): fit_efficacy_calibration(rows)


def test_attention_requires_honest_backend_and_complete_checkpoint(tmp_path):
    import torch
    with pytest.raises(ValueError): HeteroMRTAWrapper()
    with pytest.raises(ValueError): SADCHERWrapper()
    backend = load_upstream_smoke_backend("HeteroMRTA", seed=1)
    with pytest.raises(ValueError, match="untrained smoke"):
        TorchAttentionBackend(backend.model, family="HeteroMRTA", provenance=backend.provenance)
    checkpoint = tmp_path / "partial.pt"
    torch.save({"state_dict": {}}, checkpoint)
    with pytest.raises(RuntimeError):
        TorchAttentionBackend(backend.model, family="HeteroMRTA", checkpoint=checkpoint,
                              provenance={**{k: v for k, v in backend.provenance.items() if k != "checkpoint_sha256"}, "training_steps": 1})


def test_attention_full_upstream_networks_execute_physical_smoke_and_shared_masks():
    source = os.environ.get("SADCHER_SOURCE_ROOT")
    if not source:
        pytest.skip("Set SADCHER_SOURCE_ROOT to pinned external research cache; never claim unexecuted smoke passed.")
    receipt = smoke_attention_wrappers(sadcher_source_root=source)
    assert receipt["passed"] and len(receipt["receipts"]) == 2
    for row in receipt["receipts"]:
        assert row["training_status"] == "untrained_smoke" and not row["performance_evaluated"]
        assert row["backend"]["checkpoint_sha256"] is None
        assert row["physical_steps"] == 8 and row["physical_elapsed_s"] == pytest.approx(.4)
        assert row["shared_validator"] == "PASS"
    # Explicit score fixtures exercise full-crew busy masking; not policy evidence.
    class ScoreFixture:
        family = "SADCHER"
        provenance = {"training_status": "unit_fixture_not_network"}
        def predict(self, state, current):
            features = nominal_attention_features(state, current)
            scores = np.zeros((6, 3)); scores[:, 1] = [3., 3., -1., 3., 3., 3.]
            return features, scores
    state = state_fixture(tasks=2, active=True)
    decision = SADCHERWrapper(ScoreFixture(), FlatEstimator()).schedule(state)
    assert not decision.new_coalitions and not decision.reinforcements
    assert len(decision.pending_coalitions[1]) == 5
    assert not check_hard_constraints(state, decision, require_complete_plan=True)
    json.dumps(receipt, allow_nan=False)


def test_wait_events_measure_physical_time_and_dispatch_after_observed_release():
    class EventWorld:
        def __init__(self):
            self.snapshot = state_fixture(tasks=2, active=True)
            self.time = 0.; self.done = False; self.reason = "running"; self.assignments = []
        def global_state(self): return deepcopy(self.snapshot)
        def apply_decision(self, decision):
            for item in decision.new_coalitions:
                self.snapshot["targets"][item["target_id"]].update(members=item["members"], started_at=self.time)
                for uid in item["members"]: self.snapshot["usvs"][uid].update(status="APPROACHING", target_id=item["target_id"])
        def step(self, action):
            self.time += .2; self.snapshot["time"] = self.time
            if self.time >= .4 and not self.snapshot["targets"][0]["confirmed"]:
                self.snapshot["targets"][0].update(confirmed=True, members=[], effective=[])
                for u in self.snapshot["usvs"]: u.update(status="IDLE", target_id=-1)
    class Controller:
        # This clock-only fixture already supplies execution-layer actions;
        # the actual physical adapter is exercised below in the same contract.
        execution_policy = EXECUTION_POLICY_VERSION
        def act(self, world): return np.zeros((6, 2))
    result = run_mission(EventWorld(), Controller(), NoReinforcement(NeedFiveEstimator()), max_steps=3)
    waits = [e for e in result.events if e["kind"] == "wait_for_crew_finished"]
    assert len(waits) == 1 and waits[0]["duration_s"] == pytest.approx(.4)
    assert waits[0]["actual_wait"] and waits[0]["outcome"] == "dispatched"
    starts = [e for e in result.events if e["kind"] == "task_started"]
    assert starts[0]["time"] == .4 and len(starts[0]["members"]) == 5
    assert not result.constraint_violations and result.makespan == pytest.approx(.6)

    from contextlib import contextmanager
    from env.scenarios import generate_scene
    from env.world import World

    class PolicyFixture:
        """Interface fixture with nonzero lambdas, not a trained-policy claim."""
        baseline = "unit_fixture"
        def __init__(self): self.bias = 0.; self.frozen = False
        def action_details(self, world):
            return {"action": np.full((6, 2), .125 + self.bias, dtype=np.float32),
                    "theta": np.linspace(.1, .6, 6, dtype=np.float32)[:, None],
                    "decision": np.full((6, 2), .25, dtype=np.float32),
                    "role_maps": {"fixture": "preserve"}}
        def save_state(self): return dict(bias=self.bias, frozen=self.frozen)
        def restore_state(self, state): self.bias, self.frozen = state["bias"], state["frozen"]
        @contextmanager
        def frozen_configuration(self, target_id=None):
            old = self.frozen; self.frozen = True
            try: yield self
            finally: self.frozen = old
        def set_coalition_config(self, world, pi, lambdas=None, target_id=0):
            return world.set_coalition_config(pi, lambdas, target_id=target_id)

    scene = generate_scene(6, 2, 71)
    scene["initial_assignments"] = [0, 0, 0, -1, -1, -1]
    scene["usv_state"] = [[x, y, 0., 0., 0., 0.] for x, y in
                          [(0., 0.), (0., 20.), (0., -20.), (60., 0.), (80., 20.), (80., -20.)]]
    scene["target_pos"] = [[-50., 80.], [45., 0.]]
    scene["target_velocity"][1] = [float(np.linalg.norm(scene["target_velocity"][1])), 0.]
    scene["current"] = [0., 0.]
    world, policy = World(scene), PolicyFixture()
    controller = ensure_fleet_execution_controller(policy)
    assert isinstance(controller, FleetExecutionController)
    assert ensure_fleet_execution_controller(controller) is controller
    assert FleetExecutionController(controller).controller is policy
    timed_fixture = Controller()  # only act + the execution marker are required
    assert ensure_fleet_execution_controller(timed_fixture) is timed_fixture
    physical_snapshot, controller_snapshot = world.save_state(), controller.save_state()
    nominal, executed = policy.action_details(world), controller.action_details(world)
    active = world.assignments >= 0
    assert np.array_equal(executed["action"][active], nominal["action"][active])
    assert executed["action"].dtype == nominal["action"].dtype
    assert executed["theta"] .tobytes() == nominal["theta"].tobytes()
    assert np.array_equal(executed["decision"], nominal["decision"])
    assert executed["role_maps"] == nominal["role_maps"]
    assert np.array_equal(executed["policy_action"], nominal["action"])
    assert np.array_equal(executed["idle_override"], ~active)
    assert executed["execution_policy"] == EXECUTION_POLICY_VERSION
    assert world.time == 0. and np.array_equal(world.state, physical_snapshot["payload"]["state"])
    world.target_vel[1] *= -1
    reversed_velocity = controller.action_details(world)
    assert not np.array_equal(executed["action"][3], reversed_velocity["action"][3])
    assert np.array_equal(executed["action"][active], reversed_velocity["action"][active])
    world.confirmed[1] = True
    exited = controller.act(world)
    world.target_pos[1] = world.state[3, :2] + [.01, 0.]
    world.target_vel[1] = [1000., -1000.]
    assert np.array_equal(controller.act(world), exited)  # exited history is not an obstacle
    world.restore_state(physical_snapshot)
    with controller.frozen_configuration(target_id=0) as bound:
        assert bound is controller and policy.frozen
        assert np.array_equal(bound.act(world), executed["action"])
    assert not policy.frozen
    controller.set_coalition_config(world, [0, 1, 2], [.2, .3, .4], target_id=0)
    assert world.coalition_configs[0]["lambdas"] == [.2, .3, .4]
    policy.bias = .2
    controller.restore_state(controller_snapshot)
    world.restore_state(physical_snapshot)
    assert np.array_equal(controller.act(world), executed["action"])
    world.step(controller.act(world))
    successor, target_successor, next_time = world.state.copy(), world.target_pos.copy(), world.time
    world.restore_state(physical_snapshot); controller.restore_state(controller_snapshot)
    world.step(controller.act(world))
    assert np.array_equal(world.state, successor) and np.array_equal(world.target_pos, target_successor)
    assert world.time == next_time

    class ActOnly:
        def act(self, world): return np.zeros((world.n_usv, 2), dtype=np.float64)
    world.restore_state(physical_snapshot)
    expected_action = ensure_fleet_execution_controller(ActOnly()).act(world)
    observed = []
    run_mission(world, ActOnly(), NoReinforcement(NeedFiveEstimator()), max_steps=1,
                step_callback=lambda _before, _after, action: observed.append(action.copy()))
    assert np.array_equal(observed[0], expected_action)  # engine installs the common executor
