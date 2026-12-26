"""Invariants for the versioned moving reference and the transfer interface."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from control.course_controller import CourseController
from control.course_feedback import course_action
from control.observations import FUSION_OBSERVATION, FUSION_SCHEMA
from control.rollout import RolloutCost
from data.records import snapshot_hash
from env.scenarios import generate_scene
from env.thesis import generate_batch
from env.world import COURSE_FRAME, World
from scheduling.base import ScheduleDecision
from scheduling.model_core import state_maps
from scheduling.nominal_release import predict_releases


def active():
    scene = generate_batch(6, 2, 8, split="dev", deadline=210.)
    scene["initial_assignments"] = [0, -1, 0, -1, 0, -1]
    return World(scene, dict(role_frame=COURSE_FRAME, integrator="midpoint"))


def test_frame_translates_until_members_change_and_nominal_plan_preserves_roles():
    w = active()
    w.set_coalition_config([2, 0, 1], [0., 0., 0.])
    before = w.references()
    heading = w.reference_heading(0)
    w.target_pos[0] += [2., 4.]
    w.target_vel[0] = [-np.sin(heading), np.cos(heading)]
    assert w.target_reference_heading(0) != pytest.approx(heading)
    np.testing.assert_allclose(w.references(), before + [2., 4.])
    boats, targets = state_maps(w.global_state())
    snapshot = snapshot_hash(w.save_state())
    projected = predict_releases(boats, targets[0], [4, 0, 2], 3., w.config)
    assert snapshot == snapshot_hash(w.save_state())
    np.testing.assert_allclose([projected[i]["reference_position"] for i in (0, 2, 4)],
                               w.references() + 3.*w.target_vel[0])
    w.apply_decision(ScheduleDecision(reinforcements=[dict(target_id=0, members=[3])],
                                     pending_order=[1], pending_coalitions={1: [1, 2, 5]}))
    assert w.reference_heading(0) == pytest.approx(w.target_reference_heading(0))
    assert w.role_mapping()["lambdas_member"] is None
    assert w.role_mapping()["member_ids"] == [0, 2, 3, 4]


def test_transfer_is_explicit_and_candidate_weights_override_policy(monkeypatch):
    def behavior(x, explore):
        assert x.shape == (6, 77) and not explore
        return np.tile(np.array([1., -1., .7]), (len(x), 1))

    actor = SimpleNamespace(policy_mode="fusion", spec=FUSION_OBSERVATION,
                            observation_schema=FUSION_SCHEMA, behavior=behavior)
    monkeypatch.setattr("control.controller.load_actor", lambda checkpoint, device: actor)
    policy = CourseController("dummy", weight=.1)
    w = active()
    default = policy.action_details(w)
    assert default["observation_schema"] == "course-v5-transfer-v1"
    np.testing.assert_allclose(default["action"], .9*default["boids"]+.1*default["decision"])
    w.set_coalition_config([2, 0, 1], [0., .25, 1.])
    result = policy.action_details(w)
    np.testing.assert_array_equal(result["action"][0], result["boids"][0])
    np.testing.assert_array_equal(result["action"][4], result["decision"][4])
    assert result["role_maps"][0]["lambdas_role"] == [.25, 1., 0.]
    assert result["role_maps"][0]["role_frame"] == COURSE_FRAME
    actor.spec = SimpleNamespace(packed_dim=69, schema="legacy")
    with pytest.raises(ValueError, match="77"):
        CourseController("dummy", weight=.1)


def test_no_checkpoint_cannot_silently_supply_a_learned_action_or_change_frame():
    w, policy = active(), CourseController()
    np.testing.assert_array_equal(policy.act(w), course_action(w))
    with pytest.raises(ValueError):
        CourseController(weight=.01)
    with pytest.raises(ValueError):
        policy.act(World(generate_scene(3, 1, 1003)))
    snapshot = w.save_state()
    with pytest.raises(ValueError, match="learned"):
        RolloutCost(w, policy).rollout_cost(snapshot, [0, 1, 2], [.1]*3, .3)
    assert snapshot_hash(snapshot) == snapshot_hash(w.save_state())
    assert policy.save_state() == dict(frozen_configuration=False, frozen_targets=[])


@pytest.mark.parametrize("policy,method,solver", [("course","DispatchBaseline","midpoint"),
                                                   ("legacy","ThesisScheduler","legacy")])
def test_cli_identifies_control_physics_and_fallback(tmp_path, policy, method, solver):
    from scripts.run_thesis_batch import run
    out = tmp_path/"run"
    report = run(generate_batch(6, 3, 0, split="dev", deadline=1.21), out, policy=policy)
    setup = json.loads((out/"plan.json").read_text())
    assert setup["scheduler"] == method and setup["integrator"] == solver
    assert not setup["calibrated"] and not setup["formal"]
    assert report["reason"] == "timeout" and not report["confirmed"]
    if policy == "course":
        assert json.loads((out/"predictions.json").read_text())[0]["local_fallback"]
        assert len(report["dispatches"]) == 2


def test_trace_audit_rejects_a_fusion_or_idle_override_change():
    from scripts.verify_course_execution import actions
    rule = np.zeros((2, 3, 2))
    net = np.ones_like(rule)
    trace = dict(boids=rule, decision=net, policy_action=.1*net, action=.1*net,
                 projected=.1*net, assignments=np.zeros((3, 3), int),
                 theta=np.full((2, 3, 1), .1), idle_override=np.zeros((2, 3), bool))
    assert actions(trace, .1)["active"] == 6
    for key in ("policy_action", "action", "idle_override"):
        modified = dict(trace)
        modified[key] = trace[key].copy()
        modified[key][0, 0] = True
        with pytest.raises(ValueError):
            actions(modified, .1)
