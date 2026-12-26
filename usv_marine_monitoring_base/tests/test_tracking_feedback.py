"""Inertial slot tracking, bounded thrust and direct physical integration."""
from copy import deepcopy
import numpy as np
import pytest

from baselines.tracking_feedback import TrackingFeedback, _pursuit, _slots, _TOP
from env.dynamics import LINEAR_DRAG, QUADRATIC_DRAG, TAU_MAX, TAU_MIN, to_thrust
from env.thesis import generate_batch
from env.world import World
from scheduling import Fixed3Parallel, ensure_fleet_execution_controller


@pytest.mark.parametrize("size", (3, 4, 5, 6))
def test_regular_inertial_slots_fit_across_branch_cut(size):
    angles = np.linspace(np.pi-.35, np.pi+.35, size)
    rel = 30*np.column_stack((np.cos(angles), np.sin(angles)))
    slots = _slots(rel, 16.)
    np.testing.assert_allclose(np.linalg.norm(slots, axis=1), 16.)
    np.testing.assert_allclose(slots.sum(axis=0), 0., atol=1.e-12)
    arcs = np.diff(np.unwrap(np.arctan2(slots[:, 1], slots[:, 0])))
    np.testing.assert_allclose(arcs, 2*np.pi/size)
    np.testing.assert_allclose(_slots(rel[::-1], 16.), slots[::-1], atol=1.e-12)


def test_feedforward_and_transverse_velocity_respect_water_relative_equilibrium():
    assert np.isclose(_TOP*LINEAR_DRAG[0]+_TOP**2*QUADRATIC_DRAG[0], 2*TAU_MAX)
    velocity = np.array([.2, 2.4])
    errors = np.array([[0., 0.], [200., 0.], [0., 200.], [-200., 0.]])
    result = _pursuit(errors, velocity)
    np.testing.assert_allclose(result[0], velocity)
    np.testing.assert_allclose(np.linalg.norm(result[1:], axis=1), _TOP)
    np.testing.assert_allclose(result[[1, 3], 1], velocity[1])
    assert result[2, 1] > velocity[1]


def assigned(index=0):
    w = World(generate_batch(6, 3, index, split="dev", deadline=210.))
    w.apply_decision(Fixed3Parallel().schedule(w.global_state()))
    return w


def test_fixed_references_and_current_only_control_do_not_modify_world():
    w, policy = assigned(), TrackingFeedback()
    state, configs = w.state.copy(), deepcopy(w.coalition_configs)
    command = policy.act(w)
    slots = deepcopy(policy._slots)
    w.target_specs = None
    w.scene = None
    np.testing.assert_array_equal(policy.act(w), command)
    w.target_vel[:] = w.target_vel[:, ::-1]
    alternative = policy.act(w)
    assert not np.array_equal(alternative, command)
    for key, offset in slots.items():
        np.testing.assert_array_equal(policy._slots[key], offset)
    np.testing.assert_array_equal(w.state, state)
    assert w.coalition_configs == configs and w.time == 0.
    fresh = assigned(1)
    np.testing.assert_array_equal(policy.act(fresh), TrackingFeedback().act(fresh))


def test_real_step_retains_projection_and_normalized_thruster_limits():
    w = assigned()
    controller = ensure_fleet_execution_controller(TrackingFeedback())
    for _ in range(10):
        action = controller.act(w)
        assert action.shape == (w.n_usv, 2)
        assert np.isfinite(action).all() and np.max(np.abs(action)) <= 1.
        w.step(action)
        np.testing.assert_allclose(w.last_thrust, to_thrust(w.last_action))
        assert np.all((w.last_thrust >= TAU_MIN) & (w.last_thrust <= TAU_MAX))
    assert w.safety_filter.calls == w.control_steps == 10 and w.physics_steps == 40
    assert w.time == pytest.approx(2.)


def test_braking_uses_measured_closing_even_if_planned_course_is_clear():
    from baselines.tracking_feedback import _separate
    from env.dynamics import earth_velocity

    w = assigned()
    w.target_pos[:] = [[-200., 0.], [200., 0.], [400., 0.]]
    w.state[:] = 0.
    w.state[:, 0] = [0., 8., 30., 50., 70., 90.]
    w.state[1, 2] = np.pi
    w.state[:2, 3] = 1.
    desired = np.zeros((w.n_usv, 2))
    desired[:2, 0] = [-1., 1.]
    _, slow = _separate(w, desired, earth_velocity(w.state))
    assert np.all(slow[:2] > .9)
    w.state[:2, 2] += np.pi
    _, clear = _separate(w, desired, earth_velocity(w.state))
    np.testing.assert_array_equal(clear, 0.)


def test_tracking_cohorts_use_disjoint_development_geometries():
    from scripts.check_tracking import GROUPS, scenes

    cases = list(scenes())
    assert [g for g, _ in cases] == [group for group in GROUPS for _ in range(8)]
    assert len({s["seed"] for _, s in cases if s["split"] == "dev"}) == 24
    assert [s["seed"]-29_400_000 for _, s in cases[-8:]] == [500, 501, 502, 503, 600, 601, 602, 603]
    for _, scene in cases:
        assert {t["deadline"] for t in scene["targets"]} == {scene["config"]["horizon"]}
    for _, scene in cases[8:]:
        assert scene["config"]["horizon"] == 210.


@pytest.mark.parametrize("same_members", (True, False))
def test_release_diagnostics_compare_matching_members_at_actual_release(monkeypatch, same_members):
    from scripts import check_tracking

    def measured(scene, dt, out):
        record = dict(scene="synthetic", arm="tracking", execution={}, dt=dt, reason="safe_success",
                      collision=None, elapsed_s=.2, tasks={0: dict(completion_s=.2, resets=0)})
        trace = dict(time=np.array([0., .2]), state=np.zeros((2, 4, 6)), target_pos=np.zeros((2, 1, 2)))
        ids = [0, 1, 2] if same_members or dt == .05 else [1, 2, 3]
        state = np.zeros((3, 6))
        if dt == .025:
            state[0, 0] = .6
        return record, trace, {0: dict(members=ids, time=.2, state=state)}

    monkeypatch.setattr(check_tracking, "run", measured)
    row = check_tracking.pair(("dev", {}, None, {}, False))
    assert row["review_required"]
    if same_members:
        assert row["differences"] == ["release_position"]
        assert row["release_position_max_m"] == pytest.approx(.6)
    else:
        assert row["differences"] == ["released_members"]
        assert row["matched_release_hulls"] == 0 and row["release_position_max_m"] is None
