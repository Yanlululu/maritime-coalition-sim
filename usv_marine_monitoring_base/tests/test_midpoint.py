"""Joint explicit midpoint dynamics and physical event boundaries."""
import numpy as np
import pytest

from data.records import decode_snapshot, encode_snapshot, snapshot_hash
from env.dynamics import derivative, to_thrust, wrap
from env.scenarios import generate_scene
from env.world import COURSE_FRAME, World


def ring_scene(count=1):
    scene = generate_scene(3*count, count, 1000)
    angles = np.arange(3)*2*np.pi/3
    states = np.zeros((3*count, 6))
    for j in range(count):
        center = [100.*j, 0.]
        states[j*3:(j+1)*3, :2] = center + 16.*np.column_stack((np.cos(angles), np.sin(angles)))
        scene["target_pos"][j] = center
        scene["target_heading"][j] = 0.
        scene["target_velocity"][j] = [0., 0.]
        scene["targets"][j] = dict(id=j, mode="linear", difficulty="low", agility=1.,
                                    max_turn_rate=0., max_speed=0., cruise_heading=0.,
                                    cruise_speed=0., acceleration_max=.6, response_time=1., deadline=100.)
    scene.update(usv_state=states.tolist(), current=[0., 0.],
                 initial_assignments=np.repeat(np.arange(count), 3).tolist())
    return scene


def coast(w):
    return np.full((w.n_usv, 2), -1./3.)


def test_legacy_default_and_explicit_option_agree_without_adding_a_snapshot_field():
    scene = generate_scene(9, 4, 1003)
    original = World(scene)
    legacy = World(scene, {"integrator": "legacy"})
    assert "integrator" not in original.config
    with pytest.raises(ValueError, match="integrator"):
        World(scene, {"integrator": "implicit"})
    for action in np.random.default_rng(4).uniform(-1., 1., (5, 9, 2)):
        np.testing.assert_array_equal(original.step(action), legacy.step(action))
    for field in ("state", "target_pos", "target_vel", "target_heading", "hold"):
        np.testing.assert_array_equal(getattr(original, field), getattr(legacy, field))
    assert original.time == legacy.time and original.physics_steps == legacy.physics_steps == 20


def test_coupled_midpoint_uses_predicted_hulls_target_heading_and_bounded_speed():
    scene = ring_scene()
    scene["usv_state"] = [[0., 12., 0., 2., 0., 0.], [-60., 20., 0., 0., 0., 0.],
                          [70., -20., 0., 0., 0., 0.]]
    scene["target_velocity"] = [[.8, 0.]]
    scene["targets"][0].update(mode="apf", apf_gain=.8, rho_target=30., response_time=.8,
                               max_speed=2., cruise_speed=1.2, max_turn_rate=5.)
    w = World(scene, {"integrator": "midpoint"})
    start, h = w.state.copy(), .05
    action = np.array([[1., -.3], [-.1, .2], [.6, .3]])
    thrust = to_thrust(action)
    half = start + .5*h*derivative(start, thrust, w.current)
    expected = start + h*derivative(half, thrust, w.current)
    expected[:, 2] = wrap(expected[:, 2])

    def apf_rate(delta, heading):
        distance = np.linalg.norm(delta)
        proximity = 1.-distance/30.
        repulsion = .8*delta/distance*proximity**2*(3.-2.*proximity)
        return (np.arctan2(repulsion[1], 1.+repulsion[0])-heading)/.8

    first = apf_rate(-start[0, :2], 0.)
    theta = first*h/2
    last = h*apf_rate(np.array([.8*h/2, 0.])-half[0, :2], theta)
    w.step(action, max_dt=h)
    assert w.physics_steps == 1 and w.safety_filter.calls == 1
    np.testing.assert_allclose(w.state, expected, atol=1.e-13, rtol=0.)
    assert w.target_heading[0] == pytest.approx(last, abs=1.e-13)
    np.testing.assert_allclose(w.target_pos[0], h*(.8+.6*h/2)*np.array([np.cos(theta), np.sin(theta)]))
    np.testing.assert_allclose(w.target_vel[0], (.8+.6*h)*np.array([np.cos(last), np.sin(last)]))


def test_midpoint_converges_quadratically_for_smooth_turn_with_time_varying_reference():
    scene = ring_scene()
    scene["target_velocity"][0] = [1., 0.]
    scene["targets"][0].update(mode="circle", max_speed=1., cruise_speed=1.,
                               max_turn_rate=.4, turn_sign=1)
    # d theta / dt = .55*.4*t - theta, theta(0) = 0, evaluated at t = 1 s.
    exact = .55*.4*np.exp(-1.)
    errors = []
    for dt in (.05, .025, .0125):
        w = World(scene, {"integrator": "midpoint", "dt_sim": dt})
        for _ in range(5):
            w.step(coast(w))
        errors.append(abs(w.target_heading[0]-exact))
    assert np.all((np.array(errors[:-1])/errors[1:]) > 3.8)


def test_earliest_hold_cuts_a_substep_and_releases_exactly_then_resumes():
    scene = ring_scene(2)
    w = World(scene, {"integrator": "midpoint"})
    w.hold[:] = [7.967, 7.983]
    w.step(coast(w))
    assert w.time == pytest.approx(.017) and w.last_completed == [1]
    assert np.all(w.release_time[3:] == w.time) and np.all(w.release_time[:3] == -1.)
    assert w.hold[0] == pytest.approx(7.984)
    w.step(coast(w))
    assert w.reason == "safe_success" and w.time == pytest.approx(.033)
    assert w.control_steps == w.safety_filter.calls == w.physics_steps == 2
    legacy = World(scene)
    legacy.hold[:] = [7.967, 7.983]
    legacy.step(coast(legacy))
    assert legacy.time == .05 and legacy.last_completed == [0, 1]


def test_reset_at_a_candidate_release_does_not_create_an_extra_control_step():
    w = World(ring_scene(), {"integrator": "midpoint"})
    w.hold[0] = 7.983
    w.state[0, 0] = 20.
    w.step(coast(w))
    assert w.hold_resets[0] == 1 and w.hold[0] == 0. and not w.confirmed[0]
    assert w.time == pytest.approx(.2) and w.physics_steps == 5
    assert w.safety_filter.calls == w.control_steps == 1
    w.step(coast(w))
    assert w.time == pytest.approx(.4) and w.physics_steps == 9


def test_collision_precedes_due_hold_and_deadline_is_a_hard_boundary():
    scene = ring_scene(2)
    scene["target_pos"][1] = [21.005, 0.]
    scene["target_velocity"][1] = [-1., 0.]
    scene["target_heading"][1] = np.pi
    scene["targets"][1].update(cruise_heading=np.pi, max_speed=1., cruise_speed=1.)
    w = World(scene, {"integrator": "midpoint"})
    w.hold[0] = 7.983
    w.step(coast(w))
    assert w.reason == "target_collision" and not w.confirmed.any()
    assert not w.last_completed and np.all(w.release_time == -1.)
    assert w.time == pytest.approx(.017)

    scene = ring_scene()
    scene["targets"][0]["deadline"] = .017
    for hold, expected in ((7.982, "timeout"), (7.983, "safe_success")):
        w = World(scene, {"integrator": "midpoint"})
        w.hold[0] = hold
        w.step(coast(w))
        assert w.time == pytest.approx(.017) and w.reason == expected


def test_course_snapshot_roundtrip_and_actual_midpoint_rollout():
    from control.controller import FusionController
    from control.rollout import RolloutCost

    scene = generate_scene(3, 1, 1003)
    w = World(scene, {"integrator": "midpoint", "role_frame": COURSE_FRAME})
    w.step(coast(w))
    snapshot = decode_snapshot(encode_snapshot(w.save_state()))
    trial = World(scene)
    trial.restore_state(snapshot)
    assert trial.config["integrator"] == "midpoint"
    controller = FusionController(baseline="Boids")
    pi, lambdas = [2, 0, 1], [.5]*3
    result = RolloutCost(w, controller).rollout_cost(snapshot, pi, lambdas, .227)
    assert result["physics_steps"] == 5 and result["elapsed"] == pytest.approx(.227)
    assert snapshot_hash(w.save_state()) == snapshot_hash(snapshot)
    trial.set_coalition_config(pi, lambdas)
    trial.step(controller.act(trial))
    trial.step(controller.act(trial), max_dt=.227-.2)
    np.testing.assert_allclose(result["final_state"], trial.state, atol=1.e-12, rtol=0.)
    np.testing.assert_allclose(result["final_target_pos"], trial.target_pos, atol=1.e-12, rtol=0.)
