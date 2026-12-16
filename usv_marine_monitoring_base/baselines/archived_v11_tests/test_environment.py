"""Environment acceptance: continuous monitoring, physics, lifecycle and replay.

These small tests exercise physical integrations and adversarial linear substep
segments. They do not assert that the empirical safety filter proves safety.
"""

from copy import deepcopy

import numpy as np
import pytest

from env.dynamics import (
    HALF_BEAM,
    LINEAR_DRAG,
    MASS,
    QUADRATIC_DRAG,
    TAU_MAX,
    TAU_MIN,
    advance_hulls,
    derivative,
    earth_velocity,
    to_action,
    to_thrust,
    wrap,
)
from env.geometry import advance_hold, coverage, swept_distance_sq
from env.scenarios import EVAL_SEED_START, generate_scene
from env.targets import advance_targets
from env.world import TERMINAL_REASONS, World
from scheduling import ConstraintViolation, ScheduleDecision


def polar(radius, degrees):
    angles = np.deg2rad(degrees)
    return np.asarray(radius)[..., None] * np.column_stack((np.cos(angles), np.sin(angles)))


def zero_thrust(world):
    # A normalized action of zero means +250 N, not zero physical thrust.
    return np.full((world.n_usv, 2), -1.0 / 3.0)


def stationary_scene(n=3, m=1, *, radius=16.0, required_hold=0.4):
    scene = generate_scene(n, m, seed=1701, difficulty="low")
    scene["current"] = [0.0, 0.0]
    scene["config"].update(safety_enabled=False, T_hold=required_hold, horizon=20.0)
    scene["target_velocity"] = [[0.0, 0.0] for _ in range(m)]
    scene["target_heading"] = [0.0 for _ in range(m)]
    scene["target_pos"] = [[100.0 * j, 0.0] for j in range(m)]
    for spec in scene["targets"]:
        # The v2 contract rejects inactive maneuver fields. This fixture is an
        # explicit stationary physical boundary case, with a zero speed cap.
        for key in ('turn_sign', 'phase', 'sine_frequency', 'bearing_amplitude', 'rho_target', 'apf_gain'):
            spec.pop(key, None)
        spec.update(mode="linear", max_speed=0.0, cruise_speed=0.0, max_turn_rate=0.0, cruise_heading=0.0, deadline=20.0)
    state = np.zeros((n, 6))
    if m == 1:
        state[:, :2] = polar(np.full(n, radius), np.arange(n) * 360.0 / n)
        scene["initial_assignments"] = [0] * n
    else:
        state[:, :2] = np.column_stack((np.arange(n) * 12.0, np.full(n, -60.0)))
        scene["initial_assignments"] = [-1] * n
    scene["usv_state"] = state.tolist()
    return scene


def complete_decision(world, *, new=(), reinforcements=()):
    active = {int(j) for j in world.assignments if j >= 0}
    active.update(int(item["target_id"]) for item in new)
    waiting = [j for j in range(world.n_targets) if j not in active and not world.confirmed[j]]
    return ScheduleDecision(
        new_coalitions=deepcopy(list(new)), reinforcements=deepcopy(list(reinforcements)),
        pending_order=waiting, pending_coalitions={j: [0, 1, 2] for j in waiting},
    )


def assert_lossless_equal(left, right):
    """Compare numeric bytes as well as nested RNG/filter/lifecycle state."""
    if isinstance(left, np.ndarray):
        assert isinstance(right, np.ndarray)
        assert left.dtype == right.dtype and left.shape == right.shape
        assert left.tobytes() == right.tobytes()
    elif isinstance(left, np.random.Generator):
        assert_lossless_equal(left.bit_generator.state, right.bit_generator.state)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_lossless_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert type(left) is type(right) and len(left) == len(right)
        for a, b in zip(left, right):
            assert_lossless_equal(a, b)
    elif isinstance(left, (float, np.floating)) and np.isnan(left):
        assert np.isnan(right)
    elif hasattr(left, "__dict__"):
        assert type(left) is type(right)
        assert_lossless_equal(left.__dict__, right.__dict__)
    else:
        assert left == right


@pytest.mark.parametrize("failure", ["insufficient_effective_members", "angular_gap", "unsafe"])
def test_each_coverage_or_safety_failure_immediately_resets_hold(failure):
    relative = polar(np.full(3, 16.0), [0.0, 120.0, 240.0])
    safe = True
    if failure == "insufficient_effective_members":
        relative[0] = [20.0, 0.0]
    elif failure == "angular_gap":
        relative = polar(np.full(3, 16.0), [0.0, 20.0, 40.0])
    else:
        safe = False
    hold, complete, resets = advance_hold(0.6, relative, relative, 0.05, 13.0, 19.0, np.deg2rad(160), 1.0, safe=safe)
    assert hold == 0.0
    assert not complete
    assert resets == 1


def test_four_member_coalition_needs_three_effective_members_not_all_four():
    relative = np.vstack((polar(np.full(3, 16.0), [0.0, 120.0, 240.0]), [30.0, 0.0]))
    valid, effective, _ = coverage(relative, 13.0, 19.0, np.deg2rad(160))
    assert valid and effective.tolist() == [True, True, True, False]
    hold, complete, resets = advance_hold(0.1, relative, relative, 0.05, 13.0, 19.0, np.deg2rad(160), 1.0)
    assert hold == pytest.approx(0.15)
    assert not complete and resets == 0


def test_radial_failure_inside_substep_is_found_even_with_valid_endpoints():
    start = polar(np.full(3, 16.0), [0.0, 120.0, 240.0])
    end = polar(np.full(3, 16.0), [120.0, 240.0, 360.0])
    args = (13.0, 19.0, np.deg2rad(160))
    assert coverage(start, *args)[0] and coverage(end, *args)[0]
    assert not coverage((start + end) / 2.0, *args)[0]
    hold, complete, resets = advance_hold(0.7, start, end, 0.2, *args, 0.8)
    assert not complete
    assert 0.0 < hold < 0.1
    assert resets >= 1


def test_angular_failure_inside_substep_is_found_with_all_radii_valid():
    start = polar(np.array([18.9, 13.1, 16.0]), [0.0, 155.0, 270.0])
    end = polar(np.array([13.1, 18.9, 16.0]), [40.0, 195.0, 310.0])
    args = (13.0, 19.0, np.deg2rad(160))
    assert coverage(start, *args)[0] and coverage(end, *args)[0]
    valid_middle, effective_middle, gap = coverage((start + end) / 2.0, *args)
    assert effective_middle.all() and not valid_middle and gap > args[2]
    assert np.all(swept_distance_sq(start, end) >= args[0] ** 2)
    hold, complete, resets = advance_hold(0.4, start, end, 0.2, *args, 0.6)
    assert not complete and resets >= 1
    assert 0.0 < hold < 0.1


def test_valid_geometry_at_time_zero_is_not_instant_completion():
    world = World(stationary_scene(required_hold=0.07))
    assert world.valid_counts[0] == 3
    assert world.hold[0] == 0.0 and not world.confirmed[0] and world.time == 0.0
    world.step(zero_thrust(world), max_dt=0.05)
    assert not world.confirmed[0]
    assert world.hold[0] == pytest.approx(0.05)
    world.step(zero_thrust(world))
    assert world.confirmed[0]
    assert 0.07 <= world.completion_times[0] <= 0.07 + world.dt_sim + 1e-10
    assert world.time == world.completion_times[0]
    assert world.reason == "safe_success" and world.minimum_separation >= world.r_safe


@pytest.mark.parametrize("n,m", [(3, 1), (4, 1), (5, 1), (6, 1), (6, 3), (9, 4)])
def test_generated_evaluation_scenes_start_outside_monitoring_rings(n, m):
    scene = generate_scene(n, m, EVAL_SEED_START + n * 10 + m, split="eval")
    world = World(scene)
    distances = np.linalg.norm(world.state[:, None, :2] - world.target_pos[None], axis=-1)
    assert np.all(distances > world.r_max)
    assert not world.confirmed.any() and np.all(world.hold == 0.0)


def test_world_fsm_has_four_states_and_zero_delay_release_at_confirmation():
    scene = stationary_scene(radius=19.02, required_hold=0.4)
    state = np.asarray(scene["usv_state"])
    state[:, 2] = wrap(np.deg2rad([0.0, 120.0, 240.0]) + np.pi)
    state[:, 3] = 1.0
    scene["usv_state"] = state.tolist()
    world = World(scene)
    assert set(world.status) == {"APPROACHING"}
    world.step(zero_thrust(world))
    assert set(world.status) == {"ENGAGED"}
    while not world.done:
        world.step(zero_thrust(world))
    assert world.reason == "safe_success"
    assert world.completion_times[0] > world.T_hold
    for uid in range(3):
        history = [item for item in world.lifecycle if item["usv_id"] == uid]
        states = {item["previous"] for item in history} | {item["status"] for item in history}
        assert states == {"IDLE", "APPROACHING", "ENGAGED", "RELEASED"}
        released = next(item for item in history if item["status"] == "RELEASED")
        idle = next(item for item in history if item["previous"] == "RELEASED" and item["status"] == "IDLE")
        assert released["time"] == idle["time"] == world.completion_times[0] == world.release_time[uid]
    assert np.all(world.assignments == -1) and set(world.status) == {"IDLE"}


def test_global_state_accepts_generated_target_ids_and_reports_physical_state():
    world = World(generate_scene(6, 3, seed=1891))
    snapshot = world.global_state()
    assert [t["id"] for t in snapshot["targets"]] == [0, 1, 2]
    assert snapshot["time"] == world.time
    assert np.array_equal([u["position"] for u in snapshot["usvs"]], world.state[:, :2])
    assert np.array_equal([u["body_velocity"] for u in snapshot["usvs"]], world.state[:, 3:])
    snapshot["usvs"][0]["position"][0] += 1.0
    assert snapshot["usvs"][0]["position"][0] != world.state[0, 0]


def test_dispatch_changes_membership_without_changing_physics_or_clock():
    world = World(generate_scene(6, 3, seed=1891))
    physical = {name: getattr(world, name).copy() for name in ("state", "target_pos", "target_vel", "target_heading", "current")}
    before_time, before_steps = world.time, world.physics_steps
    rng_state = deepcopy(world.rng.bit_generator.state)
    decision = complete_decision(world, new=[{"target_id": 0, "members": [0, 1, 2]}])
    world.apply_decision(decision)
    for name, value in physical.items():
        assert getattr(world, name).tobytes() == value.tobytes()
    assert world.time == before_time and world.physics_steps == before_steps
    assert world.rng.bit_generator.state == rng_state
    assert world.assignments.tolist() == [0, 0, 0, -1, -1, -1]
    assert set(world.status[:3]) == {"APPROACHING"}


def test_world_accepts_append_only_reinforcement_up_to_six():
    world = World(generate_scene(9, 4, seed=1892))
    world.apply_decision(complete_decision(world, new=[{"target_id": 0, "members": [0, 1, 2]}]))
    before = world.state.copy()
    world.apply_decision(complete_decision(world, reinforcements=[{"target_id": 0, "members": [3, 4, 5]}]))
    assert np.flatnonzero(world.assignments == 0).tolist() == [0, 1, 2, 3, 4, 5]
    assert world.state.tobytes() == before.tobytes()
    assert world.time == 0.0
    assert np.all(world.reinforcing[3:6])


@pytest.mark.parametrize("failure", ["too_many_reinforcements", "replace_active", "withdraw_busy"])
def test_world_rejects_membership_violations_atomically(failure):
    world = World(generate_scene(9, 4, seed=1892))
    world.apply_decision(complete_decision(world, new=[{"target_id": 0, "members": [0, 1, 2]}]))
    if failure == "too_many_reinforcements":
        decision = complete_decision(world, reinforcements=[{"target_id": 0, "members": [3, 4, 5, 6]}])
    elif failure == "replace_active":
        decision = complete_decision(world, new=[{"target_id": 0, "members": [3, 4, 5]}])
    else:
        decision = complete_decision(world, new=[{"target_id": 1, "members": [0, 3, 4]}])
    before = world.save_state()
    with pytest.raises(ConstraintViolation):
        world.apply_decision(decision)
    assert_lossless_equal(before, world.save_state())


def test_snapshot_restore_repeats_actual_physical_rollout_bit_identically():
    world = World(generate_scene(6, 3, seed=1921))
    world.apply_decision(complete_decision(world, new=[{"target_id": 0, "members": [0, 1, 2]}]))
    world.step(zero_thrust(world))
    saved = world.save_state()
    assert {"state", "time", "target_pos", "target_vel", "assignments", "hold", "status", "rng", "safety_filter"} <= set(saved["payload"])
    commands = np.random.default_rng(99).uniform(-0.8, 0.8, (5, world.n_usv, 2))

    def actual_rollout():
        draws = world.rng.random(4)
        rewards = []
        for action in commands:
            rewards.append(world.step(action))
        return draws, np.asarray(rewards), world.save_state()

    first = actual_rollout()
    assert world.physics_steps > saved["payload"]["physics_steps"]
    assert not np.array_equal(world.state, saved["payload"]["state"])
    world.restore_state(saved)
    second = actual_rollout()
    assert_lossless_equal(first, second)
    assert second[2]["payload"]["safety_filter"].calls == saved["payload"]["safety_filter"].calls + len(commands)


def test_snapshot_and_clone_have_no_physical_state_aliasing():
    world = World(generate_scene(3, 1, seed=1922))
    saved = world.save_state()
    saved["payload"]["state"][0, 0] += 10.0
    assert world.state[0, 0] != saved["payload"]["state"][0, 0]
    original = world.save_state()
    clone = world.clone()
    clone.step(np.full((clone.n_usv, 2), 0.3))
    assert clone.time > world.time
    assert_lossless_equal(original, world.save_state())


def crossing_world(kind):
    """Small safe-distance scale makes endpoint-safe tunnelling reproducible."""
    scene = stationary_scene(6, 3)
    scene["config"].update(r_safe=0.1, r_min=0.3, radius=0.4, r_max=0.5)
    scene["target_pos"] = [[100.0, 100.0], [200.0, 100.0], [300.0, 100.0]]
    state = np.zeros((6, 6))
    state[:, :2] = np.column_stack((np.arange(6) * 10.0, np.full(6, 10.0)))
    pair = (0, 3) if kind == "inter_collision" else (0, 1)
    state[pair[0], :2], state[pair[1], :2] = [-0.15, 0.0], [0.15, 0.0]
    state[pair[0], 2], state[pair[1], 2] = 0.0, np.pi
    state[list(pair), 3] = 6.0
    if kind == "intra_collision":
        scene["initial_assignments"] = [0, 0, 0, -1, -1, -1]
    elif kind == "inter_collision":
        scene["initial_assignments"] = [0, 0, 0, 1, 1, 1]
    else:
        scene["initial_assignments"] = [-1] * 6
    scene["usv_state"] = state.tolist()
    return World(scene), pair


@pytest.mark.parametrize("kind", ["idle", "intra_collision", "inter_collision"])
def test_global_swept_boat_collision_detects_endpoint_safe_crossing(kind):
    world, pair = crossing_world(kind)
    initial_distance = np.linalg.norm(world.state[pair[0], :2] - world.state[pair[1], :2])
    assert initial_distance > world.r_safe
    world.step(zero_thrust(world))
    endpoint_distance = np.linalg.norm(world.state[pair[0], :2] - world.state[pair[1], :2])
    assert endpoint_distance > world.r_safe
    assert world.done
    assert world.reason == ("inter_collision" if kind == "idle" else kind)
    assert world.last_collision["distance"] < world.r_safe
    assert world.time == pytest.approx(world.dt_sim)


def test_swept_target_collision_includes_unassigned_global_targets():
    scene = stationary_scene(6, 3)
    scene["config"].update(r_safe=0.1, r_min=0.3, radius=0.4, r_max=0.5)
    state = np.asarray(scene["usv_state"])
    state[0] = [-0.15, 0.0, 0.0, 6.0, 0.0, 0.0]
    scene["usv_state"] = state.tolist()
    scene["initial_assignments"] = [1, 1, 1, -1, -1, -1]
    world = World(scene)
    assert np.linalg.norm(world.state[0, :2] - world.target_pos[0]) > world.r_safe
    world.step(zero_thrust(world))
    assert np.linalg.norm(world.state[0, :2] - world.target_pos[0]) > world.r_safe
    assert world.reason == "target_collision" and world.done
    assert world.last_collision["second"] == 0


def test_global_collision_resets_hold_and_precludes_success_even_for_idle_boat():
    scene = stationary_scene(4, 1, required_hold=0.2)
    state = np.zeros((4, 6))
    state[:3, :2] = polar(np.full(3, 16.0), [0.0, 120.0, 240.0])
    state[3] = [21.1, 0.0, np.pi, 4.0, 0.0, 0.0]
    scene["usv_state"], scene["initial_assignments"] = state.tolist(), [0, 0, 0, -1]
    world = World(scene)
    world.hold[0] = 0.19
    assert world.status[3] == "IDLE" and world.valid_counts[0] == 3
    world.step(zero_thrust(world))
    assert world.reason == "inter_collision" and not world.confirmed.any()
    assert np.all(world.hold == 0.0)
    assert world.reason in TERMINAL_REASONS and world.reason != "safe_success"


def test_safety_distance_equality_is_not_a_collision():
    scene = stationary_scene(6, 3)
    state = np.asarray(scene["usv_state"])
    state[1, :2] = state[0, :2] + [scene["config"]["r_safe"], 0.0]
    scene["usv_state"] = state.tolist()
    world = World(scene)
    world.step(zero_thrust(world), max_dt=0.05)
    assert world.reason == "running" and world.last_collision is None
    assert world.minimum_separation == pytest.approx(world.r_safe)


def test_fossen_coriolis_is_skew_and_contributes_zero_power():
    nu = np.array([1.2, -0.35, 0.22])
    u, v, _ = nu
    C = np.array([[0.0, 0.0, -MASS[1] * v], [0.0, 0.0, MASS[0] * u], [MASS[1] * v, -MASS[0] * u, 0.0]])
    assert np.array_equal(C.T, -C)
    assert nu @ C @ nu == pytest.approx(0.0, abs=1e-12)
    state = np.array([[2.0, -1.0, 0.7, *nu]])
    thrust = np.array([[320.0, -40.0]])
    actual = derivative(state, thrust)[0, 3:]
    drag = (LINEAR_DRAG + QUADRATIC_DRAG * np.abs(nu)) * nu
    forcing = np.array([thrust.sum(), 0.0, HALF_BEAM * (thrust[0, 0] - thrust[0, 1])])
    np.testing.assert_allclose(MASS * actual + C @ nu + drag, forcing, rtol=0, atol=1e-12)
    assert nu @ (MASS * actual) == pytest.approx(nu @ forcing - nu @ drag, abs=1e-11)


def test_unforced_nominal_fossen_rollout_dissipates_kinetic_energy():
    state = np.array([[0.0, 0.0, 0.2, 1.2, 0.3, 0.15]])
    energy = lambda: float(0.5 * np.sum(MASS * state[0, 3:] ** 2))
    initial = energy()
    for _ in range(30):
        before = energy()
        advance_hulls(state, np.zeros((1, 2)), np.zeros(2), 0.01)
        assert energy() < before
    assert energy() < initial
    assert np.linalg.norm(state[0, :2]) > 0.0


def test_thruster_saturation_and_normalized_zero_force_mapping():
    action = np.array([[-2.0, 2.0], [-1.0 / 3.0, 0.0]])
    np.testing.assert_allclose(to_thrust(action), [[TAU_MIN, TAU_MAX], [0.0, 250.0]], rtol=0, atol=1e-12)
    assert np.all(np.abs(to_action(np.array([[-1e9, 1e9]]))) <= 1.0)
    state = np.array([[0.0, 0.0, 0.2, 0.4, -0.1, 0.05]])
    np.testing.assert_array_equal(derivative(state, [[-1e9, 1e9]]), derivative(state, [[TAU_MIN, TAU_MAX]]))


def test_current_changes_earth_kinematics_without_adding_body_force():
    state = np.array([[0.0, 0.0, np.pi / 2.0, 1.0, 0.2, 0.1]])
    current = np.array([0.15, -0.08])
    still = derivative(state, [[100.0, 100.0]], np.zeros(2))
    flowing = derivative(state, [[100.0, 100.0]], current)
    np.testing.assert_allclose(flowing[:, :2] - still[:, :2], current[None])
    np.testing.assert_array_equal(flowing[:, 2:], still[:, 2:])
    np.testing.assert_allclose(earth_velocity(state, current), [[-0.05, 0.92]])


@pytest.mark.parametrize("mode", ["linear", "circle", "sine", "apf", "bearing"])
@pytest.mark.parametrize("scale", [0.5, 1.0, 1.7])
def test_target_speed_and_wrapped_turn_rate_obey_declared_bounds(mode, scale):
    world = World(generate_scene(3, 1, seed=2121))
    world.config["L_agi"] = scale
    spec = world.target_specs[0]
    spec.update(mode=mode, max_speed=0.9, max_turn_rate=0.12, cruise_heading=-2.8, acceleration_max=0.3)
    world.target_heading[0] = 2.8
    world.target_vel[0] = 0.0
    h = 0.05
    for _ in range(30):
        previous_heading = world.target_heading.copy()
        previous_position = world.target_pos.copy()
        previous_speed = np.linalg.norm(world.target_vel[0])
        advance_targets(world, h)
        speed = np.linalg.norm(world.target_vel[0])
        effective_scale = scale * spec['agility']
        assert speed <= spec["max_speed"] * effective_scale + 1e-12
        assert abs(wrap(world.target_heading[0] - previous_heading[0])) <= spec["max_turn_rate"] * effective_scale * h + 1e-12
        assert abs(speed - previous_speed) <= spec["acceleration_max"] * effective_scale * h + 1e-12
        np.testing.assert_allclose(world.target_pos - previous_position, h * world.target_vel, rtol=0, atol=1e-12)
        world.time += h


def test_confirmed_target_stops_but_retains_obstacle_position():
    world = World(generate_scene(6, 3, seed=2122))
    world.confirmed[0] = True
    old_position = world.target_pos[0].copy()
    advance_targets(world, 0.05)
    np.testing.assert_array_equal(world.target_pos[0], old_position)
    np.testing.assert_array_equal(world.target_vel[0], [0.0, 0.0])


def test_safety_projection_is_counterfactual_and_does_not_advance_world():
    world = World(generate_scene(6, 3, seed=2201))
    world.config["safety_enabled"] = True
    before = {name: getattr(world, name).copy() for name in ("state", "target_pos", "target_vel", "target_heading", "current")}
    old_time, old_physics_steps = world.time, world.physics_steps
    action = world.safety_filter.apply(world, np.full((world.n_usv, 2), 0.5))
    assert action.shape == (world.n_usv, 2) and np.isfinite(action).all()
    assert np.all(np.abs(action) <= 1.0)
    for name, value in before.items():
        assert getattr(world, name).tobytes() == value.tobytes()
    assert world.time == old_time and world.physics_steps == old_physics_steps
    assert world.safety_filter.calls == 1


def test_safety_projection_includes_idle_hulls_in_global_interactions():
    scene = stationary_scene(6, 3)
    scene["config"]["safety_enabled"] = True
    state = np.asarray(scene["usv_state"])
    state[0, :2], state[1, :2] = [-3.0, -60.0], [3.0, -60.0]
    state[0, 2], state[1, 2] = 0.0, np.pi
    state[:2, 3] = 1.0
    scene["usv_state"] = state.tolist()
    world = World(scene)
    assert np.all(world.assignments == -1) and set(world.status) == {"IDLE"}
    world.safety_filter.apply(world, np.ones((6, 2)))
    assert world.safety_filter.last_mask[0] and world.safety_filter.last_mask[1]
