"""Physical invariants and the interior-collision regression behind guard v2."""
import ast
from pathlib import Path
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from env.dynamics import MASS, derivative, advance_hulls, to_thrust
from env.scenarios import generate_scene
from env.safety import SafetyFilter, IntermediateSafetyFilter
from env.world import World
from thesis.protocol import adapt_scene


def test_coriolis_is_energy_neutral_and_unforced_drag_dissipates():
    rng = np.random.default_rng(1327)
    state = rng.normal(0., .7, (64, 6))
    rates = derivative(state, np.zeros((64, 2)), np.zeros(2))
    nu = state[:, 3:]
    energy_rate = np.sum(MASS * nu * rates[:, 3:], axis=1)
    expected = -np.sum((np.array([100., 100., 980.]) +
                        np.array([150., 150., 950.]) * abs(nu)) * nu**2, axis=1)
    assert np.allclose(energy_rate, expected, atol=1e-10)
    assert np.all(energy_rate <= 0)


def test_full_thrust_steady_surge_matches_force_balance():
    state = np.zeros((1, 6))
    thrust = np.full((1, 2), 1000.)
    for _ in range(2000):
        advance_hulls(state, thrust, np.zeros(2), .025)
    assert state[0, 3] == pytest.approx(10. / 3., abs=1e-8)
    assert state[0, 4] == state[0, 5] == 0


def test_euler_refinement_converges_towards_independent_rk_solution():
    initial = np.array([[0., 0., .3, .7, .15, .05]])
    thrust = np.array([[650., 450.]])
    current = np.array([.04, -.02])
    exact = solve_ivp(lambda t, y: derivative(y.reshape(1, 6), thrust, current).ravel(),
                      [0., 2.], initial.ravel(), rtol=1e-11, atol=1e-12).y[:, -1]
    errors = []
    for dt in (.05, .025, .0125):
        state = initial.copy()
        for _ in range(round(2. / dt)):
            advance_hulls(state, thrust, current, dt)
        errors.append(np.linalg.norm(state.ravel() - exact))
    assert errors[1] < .6 * errors[0] and errors[2] < .6 * errors[1]
    assert errors[2] < .03


def test_current_affects_earth_motion_not_water_relative_dynamics():
    state = np.array([[3., 4., .5, 1., .2, -.1]])
    force = np.array([[200., 600.]])
    first = derivative(state, force, np.array([0., 0.]))
    second = derivative(state, force, np.array([.12, -.08]))
    assert np.allclose(second[:, :2]-first[:, :2], [[.12, -.08]])
    assert np.array_equal(first[:, 2:], second[:, 2:])


def encounter(guard):
    scene = adapt_scene(generate_scene(3, 1, 29100121, split='dev'),
                        batch_deadline_s=90., guard_version=guard)
    world = World(scene)
    # Synthetic post-dispatch physical state, not a rewritten benchmark.
    world.state[:, :] = 0.
    world.state[:, :2] = [[5.03, 0.], [60., 60.], [-60., 60.]]
    world.state[0, 3] = -.422
    world.current[:] = 0.
    world.target_pos[0] = 0.
    world.target_vel[0] = 0.
    world.target_heading[0] = 0.
    world.target_specs[0].update(mode='linear', max_speed=0., cruise_speed=0., max_turn_rate=0.)
    world._refresh_metrics()
    return world


def test_endpoint_feasibility_does_not_certify_safe_interior():
    old = encounter('legacy-endpoint-v1')
    raw = np.full((3, 2), .2)
    old.safety_filter.apply(old, raw)
    assert old.safety_filter.last_prediction_feasible is True
    # Its positive outward acceleration produces a safe endpoint AFTER crossing.
    rates = derivative(old.state, to_thrust(raw), old.current)
    t = np.clip(.422 / rates[0, 3], 0., .5)
    assert 5.03 - .422*t + .5*t*t*rates[0, 3] < old.r_safe
    old.step(raw)
    assert old.reason == 'target_collision'
    fixed = encounter('intermediate-projection-v2')
    fixed.step(raw)
    assert fixed.reason == 'running'
    assert fixed.minimum_separation >= fixed.r_safe
    assert fixed.safety_filter.last_constraint_count > 1
    assert fixed.safety_filter.last_candidate_count == 0
    assert fixed.safety_filter.last_prediction_horizon <= .5


def test_short_guard_does_not_read_hidden_target_model_or_integrate_rollouts():
    world = encounter('intermediate-projection-v2')
    raw = np.full((3, 2), .2)
    first = world.safety_filter.apply(world, raw)
    world.target_specs = world.initial_target_heading = None
    second = IntermediateSafetyFilter(world.config).apply(world, raw)
    assert np.array_equal(first, second)
    import env.safety as source
    tree = ast.parse(Path(source.__file__).read_text())
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert not {'target_specs', 'advance_targets', 'advance_hulls'} & names


def test_far_safe_actions_are_not_overridden_by_new_guard():
    world = World(adapt_scene(generate_scene(3, 1, 29100121, split='dev'), batch_deadline_s=90.))
    raw = np.full((3, 2), -1 / 3)
    applied = world.safety_filter.apply(world, raw)
    assert np.array_equal(applied, raw)
    assert world.safety_filter.interventions == 0


@pytest.mark.parametrize('override', [{'dt_sim': float('nan')}, {'T_hold': float('inf')},
                                      {'task_protocol': 'typo'}, {'safety_enabled': False}])
def test_protocol_rejects_nonfinite_or_undeclared_physics(override):
    scene = adapt_scene(generate_scene(3, 1, 29100121, split='dev'), batch_deadline_s=90.)
    with pytest.raises(ValueError):
        World(scene, override)
