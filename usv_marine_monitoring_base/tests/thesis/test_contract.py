"""Thesis contract regressions. No performance or model-convergence assertions."""
from copy import deepcopy
from itertools import permutations, product
import math
import numpy as np
import pytest
from env.world import World
from env.scenarios import generate_scene
from scheduling.base import ScheduleDecision
from scheduling.model_core import EfficacyEstimate, AnalyticEfficacyEstimator
from thesis.protocol import adapt_scene, validate_protocol
from thesis.objectives import Objective, compare_strict, nondominated, select_final
from thesis.timing import RemainingEstimate, RemainingEstimator, UnavailableEstimate, decode


def scene(n=6, k=3):
    return adapt_scene(generate_scene(n, k, 29100121, split='dev'), batch_deadline_s=240.)


def static_world(extra=False, deadline=20.):
    original = generate_scene(4 if extra else 3, 1, 29100121, split='dev', difficulty='low')
    original = adapt_scene(original, batch_deadline_s=deadline)
    # Synthetic boundary fixture, not a generated research/evaluation scene.
    original['protocol_provenance']['test_fixture_only'] = True
    original['current'] = [0., 0.]
    original['target_pos'] = [[0., 0.]]
    original['target_velocity'] = [[0., 0.]]
    original['targets'][0].update(max_speed=0., cruise_speed=0., max_turn_rate=0.)
    states = np.zeros((original['n_usv'], 6))
    angle = np.arange(3) * 2 * np.pi / 3
    states[:3, :2] = 16 * np.column_stack((np.cos(angle), np.sin(angle)))
    if extra:
        states[3, :2] = [100., 100.]
    original['usv_state'] = states.tolist()
    return World(original)


def test_conversion_is_explicit_and_does_not_mutate_frozen_source():
    original = generate_scene(6, 3, 29100121, split='dev')
    before = deepcopy(original)
    converted = adapt_scene(original, batch_deadline_s=240)
    assert original == before
    assert len({t['deadline'] for t in original['targets']}) > 1
    assert {t['deadline'] for t in converted['targets']} == {240.}
    assert converted['config']['horizon'] == 240.
    assert converted['id'] != original['id']
    assert converted['usv_state'] == original['usv_state']
    assert converted['target_velocity'] == original['target_velocity']
    assert converted['protocol_provenance']['source_sha256']
    World(converted)


@pytest.mark.parametrize('value', [0, -1, float('nan'), float('inf'), True, '240'])
def test_invalid_deadline_is_rejected(value):
    with pytest.raises(ValueError):
        adapt_scene(generate_scene(3, 1, 29100121, split='dev'), batch_deadline_s=value)


def test_protocol_overrides_cannot_silently_reintroduce_task_deadlines():
    source = scene()
    with pytest.raises(ValueError):
        World(source, {'horizon': 241.})
    source['targets'][1]['deadline'] = 150.
    with pytest.raises(ValueError):
        World(source)


def test_evaluation_cannot_be_adapted_for_training_or_development():
    original = generate_scene(3, 1, 30100121, split='eval')
    for purpose in ['training', 'development']:
        with pytest.raises(ValueError):
            adapt_scene(original, batch_deadline_s=90, purpose=purpose)
    assert adapt_scene(original, batch_deadline_s=90, purpose='evaluation')['split'] == 'eval'


def test_on_time_confirmation_is_valid_and_late_confirmation_is_not():
    ontime = static_world(deadline=8.)
    while not ontime.done:
        ontime.step(np.full((3, 2), -1 / 3))
    assert ontime.reason == 'safe_success' and ontime.time == pytest.approx(8.)
    late = static_world(deadline=7.99)
    while not late.done:
        late.step(np.full((3, 2), -1 / 3))
    assert late.reason == 'timeout' and late.time == pytest.approx(7.99)
    assert not late.confirmed[0]


def test_far_assigned_member_need_not_arrive_before_confirmation_and_release():
    world = static_world(extra=True)
    world.hold[0] = 7.95
    state = world.state.copy()
    world.step(np.full((4, 2), -1 / 3))
    assert world.reason == 'safe_success'
    assert world.time == pytest.approx(.05)
    assert np.array_equal(world.state, state)
    assert np.all(world.assignments == -1) and np.all(world.status == 'IDLE')
    assert np.all(world.release_time == world.time)


def test_zero_shortfall_is_not_traded_for_time():
    a, b = Objective(0, 100), Objective(.005, 80)
    assert a < b
    assert select_final([a, b], epsilon=.01) == a


def test_positive_reference_uses_one_fixed_final_band_and_nondominated_set():
    a, b, c = Objective(.02, 100), Objective(.029, 80), Objective(.038, 60)
    assert select_final([a, b, c], epsilon=.01) == b
    assert nondominated([a, b, c, Objective(.029, 90), Objective(.05, 100)]) == [a, b, c]
    for order in permutations([a, b, c]):
        assert select_final(order, epsilon=.01) == b


def test_strict_search_order_is_transitive_and_not_pairwise_tolerance():
    values = [Objective(r, t) for r, t in product([0, .005, .01, .02], [10, 20, 30])]
    for a, b, c in product(values, repeat=3):
        if a < b and b < c:
            assert a < c
    assert compare_strict(Objective(.001, 100), Objective(.002, 1)) == -1


@pytest.mark.parametrize('args', [(float('nan'), 1), (-.01, 1), (0, float('inf')), (0, -1)])
def test_invalid_objectives_cannot_enter_search(args):
    with pytest.raises(ValueError):
        Objective(*args)


class FixedEstimator(RemainingEstimator):
    def __init__(self, durations=None):
        self.durations = durations or {0: 10., 1: 20., 2: 30.}
        self.calls = []

    def estimate(self, state, target_id, members):
        self.calls.append((target_id, state['time'], tuple(members), deepcopy(state)))
        return RemainingEstimate(.9, self.durations[target_id], {'calibrated': False, 'fixture': True})

    def cache_key(self):
        return tuple(sorted(self.durations.items()))


def plan():
    return ScheduleDecision(new_coalitions=[{'target_id': 0, 'members': [0, 1, 2]}],
        pending_order=[1, 2], pending_coalitions={1: [0, 1, 2], 2: [3, 4, 5]})


def test_remaining_time_includes_approach_no_double_count_or_latest_arrival_wait():
    state = World(scene()).global_state()
    state['usvs'][2]['position'] = [10000., 10000.]
    before = deepcopy(state)
    est = FixedEstimator()
    decoded = decode(state, plan(), est)
    assert state == before
    assert decoded.timings[0].completion_time == 10.
    assert decoded.timings[1].evaluation_time == 10.
    assert decoded.timings[1].completion_time == 30.
    assert decoded.timings[2].evaluation_time == 0.
    assert decoded.timings[2].completion_time == 30.
    assert decoded.objective == Objective(0., 30.)
    for tid, when, members, view in est.calls:
        target = view['targets'][tid]
        assert set(target['members']) == set(members)
        assert target['remaining_deadline_s'] == 240. - when
    # A hypothetical late member cannot impose a hidden all-members-arrived gate.
    assert decoded.timings[0].remaining_time == 10.


def test_makespan_uses_batch_start_not_current_event():
    world = World(scene())
    state = world.global_state()
    state['time'] = 50.
    result = decode(state, plan(), FixedEstimator())
    assert result.timings[1].completion_time == 80.
    assert result.objective.makespan == 80.


def test_release_proxy_preserves_distinct_members_and_declares_approximation():
    state = World(scene()).global_state()
    result = decode(state, plan(), FixedEstimator())
    released = result.timings[0].release_states
    assert len({tuple(u['position']) for u in released.values()}) == 3
    assert result.timings[0].diagnostics['release_predictor'] == 'observed-relative-release-v1'
    assert all(u['status'] == 'IDLE' and u['target_id'] == -1 for u in released.values())


def test_legacy_service_estimator_cannot_be_misconnected():
    with pytest.raises(TypeError):
        decode(World(scene()).global_state(), plan(), AnalyticEfficacyEstimator())


@pytest.mark.parametrize('estimate', [RemainingEstimate(.5, None), RemainingEstimate(0., 10.),
    RemainingEstimate(.5, 241.), RemainingEstimate(.5, float('nan'))])
def test_invalid_conditional_time_is_not_replaced_with_a_fake_label(estimate):
    class Bad(RemainingEstimator):
        def estimate(self, state, target_id, members):
            return estimate
    with pytest.raises(UnavailableEstimate):
        decode(World(scene()).global_state(), plan(), Bad())


def test_prefix_reuse_matches_complete_recomputation_and_invalidates_on_model_change():
    state = World(scene()).global_state()
    first_plan = plan()
    first_plan.pending_order = [1]
    del first_plan.pending_coalitions[2]
    est = FixedEstimator()
    initial = decode(state, first_plan, est, require_complete_plan=False)
    reused = decode(state, plan(), est, previous=initial, changed_from=1)
    fresh = decode(state, plan(), est)
    assert reused.timings == fresh.timings and reused.objective == fresh.objective
    assert reused.resource_states == fresh.resource_states
    assert reused.reused_prefix == 1 and reused.recomputed_tasks == 1
    est.durations[0] = 12.
    changed = decode(state, plan(), est, previous=reused, changed_from=2)
    assert changed.reused_prefix == 0 and changed.timings[1].evaluation_time == 12.
    changed_state = deepcopy(state)
    changed_state['usvs'][0]['position'][0] += 1.
    changed = decode(changed_state, plan(), est, previous=changed, changed_from=2)
    assert changed.reused_prefix == 0


def test_active_augmentation_occupies_all_members_until_same_conditional_finish():
    world = World(scene(6, 2))
    world.apply_decision(ScheduleDecision(new_coalitions=[{'target_id': 0, 'members': [0, 1, 2]}],
        pending_order=[1], pending_coalitions={1: [3, 4, 5]}))
    state = world.global_state()
    decision = ScheduleDecision(reinforcements=[{'target_id': 0, 'members': [3]}],
        pending_order=[1], pending_coalitions={1: [2, 3, 4]})
    result = decode(state, decision, FixedEstimator())
    assert result.timings[0].is_active
    assert result.timings[0].members == (0, 1, 2, 3)
    assert result.timings[1].evaluation_time == 10.
    assert result.timings[1].completion_time == 30.
    assert result.timings[0].nominal_state['targets'][0]['members'] == [0, 1, 2, 3]


def test_nominal_reuse_removes_previous_membership_and_completed_obstacle():
    state=World(scene()).global_state()
    result=decode(state,plan(),FixedEstimator())
    view=result.timings[1].nominal_state
    assert view['targets'][0]['confirmed']
    assert view['targets'][0]['members']==[] and 0 not in view['active_target_ids']
    assert view['targets'][1]['members']==[0,1,2]
    assignments={u['id']:u['target_id'] for u in view['usvs']}
    assert all(assignments[i]==1 for i in [0,1,2])
    # A parallel task evaluated at t=0 cannot see the previous task's t=10 release.
    parallel=result.timings[2].nominal_state
    assert not parallel['targets'][0]['confirmed']
    assert parallel['targets'][0]['members']==[0,1,2]


def test_zero_remaining_time_for_unfinished_task_is_not_a_valid_label():
    with pytest.raises(UnavailableEstimate):
        RemainingEstimate(.8,0.).validate(20.)
