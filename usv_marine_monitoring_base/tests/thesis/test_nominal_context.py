"""Current and projected external-task context must retain geometric semantics."""
from copy import deepcopy
import numpy as np
from env.scenarios import generate_scene
from env.world import World
from scheduling.base import ScheduleDecision
from thesis.protocol import adapt_scene
from thesis.timing import RemainingEstimate, RemainingEstimator, decode


class RecordingEstimator(RemainingEstimator):
    def __init__(self):
        self.views = {}

    def estimate(self, state, target_id, members):
        self.views[target_id] = deepcopy(state)
        return RemainingEstimate(.9, {0: 10., 1: 20., 2: 15.}[target_id])


def two_active_tasks(with_pending=False):
    source = adapt_scene(generate_scene(6, 3 if with_pending else 2, 29100121,
                                       split='dev'), batch_deadline_s=240.)
    source['protocol_provenance']['test_fixture_only'] = True
    source['current'] = [0., 0.]
    centers = [[0., 0.], [100., 0.]] + ([[200., 0.]] if with_pending else [])
    source['target_pos'] = centers
    source['target_velocity'] = [[0., 0.] for _ in centers]
    source['target_heading'] = [0. for _ in centers]
    for spec in source['targets']:
        spec.update(max_speed=0., cruise_speed=0., max_turn_rate=0.)
    ring = 16. * np.column_stack((np.cos(np.arange(3)*2*np.pi/3),
                                  np.sin(np.arange(3)*2*np.pi/3)))
    hulls = np.zeros((6, 6))
    hulls[:3, :2] = ring
    hulls[3:, :2] = ring + [100., 0.]
    source['usv_state'] = hulls.tolist()
    source['initial_assignments'] = [0, 0, 0, 1, 1, 1]
    world = World(source)
    world.hold[:2] = [2., 3.]
    return world


def test_current_estimates_do_not_erase_another_active_coalitions_effective_members():
    state = two_active_tasks().global_state()
    before = deepcopy(state)
    estimator = RecordingEstimator()
    decode(state, ScheduleDecision(), estimator)
    assert state == before
    for view in estimator.views.values():
        for tid in (0, 1):
            assert view['targets'][tid]['effective'] == state['targets'][tid]['effective']
            assert view['targets'][tid]['hold'] == state['targets'][tid]['hold']


def test_future_view_recomputes_external_coverage_and_preserves_nonoverlapping_tasks():
    state = two_active_tasks(with_pending=True).global_state()
    estimator = RecordingEstimator()
    decision = ScheduleDecision(pending_order=[2], pending_coalitions={2: [0, 1, 2]})
    decoded = decode(state, decision, estimator)
    view = estimator.views[2]
    assert view['time'] == 10.
    assert view['targets'][0]['confirmed']
    assert view['targets'][0]['members'] == []
    assert view['targets'][1]['members'] == [3, 4, 5]
    assert view['targets'][1]['effective'] == [3, 4, 5]
    assert all(view['usvs'][i]['status'] == 'ENGAGED' for i in [3, 4, 5])
    assert decoded.timings[2].completion_time == 25.
