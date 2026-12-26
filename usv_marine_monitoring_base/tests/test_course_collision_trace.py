"""Independent checks of the two diagnostic claims used in collision replays."""
from types import SimpleNamespace

import numpy as np
import pytest

from env.safety import SafetyFilter
from scripts.replay_course_collisions import guard_geometry, swept_segment


def test_interpolated_crossing_precedes_sampled_stop_even_for_safe_endpoints():
    start, end = np.array([-4., 4.]), np.array([4., 4.])
    assert swept_segment(start, end, 5.) == pytest.approx((4., .5, .125))
    assert swept_segment(start+[0, 1], end+[0, 1], 5.) == (5., .5, None)


@pytest.mark.parametrize("distance,feasible", [(5.3, False), (6., True)])
def test_single_pair_margin_and_box_bound_match_actual_projector(distance, feasible):
    guard = SafetyFilter({})
    w = SimpleNamespace(pair=(0, 0, True), n_usv=1, state=np.array([[distance, 0., 0., -1., 0., 0.]]),
                        r_safe=5., current=np.zeros(2), assignments=np.array([-1]), active_target_ids=[0],
                        target_pos=np.zeros((1, 2)), target_vel=np.array([[2., 0.]]), safety_filter=guard,
                        boat_velocities=lambda: np.array([[-1., 0.]]))
    raw = np.array([[-1./3., -1./3.]])
    geometry, row = guard_geometry(w, raw)
    executed = guard.apply(w, raw)
    residual = geometry["raw_margin_m"] + np.sum(row*(executed-raw))
    assert geometry["guard_active"] and geometry["idle_repulsion_mps"] > 0
    assert guard.last_prediction_feasible == feasible == (geometry["best_margin_m"] >= -1e-8)
    assert residual == pytest.approx(0. if feasible else geometry["best_margin_m"], abs=1e-8)
