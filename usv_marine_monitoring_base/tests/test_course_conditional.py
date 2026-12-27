"""Check censoring, support, grouping and actual execution bindings."""
from copy import deepcopy
import json

import numpy as np
import pytest

from env.thesis import generate_batch
from env.world import COURSE_FRAME, World
from scheduling.conditional_estimator import (ConditionalEstimator, MIN_GROUPS, NAMES, SCHEMA,
                                               features, load_estimator)
from scheduling.model_core import _candidate_view, estimate_current_efficacy
from scripts.fit_course_estimator import contract


def example():
    scene = generate_batch(6,3,245,split="train",deadline=85.)
    state = World(scene, config=dict(role_frame=COURSE_FRAME, integrator="midpoint")).global_state()
    # Two successes of the first source together have the weight of one.
    record = dict(schema=SCHEMA, features=list(NAMES), contract=contract(state),
                  controller="c", actor_weight=None, checkpoint_sha256="abc",
                  fit_groups=["a","b","c","d"], calibration_groups=["e"],
                  minimum_sources=MIN_GROUPS, platt=[1.,0.], binary=[[[.7]]],
                  successes=[[0.,1.,0.,.5,0],[2.,1.,0.,.5,0],[3.,1.,0.,1.,1],
                             [5.,1.,0.,1.,2],[30.,1.,0.,1.,3]],
                  trees=[[dict(observations=[0,1,2,3,4])]])
    return state, record


def test_window_uses_actual_successes_and_abstains_with_too_few_sources(tmp_path):
    state, record = example()
    path = tmp_path/"fit.json"
    path.write_text(json.dumps(record))
    fit = load_estimator(path,controller_hash="abc",controller="c",actor_weight=None)
    hold = state["config"]["T_hold"]
    for slack, expected in [(5.,hold+3.),(4.,None),(-1.,None),(50.,hold+9.75)]:
        state["time"] = 85.-hold-slack
        result = estimate_current_efficacy(state,0,[1,0,2],fit)
        assert result.probability == pytest.approx(.7 if slack >= 0 else 0.)
        assert result.service_time == expected
        if slack == 5.:
            assert result.diagnostics["in_window_mass"] == pytest.approx(.75)
    with pytest.raises(ValueError):
        load_estimator(path,controller_hash="abc",controller="c",actor_weight=.1)
    state["config"]["safety_projection"] = "another"
    with pytest.raises(ValueError,match="physical protocol"):
        estimate_current_efficacy(state,0,[1,0,2],fit)


def test_slot_inputs_are_observable_order_independent_and_nonmutating():
    state, _ = example()
    view = _candidate_view(state,0,[3,2,0])
    before = deepcopy(view)
    original = features(view,0,[0,2,3])
    assert view==before
    view["targets"][0].update(mode="different", completion_time=123., cruise_speed=100.)
    view["usvs"].reverse()
    np.testing.assert_array_equal(features(view,0,[3,2,0]),original)
    assert len(original)==len(NAMES)


def test_validate_disjoint_groups_probability_and_leaf_membership():
    _, record = example()
    for patch in (dict(calibration_groups=["c"]),dict(binary=[[[2.]]]),
                  dict(trees=[[dict(observations=[0,1,1,2,3,4])]]),
                  dict(trees=[[dict(observations=[0,1,2,3])]]),
                  dict(trees=[[[0,1,0,1],dict(observations=[0,1,2,3,4])]])):
        with pytest.raises(ValueError):
            ConditionalEstimator(dict(record,**patch),controller_hash="abc")


def test_probability_and_time_use_separate_outcomes():
    state, record = example()
    record["binary"]=[[[.08]]]
    fit=ConditionalEstimator(record,controller_hash="abc")
    target=state["targets"][0]
    left=target["T_hold"]
    state["time"]=85.-left-5.
    estimate=estimate_current_efficacy(state,0,[0,1,2],fit)
    assert estimate.probability == pytest.approx(.08)
    assert estimate.service_time == left+3.
    assert estimate.service_time < 85.-state["time"]
