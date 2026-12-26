"""Isolation and physical bounds for the observable efficacy baseline."""
from copy import deepcopy
import json

import numpy as np
import pytest

from env.thesis import generate_batch
from env.world import COURSE_FRAME, World
from scheduling.course_estimator import CourseEstimator, NAMES, SCHEMA, features
from scheduling.model_core import _candidate_view, estimate_current_efficacy, state_maps
from scheduling.nominal_release import predict_releases
from scripts.fit_course_estimator import contract, split_groups, training_row


def state_at_start():
    scene = generate_batch(6, 3, 8100, split="dev", deadline=85.)
    return World(scene,config=dict(role_frame=COURSE_FRAME,integrator="midpoint")).global_state()


def record(state):
    return dict(schema=SCHEMA, features=list(NAMES), contract=contract(state),
                controller="formation-course-v1", actor_weight=.1, checkpoint_sha256="hash",
                fit_groups=["a"],calibration_groups=["b"], binary=[[[.65]]],
                success=[[[15.,.25,.5]]],platt=[1.,0.])


def test_features_permutation_and_future_information_exclusion():
    view = _candidate_view(state_at_start(), 0, [0,2,3,4])
    expected = features(view,0,[0,2,3,4])
    for key in "cruise_speed cruise_heading turn_sign mode agility difficulty max_turn_rate".split():
        view["targets"][0].pop(key,None)
    view["targets"][0].update(completion_time=999.)
    view["usvs"].reverse()
    np.testing.assert_array_equal(expected,features(view,0,[4,0,3,2]))


def test_member_forecasts_retain_roles_and_move_only_nominal_centres():
    state = state_at_start()
    orig = deepcopy(state)
    ids = [2,1,0]
    estimator = CourseEstimator(record(state),controller_hash="hash")
    result = estimate_current_efficacy(state,0,ids,estimator)
    assert result.probability == pytest.approx(.65)
    assert result.service_time == 15. + state["config"]["T_hold"]
    boats, targets = state_maps(state)
    mean = result.diagnostics["nominal_mean_velocity"]
    baseline = predict_releases(boats,targets[0],ids,result.service_time,state["config"])
    changed = predict_releases(boats,targets[0],ids,result.service_time,state["config"],mean_velocity=mean)
    shift = result.service_time*(np.array(mean)-targets[0]["velocity"])
    assert np.linalg.norm(shift) > 0.
    for uid in ids:
        assert baseline[uid]["role"] == changed[uid]["role"]
        np.testing.assert_allclose(np.subtract(changed[uid]["reference_position"],
                                              baseline[uid]["reference_position"]),shift)
    assert state == orig
    state["time"] = 75.
    rejected = estimate_current_efficacy(state,0,ids,estimator)
    assert rejected.service_time is None and rejected.probability > 0
    state["config"]["safety_enabled"] = False
    with pytest.raises(ValueError,match="Incompatible"):
        estimate_current_efficacy(state,0,ids,estimator)


def test_model_rejects_wrong_weight_actor_overlap_and_invalid_tree(tmp_path):
    state=state_at_start()
    data=record(state)
    path=tmp_path/"model.json"
    path.write_text(json.dumps(data))
    args=dict(controller_hash="hash",controller=data["controller"],actor_weight=.1)
    assert CourseEstimator.load(path,**args).source_groups == {"a","b"}
    for k,v in (("actor_weight",None),("controller","different"),("controller_hash","wrong")):
        with pytest.raises(ValueError):
            CourseEstimator.load(path,**{**args,k:v})
    for key,value in (("fit_groups",["b"]),("features",[]),("binary",[[[0,.3,0,1],[.3]]]),
                      ("success",[[[-1.,0.,0.]]])):
        with pytest.raises(ValueError):
            CourseEstimator({**data,key:value},controller_hash="hash")


def test_independent_grouping_and_no_surrogate_failure_time():
    sources=[dict(source_group=str(i),seed=i,hold_resets=[0]*3,deadline_s=85.,split="train")
             for i in range(16)]
    train,cal=split_groups(sources)
    assert len(train)==12 and len(cal)==4 and not set(train)&set(cal)
    assert split_groups(list(reversed(sources)))==(train,cal)
    with pytest.raises(ValueError):
        split_groups(sources+sources[:1])
    with pytest.raises(ValueError):
        split_groups(sources+[dict(sources[0],split="dev")])
    row=dict(safe_confirmation=None,censored=True,split="train",completion_s=None,release_states=None,
             conditional_time_s=None, final_target_pos=None,final_target_vel=None)
    assert training_row(row) is None
    for label in (None,False):
        with pytest.raises(ValueError,match="Unexpected"):
            training_row(dict(row,safe_confirmation=label,censored=label is None,conditional_time_s=0.))


def test_paired_report_excludes_censored_and_uses_common_support():
    from scripts.score_course_forecasts import summarize
    metrics = dict(time_s=3.,position_m=2.,centre_m=1.,centre_at_real_time_m=.5,
                   heading_deg=4.,speed_mps=.3,velocity_mps=.7)
    good = dict(p=.9,raw=.8,duration_s=24.,**metrics)
    none = dict(p=.3,raw=.4,duration_s=None)
    rows = [dict(group="a", success=True,proxy=none,empirical=good),
            dict(group="a", success=True,proxy=good,empirical=good),
            dict(group="b", success=False,proxy=none,empirical=none),
            dict(group="b", success=None,proxy=good,empirical=good)]
    result=summarize(rows)
    assert result["common_successes"]==1 and result["labelled"]==3
    assert result["proxy"]["supported_successes"]==1
    assert result["empirical"]["supported_successes"]==2
    assert result["proxy"]["brier"]==pytest.approx((.49+.01+.09)/3)
    assert result["empirical"]["common_mae"]["time_s"]==3.
    assert result["empirical_minus_proxy_by_source"]["time_s"] is None


def test_integrated_learned_dispatch_reads_one_matching_model_and_retains_failures(tmp_path):
    import torch
    from control.trained_course import CONTRACT, FORMAT, TrainedCourseController
    from data.records import atomic_json, file_sha256
    from scripts.run_thesis_batch import run
    from scripts.train_course import make_learner

    # Test the transport contract only. No scientific outcome derives from this fixture.
    actor=tmp_path/"actor.pt"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        torch.save(dict(format=FORMAT,contract=CONTRACT,actor=make_learner().actor.state_dict(),
                        updates=1,bc_updates=1),actor)
    path=tmp_path/"model.json"
    scene=generate_batch(6,3,8100,split="dev",deadline=1.1)
    model=dict(record(state_at_start()),controller=TrainedCourseController.version,actor_weight=None,
               checkpoint_sha256=file_sha256(actor))
    atomic_json(path,model)
    options=dict(trained_course=actor,efficacy=path,strategy="alns",iterations=1)
    result=run(scene,tmp_path/"run",**options)
    plan=json.loads((tmp_path/"run"/"plan.json").read_bytes())
    assert plan["calibrated"] and plan["efficacy_sha256"]==file_sha256(path)
    assert plan["controller"]["observation"]==CONTRACT
    assert result["reason"]=="timeout" and not result["confirmed"]
    assert not any(t is not None for t in result["last_release_s"])
    with pytest.raises(ValueError):
        run(scene,tmp_path/"mixed",weight=.1,**options)
    with pytest.raises(ValueError):
        run(scene,tmp_path/"uncalibrated",clearance_guard=True,**options)
    atomic_json(path,dict(model,fit_groups=[scene["design"]["source_group"]]))
    with pytest.raises(ValueError,match="Scene was used"):
        run(scene,tmp_path/"leak",**options)
