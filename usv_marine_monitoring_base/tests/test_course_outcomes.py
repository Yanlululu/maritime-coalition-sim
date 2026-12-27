"""Compare complete matched executions and guard against misleading denominators."""
from copy import deepcopy

import pytest

from scripts.pair_course_outcomes import paired, terminal
from scripts.evaluate_course_stack import validate_projection
from scripts.fit_course_estimator import contract
from env.encounter_guard import EncounterWorld, VERSION
from env.thesis import generate_batch
from env.world import COURSE_FRAME


def test_guarded_distribution_cannot_be_used_as_original_feedback_or_vice_versa():
    scene = generate_batch(6,3,120,split="train",deadline=85.)
    world = EncounterWorld(scene,dict(role_frame=COURSE_FRAME,integrator="midpoint"))
    protocol = contract(world.global_state())
    assert protocol["safety_projection"] == VERSION
    validate_projection(protocol, True)
    with pytest.raises(ValueError, match="separate"):
        validate_projection(protocol, False)
    with pytest.raises(ValueError, match="separate"):
        validate_projection({}, True)


def mission(complete):
    base = dict(reason="safe_success" if complete else "timeout", deadline_s=65., elapsed_s=60. if complete else 65.,
                contact=None, collision=None, hold_resets=[0,2,0],
                events=[dict(kind="schedule",decision=dict(metadata=dict(local_fallback=False)))],
                releases={"0":dict(time_s=20.),"1":dict(time_s=58.)}, unstarted=[],
                dispatches=[dict(time=0.,kind="new",members=[0,1,2],target_id=0),
                            dict(time=0.,kind="new",members=[3,4,5],target_id=1),
                            dict(time=20.,kind="new",members=[1,2,0],target_id=2)])
    if complete:
        base["releases"]["2"]=dict(time_s=60.)
    return base


def test_one_actual_release_can_enable_reuse_but_a_nominal_time_cannot():
    record = mission(True)
    assert terminal(record)["relay"]==1
    invalid = deepcopy(record)
    invalid["dispatches"][-1]["time"]=19.99
    with pytest.raises(ValueError, match="occupancy"):
        terminal(invalid)
    record["collision"]={"time":50.}
    with pytest.raises(ValueError, match="inconsistent"):
        terminal(record)


def test_success_gains_and_losses_reported_separately_from_common_finish_time():
    failed = terminal(mission(False))
    ok = terminal(mission(True))
    rows = [dict(deadline=65.,orientation=0,left=a,right=b)
            for a,b in [(ok,failed),(failed,ok),(failed,failed)]]
    report=paired(rows)
    assert report["gain"]==report["loss"]==report["neither"]==1
    assert report["both"]==0 and report["common_time_delta_s"] is None
    rows.append(dict(deadline=65.,orientation=0,left=ok,right=dict(ok,elapsed_s=53.)))
    result=paired(rows)
    assert result["common_time_delta_s"]==-7.
    assert result["left"]["tasks"]==12
