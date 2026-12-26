import numpy as np
import pytest

from env.course_guard import GuardedWorld, project_box
from env.thesis import generate_batch
from env.world import COURSE_FRAME, World


def test_clipping_requires_redistribution_on_unsaturated_thruster():
    a=np.array([.97,-.4])
    out=project_box(a,np.ones(2),1.2)
    np.testing.assert_allclose(out,[1.,.2])
    np.testing.assert_allclose(a,[.97,-.4])
    np.testing.assert_allclose(project_box(a,np.array([-1.,1.]),3.),[-1.,1.])
    np.testing.assert_array_equal(project_box(a,np.zeros(2),1.),a)


def test_rate_guard_keeps_original_physics_and_projects_before_contact():
    scene=generate_batch(6,3,15,split="dev",deadline=85.)
    opts=dict(role_frame=COURSE_FRAME,integrator="midpoint")
    w=GuardedWorld(scene,opts)
    initial=World(scene,opts)
    np.testing.assert_array_equal(w.state,initial.state)
    assert w.r_safe==initial.r_safe and w.dt_sim==initial.dt_sim
    # A stationary idle hull with a closing contact, just outside the old
    # guard's short endpoint threshold. No escape by resetting pose.
    w.state[0,2:]=0.
    w.target_pos[0]=w.state[0,:2]+[6.8,0.]
    w.target_vel[0]=w.current+[-.9,0.]
    before=w.state.copy()
    raw=np.full((w.n_usv,2),-1/3.)
    previous=initial.safety_filter.apply(w,raw)
    correction=w.safety_filter.apply(w,raw)
    np.testing.assert_array_equal(previous[0],raw[0])
    assert np.all(correction[0]<raw[0]) and np.max(np.abs(correction))<=1.
    assert w.safety_filter.last_mask[0]
    np.testing.assert_array_equal(w.state,before)
    with pytest.raises(ValueError):
        GuardedWorld(scene,dict(opts,safety_enabled=False))


def test_stopped_but_accelerating_hull_and_version_isolation():
    from scheduling.course_estimator import CourseEstimator
    from scheduling.model_core import estimate_current_efficacy
    scene=generate_batch(6,3,15,split="dev",deadline=85.)
    w=GuardedWorld(scene,dict(role_frame=COURSE_FRAME,integrator="midpoint"))
    w.state[0,2:]=0.
    w.target_pos[0]=w.state[0,:2]+[9.,0.]
    w.target_vel[0]=w.current
    raw=np.full((w.n_usv,2),-1/3.)
    raw[0]=1.
    assert np.all(w.safety_filter.apply(w,raw)[0]<1.)
    estimator=object.__new__(CourseEstimator)
    estimator.contract={"safety_enabled":True}
    with pytest.raises(ValueError,match="Incompatible"):
        estimate_current_efficacy(w.global_state(),0,[0,1,2],estimator)
