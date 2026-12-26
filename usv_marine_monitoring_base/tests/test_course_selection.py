from types import SimpleNamespace
import pytest

from scripts.select_course_config import GRID,REFERENCE,ScreenedSelector,screen


def test_penalty_prevents_selection_and_rejects_all_unsafe_cases():
    seen=[]
    def measure(pi,weights):
        seen.append((pi,weights))
        return dict(J=1.,feasible=True,penalty=100. if len(seen)==1 else 0.,
                    reason="timeout" if len(seen)==1 else "running",elapsed=1.)
    ref=((2,0,1),REFERENCE)
    trials,result=screen([1.]*len(GRID),ref,measure)
    assert seen[0]==(list(ref[0]),list(ref[1])) and len(trials)==2 and result==trials[1]
    def reject(*args):
        return dict(J=1000.,feasible=False,penalty=1000.,reason="target_collision",elapsed=.25)
    trials,result=screen(range(len(GRID)),ref,reject)
    assert result is None and len(trials)==len(GRID)


def test_changed_world_cannot_install_stale_configuration():
    chooser=object.__new__(ScreenedSelector)
    chooser.model_sha="model"
    chooser.model={"actor_sha256":"actor"}
    w=SimpleNamespace(save_state=lambda:{"time":1.})
    with pytest.raises(ValueError,match="No supported"):
        chooser.install(w,dict(selected={},model_sha256="model",controller_sha256="actor",
                              snapshot="earlier"))


def test_screened_configuration_cannot_be_replaced_after_rollout():
    from data.records import snapshot_hash
    chooser=object.__new__(ScreenedSelector)
    chooser.model_sha="model"
    chooser.model={"actor_sha256":"actor"}
    w=SimpleNamespace(save_state=lambda:{"time":1.})
    decision=dict(snapshot=snapshot_hash(w.save_state()),model_sha256="model",
                  controller_sha256="actor",target_id=0,selected={"lambdas":[0.,0.,0.]})
    chooser._checked=snapshot_hash(decision)
    decision["selected"]["lambdas"][0]=1.
    with pytest.raises(ValueError,match="No supported"):
        chooser.install(w,decision)
