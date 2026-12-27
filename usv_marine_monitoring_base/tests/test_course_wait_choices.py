"""Candidate formation cannot consult future release order or outcomes."""
from copy import deepcopy

from env.thesis import generate_batch
from env.world import COURSE_FRAME, World
from scheduling.model_core import BaseEfficacyEstimator, EfficacyEstimate
from scripts.check_wait_choices import alternatives, rank
from scripts.collect_ch5_efficacy_data import _decision


class NamedCrew(BaseEfficacyEstimator):
    time_origin="dispatch"

    def __init__(self, blocked):
        self.blocked = blocked

    def estimate(self, global_state, target_id, members, *, start_time, arrival_times):
        if target_id == 0:
            return EfficacyEstimate(.95, None if self.blocked else 13., {})
        return EfficacyEstimate(.95, 10. if len(members)==4 else 42., {})


def test_wait_for_a_named_boat_only_when_its_release_can_be_forecast():
    scene=generate_batch(6,2,140,split="dev",deadline=120.)
    world=World(scene,config=dict(role_frame=COURSE_FRAME,integrator="midpoint"))
    world.apply_decision(_decision(world,0,[0,1,2],False))
    state=world.global_state()
    before=deepcopy(state)
    choices=alternatives(state,1)
    assert choices[0]==[3,4,5] and choices[-1]==list(range(6))
    assert all(set(a)<set(b) for a,b in zip(choices,choices[1:]))
    scores=rank(state,1,choices,NamedCrew(False))
    assert scores["selected"]==4
    assert [x["dispatch"] for x in scores["forecasts"]]==[0.,13.,13.,13.]
    assert scores["forecasts"][1]["completion"]==23.
    unknown=rank(state,1,choices,NamedCrew(True))
    assert unknown["selected"] is None
    assert all(c["dispatch"] is None for c in unknown["forecasts"][1:])
    assert state==before and world.time==0.
