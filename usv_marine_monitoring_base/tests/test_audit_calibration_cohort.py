"""The independent audit must catch relabelled failures and allow cancellation of position errors."""
from collections import Counter, defaultdict
from types import SimpleNamespace

import numpy as np
import pytest

from env.thesis import generate_batch
from scheduling.dispatch_baseline import DispatchBaseline
from scripts import audit_calibration_cohort as audit
from scripts.collect_calibration_cohort import collect


def test_independent_audit_rejects_fictional_duration_even_if_safety_flag_is_unchanged():
    scene = generate_batch(6, 2, 8, split="train", deadline=1.2)
    idle = SimpleNamespace(act=lambda world: np.full((world.n_usv, 2), -1./3.))
    record = collect(scene, idle, DispatchBaseline())
    rebuilt = list(audit.verify_rows(record, defaultdict(Counter)))
    assert len(rebuilt) == 2 and all(label["observation"] == "deadline_failure" for _, label in rebuilt)
    record["rows"][0]["conditional_time_s"] = 1.2
    with pytest.raises(ValueError, match="conditional_time_s"):
        list(audit.verify_rows(record, defaultdict(Counter)))


def test_signed_positions_decompose_even_when_two_terms_point_against_each_other(monkeypatch):
    monkeypatch.setattr(audit, "estimate_current_efficacy", lambda *a: SimpleNamespace(service_time=4.))
    monkeypatch.setattr(audit, "predict_releases", lambda *a: {i:dict(position=[9., 2.]) for i in range(3)})
    state = dict(config={}, targets=[dict(id=0, position=[0., 0.], velocity=[2., 0.])])
    row = dict(target_id=0, state=state, members=[0, 1, 2], conditional_time_s=6., final_target_pos=[5., 2.],
               release_states={str(i):[5., 2., 0., 0., 0., 0.] for i in range(3)})
    terms = audit.proxy_terms(row)
    np.testing.assert_allclose(terms[0], [[-4., 0.], [7., -2.], [1., 2.], [4., 0.]])
    np.testing.assert_allclose(audit.summarize(terms)["contribution_to_squared_error"], [-1., 1.75, .25, 1.])
