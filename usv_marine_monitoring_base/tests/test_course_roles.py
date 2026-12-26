"""Structural checks only. The experiment itself requires a trained actor."""
import json

import pytest
import torch

from control.trained_course import CONTRACT, FORMAT
from scripts import check_course_roles as roles
from scripts.train_course import make_learner


def test_mixed_fleets_and_real_selected_replay(tmp_path, monkeypatch):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(8)
        fixture = tmp_path/"fixture.pt"
        torch.save(dict(format=FORMAT, contract=CONTRACT, actor=make_learner().actor.state_dict(),
                        updates=1, bc_updates=1), fixture)
    monkeypatch.setattr(roles, "HORIZON", .41)
    out = tmp_path/"check"
    report = roles.run(fixture, out)
    assert [row["m"] for row in report["cases"]] == [4, 5, 6]
    for case in report["cases"]:
        m = case["m"]
        folder = out/f"crew-{m}"
        rows = json.loads((folder/"futures.json").read_text())
        assert len(rows) == case["repeat_exact"] == case["candidates"] == 9
        assert case["standby_steps"] == case["external_steps"] == 27
        assert case["external_theta_changes"] > 0
        assert sum(0. in r["lambdas"] and 1. in r["lambdas"] for r in rows) == 6
        for r in rows:
            assert r["state_hash_before"] == r["state_hash_after"] == case["state_hash"]
            for i, role in enumerate(r["pi"]):
                assert r["role_mapping"]["role_to_member_id"][role] == i + 1
                assert r["role_mapping"]["lambdas_role"][role] == r["lambdas"][i]
        chosen = next(r for r in rows if r["role_mapping"] == case["selected"])
        assert chosen["trajectory_sha256"] == case["replay_sha256"]
        with pytest.raises(ValueError, match="reproduce"):
            roles.replay(folder/"snapshot.json", dict(chosen, J=chosen["J"]+1.), fixture)
