from copy import deepcopy
import pytest
from env.thesis import generate_batch
from env.world import World


def test_one_budget_binds_world_and_planning_state_and_separates_groups():
    a = generate_batch(6, 3, 0, split="dev", deadline=180)
    b = generate_batch(6, 3, 0, split="dev", deadline=220)
    assert a["design"]["source_group"] == b["design"]["source_group"] and a["id"] != b["id"]
    assert a["usv_state"] == b["usv_state"] and a["target_pos"] == b["target_pos"]
    assert generate_batch(6, 3, 0, split="train", deadline=180)["seed"] != a["seed"]
    assert {t["deadline"] for t in World(a).global_state()["targets"]} == {180.}
    bad = deepcopy(a)
    bad["targets"][1]["deadline"] -= 1
    with pytest.raises(ValueError, match="deadline"):
        World(bad)
    with pytest.raises(ValueError, match="deadline"):
        World(a, config={"horizon": 181})
    with pytest.raises(ValueError):
        generate_batch(6, 3, 0, split="eval", deadline=180)
