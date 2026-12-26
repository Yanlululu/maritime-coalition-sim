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


@pytest.mark.parametrize("budget,expected", [(7.999,"timeout"), (8.,"safe_success"), (8.001,"safe_success")])
def test_all_targets_release_on_the_same_boundary_or_none(budget, expected):
    import numpy as np

    scene = generate_batch(6, 2, 0, split="dev", deadline=budget)
    scene["initial_assignments"] = [0]*3 + [1]*3
    scene["current"] = [0., 0.]
    scene["target_pos"] = [[-50., 0.], [50., 0.]]
    scene["target_velocity"] = [[0., 0.], [0., 0.]]
    scene["target_heading"] = [0., 0.]
    for target in scene["targets"]:
        target.update(cruise_speed=0., max_speed=0., max_turn_rate=0.)
    state = np.zeros((6,6))
    for j, xy in enumerate(scene["target_pos"]):
        state[3*j:3*j+3,:2] = np.array(xy) + np.array([[16.,0.],[-8.,14.],[-8.,-14.]])
    scene["usv_state"] = state.tolist()
    world = World(scene)
    while not world.done:
        world.step(np.full((6,2), -1./3.))
    assert world.reason == expected
    if expected == "timeout":
        assert not world.confirmed.any() and list(world.assignments) == scene["initial_assignments"]
    else:
        assert world.last_completed == [0,1]
        assert world.release_time == pytest.approx([8.]*6)
        assert (world.assignments == -1).all()


def test_batch_output_distinguishes_unobserved_releases_from_estimates(tmp_path):
    import json
    import numpy as np
    from scripts.run_thesis_batch import run

    result = run(generate_batch(6,3,0,split="dev",deadline=1.27), tmp_path/"unit")
    assert result["reason"] == "timeout" and not result["confirmed"]
    assert result["last_release_s"] == [None]*6
    forecasts = json.loads((tmp_path/"unit"/"predictions.json").read_bytes())
    assert forecasts and all(e["nominal_only"] and not e["forecasts"] for e in forecasts)
    with np.load(tmp_path/"unit"/"trajectory.npz", allow_pickle=False) as log:
        assert log["time"][-1] == pytest.approx(1.27)
        assert log["last_thrust"].shape == (7,6,2)
