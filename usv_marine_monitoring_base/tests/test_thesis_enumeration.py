"""Synthetic fixtures for the finite-grid diagnostic, not research results."""

from itertools import product
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.enumerate_thesis_configs import (
    GRID, MATCHINGS, REFERENCE, VECTORS, contrasts, summarize,
)


def fixture_rows(interaction=1.):
    result = []
    for i, j in product(range(6), range(9)):
        a, b = int(i == 1), int(j == 4)
        weighted = dict(approach=4.-a, coverage=3.-2*b, hold=1.,
                        safety=1.-interaction*a*b, penalty=0.)
        result.append(dict(pi=MATCHINGS[i], lambdas=VECTORS[j], weighted=weighted,
                           J=sum(weighted.values()), hypothetical_chord_crossings=0,
                           guard_interventions=0, hold_resets=0, recovered=False,
                           target_confirmed=False, reason="running", penalty=0.))
    return result


def test_grid_contains_complete_permutations_and_heterogeneous_member_vectors():
    assert len(GRID) == len(set(GRID)) == 54
    assert len(MATCHINGS) == 6 and all(sorted(pi) == [0, 1, 2] for pi in MATCHINGS)
    assert {v[0] for v in VECTORS if len(set(v)) == 1} == {0., .5, 1.}
    assert sum(len(set(v)) == 3 for v in VECTORS) == 6
    assert REFERENCE == (.5, .5, .5)


def test_restricted_grid_gains_and_interaction_are_distinct():
    rows = fixture_rows()
    result = contrasts(rows, MATCHINGS[0])
    assert result == contrasts(rows[::-1], MATCHINGS[0])
    assert result["arms"]["pi_only"]["gain"] == 1.
    assert result["arms"]["lambda_only"]["gain"] == 2.
    assert result["arms"]["joint"]["gain"] == 4.
    assert result["arms"]["joint"]["rank"] == 1
    assert result["arms"]["joint"]["weighted_gain"]["safety"] == 1.
    assert result["strict_joint_gain"] == 2.
    assert result["max_abs_interaction"] == 1.
    assert result["unpenalized_rectangles"] == 40
    additive = contrasts(fixture_rows(0.), MATCHINGS[0])
    assert additive["max_abs_interaction"] == 0. and additive["strict_joint_gain"] == 1.


def test_reject_duplicate_missing_and_unexplained_grid_results():
    rows = fixture_rows()
    with pytest.raises(ValueError, match="full grid"):
        contrasts(rows[:-1] + rows[:1], MATCHINGS[0])
    with pytest.raises(ValueError, match="full grid"):
        contrasts(rows[:-1], MATCHINGS[0])
    rows[0]["J"] = 0.
    with pytest.raises(ValueError, match="Components"):
        contrasts(rows, MATCHINGS[0])


def test_missing_landmark_is_an_attempt_without_a_rank_or_zero_loss():
    unavailable = dict(phase="mid_hold", key="one", available=False,
                       unavailable_reason="landmark_not_reached_before_termination")
    summary = summarize([unavailable])
    assert summary["all"]["attempts"] == 1 and summary["all"]["observed"] == 0
    assert "joint" not in summary["mid_hold"]
    with pytest.raises(ValueError, match="Duplicate"):
        summarize([unavailable, unavailable])


@pytest.mark.parametrize("course", [False, True])
@pytest.mark.parametrize("integrator", ["legacy", "midpoint"])
def test_grid_replay_preserves_source_frame_and_member_weights(tmp_path, monkeypatch, course, integrator):
    from control.observations import FUSION_OBSERVATION, FUSION_SCHEMA
    from data.records import canonical_json, decode_snapshot, snapshot_hash
    from env.scenarios import generate_scene
    from env.world import COURSE_FRAME, MOTION_FRAME, World
    from scripts import enumerate_thesis_configs as grid

    # Exercise both actual controller paths without a checkpoint or an
    # eight-second benchmark run in the unit test.
    actor = SimpleNamespace(policy_mode="fusion", spec=FUSION_OBSERVATION,
                            observation_schema=FUSION_SCHEMA,
                            behavior=lambda x, explore: np.zeros((len(x), 3), np.float32))
    monkeypatch.setattr(grid, "weights", lambda assets, seed: "fixture.pt")
    monkeypatch.setattr("control.controller.load_actor", lambda checkpoint, device: actor)
    monkeypatch.setattr(grid, "HORIZON", .4)
    source = generate_scene(3, 1, 29100000, split="dev")
    original = canonical_json(source)
    job = (source, "approach", tmp_path, tmp_path)
    options = {"course": True} if course else {}
    if integrator != "legacy":
        options["integrator"] = integrator
    record = grid.run(job, **options)
    assert canonical_json(source) == original
    assert record["repeat_exact"] and record["candidates"] == 54
    name = record["key"] + ".json"
    saved = json.loads((tmp_path / "snapshots" / name).read_bytes())
    future = json.loads((tmp_path / "futures" / name).read_bytes())
    world = World(saved["scene"])
    frame = COURSE_FRAME if course else MOTION_FRAME
    assert world.role_mapping()["role_frame"] == frame
    assert world.config.get("integrator", "legacy") == integrator
    if not options:
        assert saved["scene"] == source
    world.restore_state(decode_snapshot(saved["snapshot"]))
    assert world.config.get("integrator", "legacy") == integrator
    assert snapshot_hash(world.save_state()) == record["state_hash"] == future["state_hash"]
    for row in future["candidates"]:
        world.set_coalition_config(row["pi"], row["lambdas"])
        mapping = world.role_mapping()
        assert mapping["role_frame"] == frame
        if course:
            grid._check_course(world, 0, mapping)
        else:
            del mapping["reference_heading"]  # Preserve the original record schema.
        assert row["role_mapping"] == mapping
