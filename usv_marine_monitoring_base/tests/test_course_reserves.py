"""Contracts at the pre-dispatch branch, with no weights or mission replay."""
from copy import deepcopy
from hashlib import sha256

import pytest

from data.records import snapshot_hash
from env.thesis import generate_batch
from env.world import COURSE_FRAME, World
from scripts.collect_ch5_efficacy_data import _decision
from scripts.collect_course_reserves import (
    OPTIONS, _verified, candidates, dispatch_pose, load_handoffs, summarize,
)


def _active():
    world = World(generate_batch(6, 3, 0, split="dev", deadline=210.),
                  config=dict(integrator="midpoint", role_frame=COURSE_FRAME))
    world.apply_decision(_decision(world, 0, [0, 1, 2], False))
    world.release_time[3:] = world.time
    return world


def test_maintain_keeps_existing_course_and_reinforce_reanchors_at_dispatch():
    world = _active()
    # Move the observed target course away from the existing held phase.
    world.target_vel[0] = [-1., 0.]
    assert world.target_reference_heading(0) != world.reference_heading(0)
    before = snapshot_hash(world.save_state())
    old_phase, old_roles = dispatch_pose(world, 0, [])
    new_phase, new_roles = dispatch_pose(world, 0, [4])
    assert old_phase == world.reference_heading(0) == old_roles["reference_heading"]
    assert new_phase == world.target_reference_heading(0) == new_roles["reference_heading"]
    assert old_roles["member_ids"] == [0, 1, 2]
    assert new_roles["member_ids"] == [0, 1, 2, 4]
    assert snapshot_hash(world.save_state()) == before


def test_composition_swap_never_withdraws_or_borrows_and_rejects_stale_releases():
    world = _active()
    options = candidates(world, 0)
    assert tuple(options) == OPTIONS and options["maintain"] == []
    assert len({tuple(m) for m in options.values()}) == 5
    assert sorted(options["add_1"] + options["replace_reserve"]) == options["add_2"]
    assert options["add_3"] == [3, 4, 5]
    world.release_time[4:] = -1.
    assert candidates(world, 0) == {"maintain": [], "add_1": [3]}
    world.status[3] = "APPROACHING"
    assert candidates(world, 0) == {"maintain": []}
    assert not candidates(world, 1)


def test_snapshot_archive_requires_trusted_bytes_before_loading(tmp_path):
    path = tmp_path/"summary.json"
    path.write_bytes(b'{"version":1}')
    digest = sha256(path.read_bytes()).hexdigest()
    assert _verified(path, digest) == {"version": 1}
    with pytest.raises(ValueError, match="Untrusted"):
        load_handoffs(tmp_path, "0"*64)
    with pytest.raises(ValueError, match="SHA-256"):
        load_handoffs(tmp_path, "invalid")
    path.write_bytes(b"not JSON")
    with pytest.raises(ValueError, match="Untrusted"):
        _verified(path, digest)


def test_infeasible_arms_are_attempts_not_failure_labels():
    ref = dict(arm="reference", source_group="group", split="dev", cohort="joint_dev",
               source_id="scene", geometry_sha256="geometry",
               events=[dict(rows=[], unavailable=[dict(candidate=k, reason="not_reached") for k in OPTIONS])])
    stress = dict(deepcopy(ref), arm="stress")
    summary = summarize([ref, stress])
    assert summary["source_groups"] == 1
    for arm in summary["arms"].values():
        assert arm["overall"]["unavailable"] == {"not_reached": 5}
        assert not arm["overall"]["outcomes"]
    with pytest.raises(ValueError, match="Unpaired"):
        summarize([ref])
    with pytest.raises(ValueError, match="Duplicate"):
        summarize([ref, ref])
    stress["events"][0]["unavailable"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        summarize([ref, stress])
