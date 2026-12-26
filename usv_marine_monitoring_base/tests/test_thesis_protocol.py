"""Development diagnostics are separate from the frozen v1.2 gate suite."""
from copy import deepcopy

import numpy as np
import pytest

from data.thesis_protocol import BATCH, LEGACY, collision_context, task_followup, with_batch_deadline
from env.scenarios import canonical_bytes, generate_scene
from env.world import World
from scheduling import Fixed3Parallel
from scripts.collect_ch5_efficacy_data import observation_features
from scripts.diagnose_thesis import summarize, weights


def test_derived_budget_agrees_across_world_scheduler_and_observation():
    scene = generate_scene(6, 3, 29_140_000, split="dev")
    saved = canonical_bytes(scene)
    derived = with_batch_deadline(scene)
    assert canonical_bytes(scene) == saved
    assert derived["id"] != scene["id"]
    world = World(derived)
    state = world.global_state()
    assert {target["deadline"] for target in state["targets"]} == {world.horizon}
    world.apply_decision(Fixed3Parallel().schedule(state))
    world.step(np.full((6, 2), -1./3.))
    for j in np.unique(world.assignments):
        _, features = observation_features(world, int(j))
        assert features["remaining_deadline_s"] == features["remaining_episode_s"] == world.horizon - world.time
    with pytest.raises(ValueError):
        with_batch_deadline(derived)
    for split in ("eval", "final_holdout"):
        with pytest.raises(ValueError):
            with_batch_deadline(dict(scene, split=split))


def test_physical_timeout_is_exact_including_pending_tasks():
    scene = generate_scene(6, 3, 29_140_001, split="dev")
    # Artificial short durations only in this fixture. Leave every task pending.
    for target, duration in zip(scene["targets"], (1.07, 1.13, 1.21)):
        target["deadline"] = duration
    scene["config"]["horizon"] = 1.21
    for example, deadline in ((scene, 1.07), (with_batch_deadline(scene), 1.21)):
        world = World(example)
        while not world.done:
            world.step(np.full((6, 2), -1./3.))
        assert world.reason == "timeout"
        assert world.time == pytest.approx(deadline)


def test_fixed_crew_followup_distinguishes_competing_events_and_own_outcomes():
    sample = dict(target_id=0, time_s=3., deadline_s=30.)
    assignments = [1, 0, -1]
    collision = dict(reason="target_collision", first=0, second=1)
    assert collision_context(collision, assignments) == "own_target"
    assert collision_context(dict(collision, first=2), assignments) == "idle_target"
    assert collision_context(dict(collision, second=0), assignments) == "other_target"
    other = task_followup(sample, [], None, collision, assignments, 27.)
    assert other["censored"] and other["safe_confirmation"] is None
    assert other["conditional_time_s"] is None
    own = task_followup(sample, [], None, dict(collision, first=1), assignments, 27.)
    assert not own["censored"] and own["safe_confirmation"] is False
    assert own["conditional_time_s"] is None
    success = task_followup(sample, [], 22., collision, assignments, 27.)
    assert success["safe_confirmation"] and success["conditional_time_s"] == 19.
    changed = task_followup(sample, [dict(target_id=0, time=12., kind="reinforcement")],
                            22., collision, assignments, 27.)
    assert changed["censored"] and changed["observed_s"] == 9.
    assert task_followup(sample, [], None, None, assignments, 29.)["censored"]
    assert task_followup(sample, [], None, None, assignments, 30.)["safe_confirmation"] is False


def test_paired_report_rejects_duplicate_or_missing_arms():
    row = dict(source_sha256="case", checkpoint_sha256="model", method="Fixed3Parallel",
               protocol=BATCH, reason="timeout", followup={}, task_completion_s=[None],
               collision_context=None, confirmed=0, reinforcements=0, constraint_violations=0)
    with pytest.raises(ValueError, match="Incomplete"):
        summarize([row])
    with pytest.raises(ValueError, match="Duplicate"):
        summarize([row, deepcopy(row)])
    assert summarize([row, dict(row, protocol=LEGACY)])["transitions"] == {"timeout -> timeout": 1}


def test_weights_rejected_before_loading_wrong_model(tmp_path):
    bad = tmp_path / "usv_foundation_v12/results/v12/main_training_attempt003/fusion_seed_41/checkpoints/validation_000700000.pt"
    bad.parent.mkdir(parents=True)
    bad.write_bytes(b"wrong model")
    with pytest.raises(ValueError, match="700k"):
        weights(tmp_path, 41)
