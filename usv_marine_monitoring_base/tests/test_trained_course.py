"""Checks for the course SAC mechanics, not evidence about policy quality."""
from copy import deepcopy

import numpy as np
import pytest
import torch

from control.rollout import RolloutCost
from control.sac import BOIDS_END, EGO_DIM
from control.train import Replay, add_collected_transition
from control.trained_course import (CONTRACT, FORMAT, TrainedCourseController,
                                    inputs, load_course_actor)
from data.records import snapshot_hash
from env.thesis import generate_batch
from env.world import COURSE_FRAME, World
from scheduling.dispatch_baseline import DispatchBaseline
from scheduling.engine import run_mission
from scripts.train_course import actor_hash, collect, make_learner, source


@pytest.fixture(scope="module")
def learner():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3)
        yield make_learner()


@pytest.fixture
def course_world():
    w = World(source(0), dict(integrator="midpoint", role_frame=COURSE_FRAME))
    w.apply_decision(DispatchBaseline().schedule(w.global_state()))
    return w


def test_teacher_channel_is_masked_for_decision_but_exposed_to_adapter(learner, course_world):
    rule, obs, packed = inputs(course_world)
    assert packed.shape == (6, 77)
    np.testing.assert_allclose(packed[:, EGO_DIM:BOIDS_END], rule)
    x = torch.as_tensor(packed)
    other = x.clone()
    other[:, EGO_DIM:BOIDS_END] *= -1.
    assert torch.equal(learner.actor.observation(x), learner.actor.observation(other))
    with torch.no_grad():
        # Probe the explicit Adapter input rather than its random output.
        seen = []
        hook = learner.actor.action_embedding.register_forward_pre_hook(
            lambda _, args: seen.append(args[0].clone()))
        try:
            joint, _ = learner.actor(x, deterministic=True, with_logprob=False)
            alternate, _ = learner.actor(other, deterministic=True, with_logprob=False)
        finally:
            hook.remove()
    assert torch.equal(joint[:, :2], alternate[:, :2])
    assert torch.equal(seen[0][:, 2:], x[:, EGO_DIM:BOIDS_END])
    assert torch.equal(seen[1][:, 2:], other[:, EGO_DIM:BOIDS_END])


def test_real_sac_step_uses_post_dispatch_state_and_physical_rewards(learner):
    model = deepcopy(learner)
    replay = Replay(256)
    frames = []

    def insert(transition):
        frames.append(transition)
        add_collected_transition(replay, transition)

    source = generate_batch(6, 3, 7200, split="train", deadline=1.39)
    row = collect(source, model.actor, insert)
    assert row["terminal"] == "timeout" and row["active"] == replay.size
    assert frames[-1]["policy_terminal"].all()
    for left, right in zip(frames, frames[1:]):
        np.testing.assert_array_equal(left["successor"], right["state"])
    assert np.isclose(replay.reward[:replay.size].sum(), row["active_reward_sum"])
    start = actor_hash(model.actor)
    stats = model.update(replay.sample(16, np.random.default_rng(0), "cpu"))
    assert actor_hash(model.actor) != start and model.updates == 1
    assert stats["decision_gradient_norm"] > 0. and stats["adapter_gradient_norm"] > 0.
    assert set(model.actor.parameters()) == set(model.actor_optimizer.param_groups[0]["params"])


def test_course_role_override_and_loaded_trajectory(tmp_path, learner, course_world):
    # Artificial fixture tests serialization only. No claim of trained performance.
    checkpoint = tmp_path/"fixture.pt"
    fixture = dict(format=FORMAT, contract=CONTRACT, actor=learner.actor.state_dict(),
                   updates=1, bc_updates=1)
    torch.save(fixture, checkpoint)
    policy = TrainedCourseController(checkpoint)
    w = course_world
    assignment = w._crews[0]
    q = policy.action_details(w)
    assert np.all((q["theta"] > 0.) & (q["theta"] < 1.))
    snapshot = w.save_state()
    pi, weights = [1, 2, 0], [0., .5, 1.]
    engine = RolloutCost(w, policy)
    a = engine.rollout_cost(snapshot, pi, weights, .41)
    b = engine.rollout_cost(snapshot, pi, weights, .41)
    assert a["cost"] == b["cost"] and snapshot_hash(snapshot) == snapshot_hash(w.save_state())
    w.set_coalition_config(pi, weights)
    d = policy.action_details(w)
    assert d["role_maps"][0]["lambdas_role"] == [1., 0., .5]
    np.testing.assert_array_equal(d["decision"][assignment[2]], d["action"][assignment[2]])
    np.testing.assert_array_equal(d["boids"][assignment[0]], d["action"][assignment[0]])
    other = w._crews[1]
    np.testing.assert_array_equal(d["theta"][other], q["theta"][other])
    # Deployment and the deterministic version of the collector act identically.
    scene = generate_batch(6, 3, 7200, split="train", deadline=1.23)
    check = collect(scene, policy.actor, deterministic=True)
    w = World(scene, dict(integrator="midpoint", role_frame=COURSE_FRAME))
    run_mission(w, policy, DispatchBaseline())
    assert w.minimum_separation == check["min_distance"] and check["controls"] == w.control_steps
    for bad in [dict(fixture, updates=0), dict(fixture, contract=dict(CONTRACT, packed_dim=69)),
                dict(fixture, format="marine-foundation-sac-v3")]:
        torch.save(bad, checkpoint)
        with pytest.raises(ValueError):
            load_course_actor(checkpoint)


def test_train_sources_isolated_and_all_crew_sizes():
    assert {source(i)["n_usv"] for i in range(2, 12, 3)} == {3, 4, 5, 6}
    assert len({source(i)["seed"] for i in range(36)}) == 36
    for i in [-1, 600]:
        with pytest.raises(ValueError):
            source(i)
    dev = generate_batch(6, 3, 0, split="dev", deadline=1.1)
    with pytest.raises(ValueError):
        collect(dev)
    with pytest.raises(ValueError):
        collect(dev, insert=lambda _: None, deterministic=True)


def test_new_actor_grid_does_not_use_transfer_weights(tmp_path, learner, monkeypatch):
    from env.scenarios import generate_scene
    from scripts import enumerate_thesis_configs as grid
    from scripts.check_trained_course import run

    checkpoint = tmp_path/"fixture.pt"
    torch.save(dict(format=FORMAT, contract=CONTRACT, actor=learner.actor.state_dict(),
                    updates=1, bc_updates=1), checkpoint)

    def unexpected(*args):
        raise AssertionError("The trained actor must not use a raw v5 checkpoint")
    monkeypatch.setattr(grid, "weights", unexpected)
    monkeypatch.setattr(grid, "HORIZON", .2)
    source = generate_scene(3, 1, 29100000, split="dev")
    result = grid.run((source, "approach", None, tmp_path), trained_course=checkpoint, integrator="midpoint")
    assert result["repeat_exact"] and result["candidates"] == 54
    with pytest.raises(ValueError):
        grid.run((source, "approach", tmp_path, tmp_path), trained_course=checkpoint, integrator="midpoint")
    # Compare all physical controller states, commands, and rewards by digest.
    row = run(generate_batch(6, 3, 0, split="dev", deadline=1.3),
              TrainedCourseController(checkpoint), tmp_path, repeat=True)
    assert row["verified_collector_replay"] and row["terminal"] == "timeout"


def test_audit_detects_actuator_mismatch_even_if_archive_hashed(tmp_path, learner):
    from data.records import atomic_npz, file_sha256
    from scripts.audit_course import verify_trace
    from scripts.check_trained_course import run

    checkpoint = tmp_path/"fixture.pt"
    torch.save(dict(format=FORMAT, contract=CONTRACT, actor=learner.actor.state_dict(),
                    updates=1, bc_updates=1), checkpoint)
    scene = generate_batch(6, 3, 0, split="dev", deadline=1.41)
    row = run(scene, TrainedCourseController(checkpoint), tmp_path, repeat=False)
    path = tmp_path / (str(row["seed"])+".npz")
    verify_trace(row, path)
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    arrays["thrust"][0,0,0] += 1.
    atomic_npz(path, **arrays)
    row["raw_sha256"] = file_sha256(path)
    with pytest.raises(ValueError, match="fusion and safety"):
        verify_trace(row, path)
