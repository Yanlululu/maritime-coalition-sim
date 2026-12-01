"""Adapter distribution, entropy-gradient and checkpoint regression tests.

These checks establish a valid trainable policy objective, not empirical
non-collapse or control success; those require the independent dev/eval runs.
"""
import copy
import math

import numpy as np
import pytest
import torch
from torch.distributions import AffineTransform, Normal, TanhTransform, TransformedDistribution

from control.sac import (BOIDS_FEATURES, CHECKPOINT_FORMAT, EGO_DIM,
                         LEGACY_CHECKPOINT_FORMAT, MASK_START, NEIGHBOR_DIM,
                         OBS_DIM, POLICY_DISTRIBUTION, LowerPolicy, SharedSAC,
                         load_actor)


@pytest.fixture(autouse=True)
def bounded_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def states(count=16):
    generator = torch.Generator().manual_seed(103)
    value = torch.randn(count, OBS_DIM, generator=generator)
    value[:, MASK_START:] = 1.0
    return value


def settings(mode="fusion"):
    return {"policy_mode": mode, "device": "cpu", "theta_init": 0.5,
            "trim_action": -1 / 3, "theta_noise": "uniform", "initial_log_std": -1.5,
            "initial_adapter_log_std": -1.0, "initial_alpha": 0.01,
            "initial_adapter_alpha": 0.1, "learning_rate": 1e-4,
            "gamma": 0.99, "tau": 0.005, "grad_clip": 10.0}


def batch(policy):
    value = states()
    with torch.no_grad():
        joint, _ = policy(value)
    return value, joint, torch.linspace(-1, 1, len(value))[:, None], value * 0.97, torch.zeros(len(value), 1)


def test_conditional_density_includes_half_range_jacobian():
    policy = LowerPolicy(initial_log_std=-1.2, initial_adapter_log_std=-0.7)
    captured = {}
    hook = policy.adapter.register_forward_hook(lambda module, inputs, result: captured.update(mean=result))
    torch.manual_seed(71)
    joint, decision_logp, adapter_logp = policy.sample_components(states())
    hook.remove()
    reference = TransformedDistribution(
        Normal(captured["mean"], policy.adapter_log_std.exp().expand_as(captured["mean"])),
        [TanhTransform(cache_size=1), AffineTransform(loc=0.5, scale=0.5)])
    torch.testing.assert_close(adapter_logp, reference.log_prob(joint[:, 2:3]), atol=2e-6, rtol=2e-6)
    torch.manual_seed(71)
    full_joint, total_logp = policy(states())
    torch.testing.assert_close(full_joint, joint, atol=0, rtol=0)
    torch.testing.assert_close(total_logp, decision_logp + adapter_logp, atol=0, rtol=0)


def test_behavior_and_bellman_policy_are_same_distribution():
    policy = LowerPolicy(initial_log_std=-1.0)
    value = states(32)
    torch.manual_seed(273)
    behavior = policy.behavior(value.numpy(), explore=True)
    torch.manual_seed(273)
    joint, _, _ = policy.sample_components(value)
    np.testing.assert_array_equal(behavior, joint.detach().numpy())
    # Identical states have independent Adapter noise, not one shared batch offset.
    repeated = value[0:1].repeat(128, 1)
    with torch.no_grad():
        policy.mean.weight.zero_()
        policy.mean.bias.zero_()
        policy.action_embedding.weight.zero_()
    theta = policy.behavior(repeated.numpy(), explore=True)[:, 2]
    assert np.unique(theta).size > 120
    assert np.all((theta > 0) & (theta < 1))


@pytest.mark.parametrize("bias,expected_sign", [(-8.0, -1), (8.0, 1)])
def test_entropy_gradient_recovers_saturated_adapter(bias, expected_sign):
    policy = LowerPolicy().double()
    with torch.no_grad():
        policy.adapter.weight.zero_()
        policy.adapter.bias.fill_(bias)
    joint, _, adapter_logp = policy.sample_components(states().double(), deterministic=True)
    direct_gradient = torch.autograd.grad(joint[:, 2].sum(), policy.adapter.bias, retain_graph=True)[0].abs()
    adapter_logp.mean().backward()
    assert float(direct_gradient) < 1e-4
    assert float(policy.adapter.bias.grad) * expected_sign > 1.9
    assert torch.isfinite(adapter_logp).all()


def test_deterministic_weights_can_reach_endpoints_without_acceptance_clamp():
    policy = LowerPolicy()
    values = []
    for bias in (-3.0, 0.0, 3.0):
        with torch.no_grad():
            policy.adapter.weight.zero_()
            policy.adapter.bias.fill_(bias)
        values.append(policy.behavior(states().numpy(), explore=False)[:, 2].mean())
    assert values[0] < 0.01 and values[2] > 0.99
    assert values[1] == 0.5


def test_fusion_has_independent_temperatures_and_nonzero_adapter_gradient():
    learner = SharedSAC(settings())
    original = learner.actor.adapter.weight.detach().clone()
    metrics = learner.update(batch(learner.actor))
    assert metrics["adapter_gradient_norm"] > 0
    assert metrics["decision_gradient_norm"] > 0
    assert not torch.equal(original, learner.actor.adapter.weight)
    assert metrics["adapter_alpha"] > 0 and metrics["alpha"] > 0
    assert metrics["policy_theta_std"] > 0
    assert metrics["deterministic_theta_state_std"] > 0
    assert all(math.isfinite(value) for value in metrics.values())
    assert learner.alpha_optimizer is not learner.adapter_alpha_optimizer


def test_pure_sac_excludes_adapter_entropy_and_updates():
    learner = SharedSAC(settings("sac"))
    original = copy.deepcopy(learner.actor.state_dict())
    joint, decision_logp, adapter_logp = learner.actor.sample_components(states())
    assert torch.all(joint[:, 2] == 1)
    assert torch.count_nonzero(adapter_logp) == 0
    metrics = learner.update(batch(learner.actor))
    assert learner.target_entropy == -2 and learner.log_adapter_alpha is None
    assert metrics["adapter_alpha"] == 0 and metrics["adapter_gradient_norm"] == 0
    for name in ("adapter.weight", "adapter.bias", "adapter_log_std"):
        torch.testing.assert_close(original[name], learner.actor.state_dict()[name], atol=0, rtol=0)


def test_checkpoint_resume_preserves_two_temperatures_and_next_update():
    first = SharedSAC(settings())
    data = batch(first.actor)
    first.update(data)
    snapshot = copy.deepcopy(first.training_state())
    second = SharedSAC(settings())
    second.restore(snapshot)
    torch.manual_seed(18)
    metrics_first = first.update(data)
    torch.manual_seed(18)
    metrics_second = second.update(data)
    assert metrics_first == metrics_second
    for key, value in first.actor.state_dict().items():
        torch.testing.assert_close(value, second.actor.state_dict()[key], atol=0, rtol=0)
    legacy = copy.deepcopy(snapshot)
    legacy.pop("policy_distribution")
    with pytest.raises(ValueError, match="silently resume"):
        second.restore(legacy)


@pytest.mark.parametrize("legacy", [False, True])
def test_checkpoint_loader_preserves_explicit_legacy_distribution(tmp_path, legacy):
    if legacy:
        actor = LowerPolicy(adapter_distribution="legacy-deterministic-v1")
        training = {"actor": actor.state_dict()}
    else:
        learner = SharedSAC(settings())
        actor, training = learner.actor, learner.training_state()
    checkpoint = tmp_path / "model.pt"
    torch.save({"format": LEGACY_CHECKPOINT_FORMAT if legacy else CHECKPOINT_FORMAT,
                "observation_dims": [EGO_DIM, BOIDS_FEATURES, NEIGHBOR_DIM],
                "config": {"theta_noise": "uniform", "policy_mode": "fusion"},
                "training": training}, checkpoint)
    loaded = load_actor(checkpoint)
    assert loaded.adapter_distribution == ("legacy-deterministic-v1" if legacy else POLICY_DISTRIBUTION)
    np.testing.assert_array_equal(actor.behavior(states().numpy(), explore=False),
                                  loaded.behavior(states().numpy(), explore=False))
