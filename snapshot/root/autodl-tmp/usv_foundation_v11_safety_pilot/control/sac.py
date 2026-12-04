"""Shared continuous control for the APF marine observation simulator.

Adapted from ARBoids (Tao et al.), train/policy/networks.py and SAC.py,
commit 67bfd8577c94b1e3a52deca4e77006eba1739c82, Apache License 2.0.
The observation branches and padding mask serve variable-size survey teams.
Both critics receive the two Decision outputs and the applied Adapter weight.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

from .constants import BOIDS_FEATURES, EGO_DIM, NEIGHBOR_DIM


WIDTH = 512
MAX_NEIGHBORS = 5
FORCE_START = EGO_DIM - BOIDS_FEATURES
BOIDS_END = EGO_DIM + 2
MASK_START = BOIDS_END + MAX_NEIGHBORS * NEIGHBOR_DIM
OBS_DIM = MASK_START + MAX_NEIGHBORS
LEGACY_CHECKPOINT_FORMAT = "marine-foundation-sac-v1"
CHECKPOINT_FORMAT = "marine-foundation-sac-v2"
POLICY_DISTRIBUTION = "conditional-squashed-gaussian-v2"


def pack_observation(observation: dict[str, np.ndarray]) -> np.ndarray:
    """Pack a team batch for independent per-vessel replay."""
    ego = np.asarray(observation["ego"], dtype=np.float32)
    neighbors = np.asarray(observation["neighbors"], dtype=np.float32)
    mask = np.asarray(observation["mask"], dtype=bool)
    boids = np.asarray(observation["boids"], dtype=np.float32)
    count = len(ego)
    if ego.shape != (count, EGO_DIM) or boids.shape != (count, 2):
        raise ValueError("Invalid per-vessel state or twin-thrust shape.")
    if neighbors.shape != (count, MAX_NEIGHBORS, NEIGHBOR_DIM) or mask.shape != neighbors.shape[:2]:
        raise ValueError("Invalid padded neighbor batch or validity mask.")
    return np.concatenate((ego, boids, neighbors.reshape(count, -1), mask), axis=1)


def fuse_actions(boids: np.ndarray, joint: np.ndarray) -> np.ndarray:
    """Blend normalized port/starboard thrusts. The actuator map is affine."""
    theta = joint[:, 2:3]
    return (1.0 - theta) * boids + theta * joint[:, :2]


def _initialize(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=0.1)
        nn.init.zeros_(module.bias)


class MeanObservationEmbedding(nn.Module):
    """Independent ego, Boids, and masked mean teammate branches."""

    def __init__(self) -> None:
        super().__init__()
        self.ego = nn.Linear(FORCE_START, WIDTH // 2)
        self.boids = nn.Linear(BOIDS_FEATURES + 2, WIDTH // 2)
        self.neighbor = nn.Linear(NEIGHBOR_DIM, WIDTH // 4)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        own = F.leaky_relu(self.ego(state[:, :FORCE_START]))
        forces = F.leaky_relu(self.boids(state[:, FORCE_START:BOIDS_END]))
        neighbors = state[:, BOIDS_END:MASK_START].reshape(-1, MAX_NEIGHBORS, NEIGHBOR_DIM)
        valid = state[:, MASK_START:].bool().unsqueeze(-1)
        embedded = F.leaky_relu(self.neighbor(neighbors.masked_fill(~valid, 0.0)))
        pooled = embedded.masked_fill(~valid, 0.0).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
        return torch.cat((own, forces, pooled), dim=1)


class LowerPolicy(nn.Module):
    """Squashed Gaussian Decision policy and action-conditioned Adapter."""

    def __init__(self, theta_init: float = 0.5, trim_action: float = 0.0, theta_noise: str = "uniform",
                 initial_log_std: float = 0.0, *, initial_adapter_log_std: float = -1.0,
                 adapter_distribution: str = POLICY_DISTRIBUTION) -> None:
        super().__init__()
        if not 0 < theta_init < 1 or not -1 < trim_action < 1:
            raise ValueError("Initial action and mixture must lie inside their tanh ranges.")
        if theta_noise not in {"uniform", "gaussian"}:
            raise ValueError("Choose the public code's uniform noise or the paper's Gaussian noise.")
        if not math.isfinite(initial_log_std) or not -20 <= initial_log_std <= 2:
            raise ValueError("initial_log_std must lie in [-20,2]")
        if adapter_distribution not in {POLICY_DISTRIBUTION, "legacy-deterministic-v1"}:
            raise ValueError("Unknown Adapter policy distribution")
        if not math.isfinite(initial_adapter_log_std) or not -5 <= initial_adapter_log_std <= 2:
            raise ValueError("initial_adapter_log_std must lie in [-5,2]")
        self.theta_noise = theta_noise
        self.adapter_distribution = adapter_distribution
        self.policy_mode = "fusion"
        self.observation = MeanObservationEmbedding()
        self.hidden1 = nn.Linear(WIDTH * 5 // 4, WIDTH)
        self.hidden2 = nn.Linear(WIDTH, WIDTH)
        self.mean = nn.Linear(WIDTH, 2)
        self.log_std = nn.Linear(WIDTH, 2)
        self.action_embedding = nn.Linear(4, WIDTH // 4)
        self.adapter = nn.Linear(WIDTH * 5 // 4, 1)
        # The original conditional Adapter mean and complete trunk are retained.
        # One learned scalar supplies its conditional distribution's exploration
        # scale. No interval restriction is imposed on the learned mean weight.
        if adapter_distribution == POLICY_DISTRIBUTION:
            self.adapter_log_std = nn.Parameter(torch.tensor(float(initial_adapter_log_std)))
        self.apply(_initialize)
        # Defaults reproduce the source's zero biases. Optional priors are recorded.
        nn.init.constant_(self.mean.bias, math.atanh(trim_action))
        nn.init.constant_(self.log_std.bias, initial_log_std)
        nn.init.constant_(self.adapter.bias, math.atanh(2.0 * theta_init - 1.0))

    def forward(
        self,
        state: torch.Tensor,
        deterministic: bool = False,
        with_logprob: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        joint, decision_log_prob, adapter_log_prob = self.sample_components(
            state, deterministic=deterministic, with_logprob=with_logprob)
        log_prob = None if decision_log_prob is None else decision_log_prob + adapter_log_prob
        return joint, log_prob

    @staticmethod
    def _tanh_log_jacobian(latent: torch.Tensor) -> torch.Tensor:
        return 2.0 * (math.log(2.0) - latent - F.softplus(-2.0 * latent))

    def sample_components(self, state: torch.Tensor, deterministic: bool = False,
                          with_logprob: bool = True):
        """Sample p(a_DRL|s) p(theta|s,a_DRL), with both exact densities.

        The triangular conditional transform has the product Jacobian even
        though the Adapter mean depends on the sampled Decision. Consequently
        both entropy terms belong in the Bellman backup and actor objective.
        Pure SAC bypasses the Adapter and returns a zero Adapter log density.
        """
        hidden = F.leaky_relu(self.hidden1(self.observation(state)))
        hidden = F.leaky_relu(self.hidden2(hidden))
        mean = self.mean(hidden)
        if deterministic and not with_logprob:
            latent = mean
            log_prob = None
        else:
            deviation = self.log_std(hidden).clamp(-20.0, 2.0).exp()
            distribution = Normal(mean, deviation)
            latent = mean if deterministic else distribution.rsample()
            log_prob = None
            if with_logprob:
                # Stable log Jacobian for the tanh transform, including near saturation.
                correction = self._tanh_log_jacobian(latent)
                log_prob = (distribution.log_prob(latent) - correction).sum(dim=1, keepdim=True)
        decision = latent.tanh()
        if self.policy_mode == "sac":
            return (torch.cat((decision, torch.ones_like(decision[:, :1])), dim=1),
                    log_prob, None if log_prob is None else torch.zeros_like(log_prob))
        base_action = state[:, EGO_DIM:BOIDS_END]
        action_features = F.leaky_relu(self.action_embedding(torch.cat((decision, base_action), dim=1)))
        adapter_mean = self.adapter(torch.cat((action_features, hidden), dim=1))
        if self.adapter_distribution == "legacy-deterministic-v1":
            theta = 0.5 * (adapter_mean.tanh() + 1.0)
            adapter_log_prob = None if log_prob is None else torch.zeros_like(log_prob)
        else:
            adapter_std = self.adapter_log_std.clamp(-5.0, 2.0).exp().expand_as(adapter_mean)
            adapter_normal = Normal(adapter_mean, adapter_std)
            adapter_latent = adapter_mean if deterministic else adapter_normal.rsample()
            theta = 0.5 * (adapter_latent.tanh() + 1.0)
            adapter_log_prob = None
            if with_logprob:
                correction = self._tanh_log_jacobian(adapter_latent) - math.log(2.0)
                adapter_log_prob = adapter_normal.log_prob(adapter_latent) - correction
        return torch.cat((decision, theta), dim=1), log_prob, adapter_log_prob

    @torch.inference_mode()
    def behavior(self, packed: np.ndarray, explore: bool) -> np.ndarray:
        state = torch.as_tensor(packed, device=self.mean.weight.device, dtype=torch.float32)
        joint, _ = self(state, deterministic=not explore, with_logprob=False)
        if explore and self.policy_mode != "sac" and self.adapter_distribution == "legacy-deterministic-v1":
            theta = joint[:, 2:3]
            noise = torch.empty((1, 1), device=theta.device, dtype=theta.dtype)
            if self.theta_noise == "uniform":
                noise.uniform_(-0.1, 0.1)
            else:
                noise.normal_(std=0.1)
            theta.add_(noise).clamp_(0.0, 1.0)
        return joint.cpu().numpy()

    def distribution_config(self) -> dict:
        """Constructor metadata for multiprocessing and checkpoint loading."""
        return {"theta_noise": self.theta_noise, "adapter_distribution": self.adapter_distribution,
                "initial_adapter_log_std": (float(self.adapter_log_std.detach().clamp(-5.0, 2.0).cpu())
                                            if hasattr(self, "adapter_log_std") else -1.0)}

    def act(self, observation: dict[str, np.ndarray], explore: bool = False) -> np.ndarray:
        state = pack_observation(observation)
        return fuse_actions(state[:, EGO_DIM:BOIDS_END], self.behavior(state, explore))


class ActionValue(nn.Module):
    """One branch of ARBoids' double critic with its own observation embedding."""

    def __init__(self) -> None:
        super().__init__()
        self.observation = MeanObservationEmbedding()
        self.joint_action = nn.Linear(3, WIDTH // 4)
        self.hidden1 = nn.Linear(WIDTH * 3 // 2, WIDTH)
        self.hidden2 = nn.Linear(WIDTH, WIDTH)
        self.value = nn.Linear(WIDTH, 1)
        self.apply(_initialize)

    def forward(self, state: torch.Tensor, joint: torch.Tensor) -> torch.Tensor:
        joint_features = F.leaky_relu(self.joint_action(joint))
        hidden = F.leaky_relu(self.hidden1(torch.cat((self.observation(state), joint_features), dim=1)))
        return self.value(F.leaky_relu(self.hidden2(hidden)))


class TwinCritic(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q1 = ActionValue()
        self.q2 = ActionValue()

    def forward(self, state: torch.Tensor, joint: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.q1(state, joint), self.q2(state, joint)


class SharedSAC:
    """Shared per-vessel replay and independent double-Q Bellman backups."""

    def __init__(self, settings: dict) -> None:
        self.policy_mode = settings.get("policy_mode", "fusion")
        if self.policy_mode not in ("fusion", "sac"):
            raise ValueError("policy_mode must be fusion or sac")
        self.device = torch.device(settings["device"])
        self.actor = LowerPolicy(settings["theta_init"], settings["trim_action"], settings["theta_noise"],
                                 settings.get("initial_log_std", 0.0),
                                 initial_adapter_log_std=settings.get("initial_adapter_log_std", -1.0)).to(self.device)
        self.actor.policy_mode = self.policy_mode
        self.critic = TwinCritic().to(self.device)
        self.target = copy.deepcopy(self.critic).requires_grad_(False)
        initial_alpha = float(settings.get("initial_alpha", 1.0))
        if not math.isfinite(initial_alpha) or initial_alpha <= 0:
            raise ValueError("initial_alpha must be finite and positive")
        self.log_alpha = nn.Parameter(torch.full((1,), math.log(initial_alpha), device=self.device))
        rate = settings["learning_rate"]
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=settings.get('actor_learning_rate', rate), eps=1e-5)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=rate, eps=1e-5)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=rate)
        self.log_adapter_alpha = None
        self.adapter_alpha_optimizer = None
        if self.policy_mode == "fusion":
            adapter_alpha = float(settings.get("initial_adapter_alpha", 0.1))
            if not math.isfinite(adapter_alpha) or adapter_alpha <= 0:
                raise ValueError("initial_adapter_alpha must be finite and positive")
            self.log_adapter_alpha = nn.Parameter(torch.full((1,), math.log(adapter_alpha), device=self.device))
            self.adapter_alpha_optimizer = torch.optim.Adam([self.log_adapter_alpha], lr=rate)
        self.gamma = settings["gamma"]
        self.tau = settings["tau"]
        self.grad_clip = settings["grad_clip"]
        # The actuator and [0,1] Adapter distributions have different units and
        # entropy ranges. Their temperatures are learned independently, so the
        # two actuator dimensions cannot hide a collapsed Adapter entropy.
        self.decision_target_entropy = float(settings.get("decision_target_entropy", -2.0))
        self.adapter_target_entropy = float(settings.get("adapter_target_entropy", -0.5))
        if not math.isfinite(self.decision_target_entropy) or not math.isfinite(self.adapter_target_entropy):
            raise ValueError("Entropy targets must be finite")
        if self.adapter_target_entropy > 0.0:
            raise ValueError("A distribution on [0,1] cannot have positive differential entropy")
        self.target_entropy = self.decision_target_entropy + (self.adapter_target_entropy if self.policy_mode == "fusion" else 0.0)
        self.updates = 0

    def _joint_for_mode(self, joint):
        if self.policy_mode == "sac":
            return torch.cat((joint[:, :2], torch.ones_like(joint[:, 2:3])), dim=1)
        return joint

    def update(self, batch: tuple[torch.Tensor, ...]) -> dict[str, float]:
        state, joint, reward, successor, terminal = batch
        alpha = self.log_alpha.detach().exp()
        adapter_alpha = (self.log_adapter_alpha.detach().exp()
                         if self.log_adapter_alpha is not None else torch.zeros_like(alpha))
        with torch.no_grad():
            next_joint, next_decision_logp, next_adapter_logp = self.actor.sample_components(successor)
            next_joint = self._joint_for_mode(next_joint)
            q1, q2 = self.target(successor, next_joint)
            entropy_term = alpha * next_decision_logp + adapter_alpha * next_adapter_logp
            target = reward + self.gamma * (1.0 - terminal) * (torch.minimum(q1, q2) - entropy_term)

        q1, q2 = self.critic(state, joint)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.grad_clip, error_if_nonfinite=True)
        self.critic_optimizer.step()

        self.critic.requires_grad_(False)
        try:
            policy_joint, decision_logp, adapter_logp = self.actor.sample_components(state)
            policy_joint = self._joint_for_mode(policy_joint)
            q1, q2 = self.critic(state, policy_joint)
            policy_value = torch.minimum(q1, q2)
            actor_loss = (alpha * decision_logp + adapter_alpha * adapter_logp - policy_value).mean()
            # Diagnose whether the critic rewards the Decision or the Adapter;
            # the diagnostic changes neither the objective nor parameter grads.
            q_action_gradient = torch.autograd.grad(policy_value.sum(), policy_joint,
                                                    retain_graph=True)[0].detach()
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            adapter_gradient = self.actor.adapter.weight.grad
            adapter_gradient_norm = (float(adapter_gradient.norm().detach())
                                     if adapter_gradient is not None else 0.0)
            decision_gradient_norm = float(self.actor.mean.weight.grad.norm().detach())
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip, error_if_nonfinite=True)
            self.actor_optimizer.step()
        finally:
            self.critic.requires_grad_(True)

        alpha_loss = -(self.log_alpha * (decision_logp.detach() + self.decision_target_entropy)).mean()
        self.alpha_optimizer.zero_grad(set_to_none=True)
        alpha_loss.backward()
        torch.nn.utils.clip_grad_norm_([self.log_alpha], self.grad_clip, error_if_nonfinite=True)
        self.alpha_optimizer.step()
        adapter_alpha_loss = torch.zeros((), device=self.device)
        if self.log_adapter_alpha is not None:
            adapter_alpha_loss = -(self.log_adapter_alpha *
                                   (adapter_logp.detach() + self.adapter_target_entropy)).mean()
            self.adapter_alpha_optimizer.zero_grad(set_to_none=True)
            adapter_alpha_loss.backward()
            torch.nn.utils.clip_grad_norm_([self.log_adapter_alpha], self.grad_clip, error_if_nonfinite=True)
            self.adapter_alpha_optimizer.step()
        with torch.no_grad():
            for source, target_param in zip(self.critic.parameters(), self.target.parameters()):
                target_param.lerp_(source, self.tau)
            deterministic_joint, _ = self.actor(state, deterministic=True, with_logprob=False)
        self.updates += 1
        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item(),
            "alpha_loss": alpha_loss.item(),
            "alpha": self.log_alpha.detach().exp().item(),
            "adapter_alpha": (self.log_adapter_alpha.detach().exp().item()
                              if self.log_adapter_alpha is not None else 0.0),
            "adapter_alpha_loss": adapter_alpha_loss.item(),
            "decision_entropy": -decision_logp.mean().item(),
            "adapter_entropy": -adapter_logp.mean().item(),
            "adapter_log_std": self.actor.adapter_log_std.detach().item(),
            "adapter_gradient_norm": adapter_gradient_norm,
            "decision_gradient_norm": decision_gradient_norm,
            "q_theta_gradient_mean": q_action_gradient[:, 2].mean().item(),
            "q_decision_gradient_norm": q_action_gradient[:, :2].norm(dim=1).mean().item(),
            "policy_theta_mean": policy_joint[:, 2].mean().item(),
            "policy_theta_std": policy_joint[:, 2].std(unbiased=False).item(),
            "policy_theta_min": policy_joint[:, 2].min().item(),
            "policy_theta_max": policy_joint[:, 2].max().item(),
            "deterministic_theta_mean": deterministic_joint[:, 2].mean().item(),
            "deterministic_theta_state_std": deterministic_joint[:, 2].std(unbiased=False).item(),
        }

    def training_state(self) -> dict:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "target": self.target.state_dict(),
            "log_alpha": self.log_alpha.detach(),
            "log_adapter_alpha": (self.log_adapter_alpha.detach() if self.log_adapter_alpha is not None else None),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "alpha_optimizer": self.alpha_optimizer.state_dict(),
            "adapter_alpha_optimizer": (self.adapter_alpha_optimizer.state_dict()
                                        if self.adapter_alpha_optimizer is not None else None),
            "updates": self.updates,
            "policy_mode": self.policy_mode,
            "target_entropy": self.target_entropy,
            "decision_target_entropy": self.decision_target_entropy,
            "adapter_target_entropy": self.adapter_target_entropy,
            "policy_distribution": POLICY_DISTRIBUTION,
            "actor_config": self.actor.distribution_config(),
        }

    def restore(self, state: dict) -> None:
        if state.get("policy_distribution") != POLICY_DISTRIBUTION:
            raise ValueError("Legacy deterministic-Adapter training cannot silently resume under the v2 stochastic objective")
        if state.get("policy_mode", "fusion") != self.policy_mode:
            raise ValueError("Cannot resume a fusion checkpoint as independently trained pure SAC or vice versa")
        if (state.get("decision_target_entropy") != self.decision_target_entropy or
                state.get("adapter_target_entropy") != self.adapter_target_entropy):
            raise ValueError("Resuming with changed entropy objectives requires an explicitly separate experiment")
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.target.load_state_dict(state["target"])
        self.log_alpha.data.copy_(state["log_alpha"])
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])
        self.alpha_optimizer.load_state_dict(state["alpha_optimizer"])
        if self.log_adapter_alpha is not None:
            self.log_adapter_alpha.data.copy_(state["log_adapter_alpha"])
            self.adapter_alpha_optimizer.load_state_dict(state["adapter_alpha_optimizer"])
        self.updates = int(state["updates"])


def read_checkpoint(path: str | Path, *, memory_map: bool = True) -> dict:
    state = torch.load(Path(path), map_location="cpu", weights_only=True, mmap=memory_map)
    if state.get("format") not in {CHECKPOINT_FORMAT, LEGACY_CHECKPOINT_FORMAT} or state.get("observation_dims") != [EGO_DIM, BOIDS_FEATURES, NEIGHBOR_DIM]:
        raise ValueError("Checkpoint and foundation observation schema are incompatible.")
    if state["format"] == CHECKPOINT_FORMAT and state["training"].get("policy_distribution") != POLICY_DISTRIBUTION:
        raise ValueError("v2 checkpoint is missing its stochastic policy distribution contract")
    return state


def load_actor(path: str | Path, device: str = "cpu") -> LowerPolicy:
    state = read_checkpoint(path)
    # Evaluation should not consume randomness used by allocating/training a separate policy.
    with torch.random.fork_rng(devices=[]):
        if state["format"] == LEGACY_CHECKPOINT_FORMAT:
            actor = LowerPolicy(theta_noise=state["config"]["theta_noise"],
                                adapter_distribution="legacy-deterministic-v1")
        else:
            actor = LowerPolicy(**state["training"]["actor_config"])
    actor.load_state_dict(state["training"]["actor"])
    actor.policy_mode = state["config"].get("policy_mode", "fusion")
    return actor.to(device).eval()
