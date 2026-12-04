"""One shared learned fusion policy for every active and idle vessel."""

from __future__ import annotations

import contextlib
import copy
from pathlib import Path

import numpy as np
import torch

from .features import observe
from .matching import arrival_cost_matrix, hungarian_assignment
from .sac import BOIDS_END, EGO_DIM, LowerPolicy, load_actor, pack_observation


BASELINES = ("ARBoids", "Boids", "SAC", "ArrivalCost+Fusion")


class FusionController:
    """Deterministic closed-loop controller; physical state belongs to World.

    Learned baselines require a real checkpoint unless training=True is
    explicit. Fixed coalition lambda values override the adaptive Adapter
    only for fusion baselines; Boids and SAC remain their named endpoints.
    """

    def __init__(self, checkpoint=None, baseline="ARBoids", device="cpu", seed=0,
                 *, training=False, actor=None):
        if baseline not in BASELINES:
            raise ValueError(f"baseline must be one of {BASELINES}")
        self.baseline = baseline
        self.seed = int(seed)
        self.device = torch.device(device)
        self.checkpoint = str(Path(checkpoint)) if checkpoint is not None else None
        self._frozen_configuration = False
        if actor is not None and not training:
            raise ValueError("Supplying a live Actor requires explicit training=True")
        if checkpoint is not None and actor is not None:
            raise ValueError("Choose an on-disk checkpoint or a live training Actor")
        if checkpoint is not None:
            self.actor = load_actor(checkpoint, self.device)
            if baseline == "SAC" and self.actor.policy_mode != "sac":
                raise ValueError("The SAC baseline requires an independently trained policy_mode=sac checkpoint")
            if baseline in ("ARBoids", "ArrivalCost+Fusion") and self.actor.policy_mode != "fusion":
                raise ValueError("Fusion baselines require a policy_mode=fusion checkpoint")
        elif actor is not None:
            self.actor = actor
        elif training:
            # Isolate initialization from any enclosing experiment RNG stream.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.seed)
                self.actor = LowerPolicy().to(self.device)
        elif baseline == "Boids":
            self.actor = None
        else:
            raise ValueError(f"{baseline} requires a trained checkpoint; use Boids for pretraining development")

    def save_state(self):
        return {"frozen_configuration": self._frozen_configuration}

    def restore_state(self, state):
        self._frozen_configuration = bool(state["frozen_configuration"])

    @contextlib.contextmanager
    def frozen_configuration(self):
        old = self._frozen_configuration
        self._frozen_configuration = True
        try:
            yield self
        finally:
            self._frozen_configuration = old

    def set_coalition_config(self, world, pi, lambdas=None, target_id=0):
        world.set_coalition_config(pi, lambdas, target_id=target_id)

    def _arrival_matching(self, world):
        if self.baseline != "ArrivalCost+Fusion" or self._frozen_configuration:
            return
        period = float(world.config.get("dt_config", 1.0))
        for j, members in enumerate(world._crews):
            if not len(members) or world.confirmed[j]:
                continue
            old = world.coalition_configs[j]
            last = float(old.get("arrival_updated_at", -np.inf))
            if world.time + 1e-9 < last + period:
                continue
            proposal = hungarian_assignment(world, j)
            previous = list(old["pi"])
            costs = arrival_cost_matrix(world, j)
            old_cost = float(costs[np.arange(len(previous)), previous].sum())
            new_cost = float(costs[np.arange(len(proposal)), proposal].sum())
            # Require a material decrease to avoid assignment chatter. This
            # changes only discrete slot ownership, never pose or task time.
            hysteresis = float(world.config.get("matching_hysteresis", 0.05))
            if not np.isfinite(last) or new_cost + hysteresis < old_cost:
                world.set_coalition_config(proposal, copy.deepcopy(old.get("lambdas")), target_id=j)
            world.coalition_configs[j]["arrival_updated_at"] = float(world.time)

    def action_details(self, world):
        self._arrival_matching(world)
        observation = observe(world)
        base = observation["boids"]
        if self.actor is None:
            decision = np.zeros_like(base)
            theta = np.zeros((world.n_usv, 1), dtype=np.float32)
        else:
            joint = self.actor.behavior(pack_observation(observation), explore=False)
            decision = joint[:, :2]
            theta = joint[:, 2:3].copy()
        if self.baseline == "Boids":
            theta.fill(0.0)
        elif self.baseline == "SAC":
            theta.fill(1.0)
        else:
            for j, members in enumerate(world._crews):
                if not len(members):
                    continue
                fixed = world.coalition_configs[j].get("lambdas")
                if fixed is not None:
                    values = np.asarray(fixed, dtype=np.float32)
                    if values.shape != (len(members),) or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
                        raise ValueError("Fixed fusion weights must have one [0,1] value per sorted coalition member")
                    theta[np.asarray(members, dtype=int), 0] = values
        action = (1.0 - theta) * base + theta * decision
        if action.shape != (world.n_usv, 2) or not np.isfinite(action).all():
            raise FloatingPointError("Controller generated invalid twin-thruster commands")
        return {"action": np.clip(action, -1.0, 1.0), "boids": base,
                "decision": decision, "theta": theta, "observation": observation}

    def act(self, world):
        return self.action_details(world)["action"]
