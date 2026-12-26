"""Course-frame SAC for development. Never load legacy fusion weights here.

The Decision embedding sees measured geometry, role errors, guidance fields
and obstacles but not the two teacher actuator values. The conditional
Adapter receives those values explicitly. The critics see all channels.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from env.world import COURSE_FRAME
from .controller import FusionController
from .course_feedback import course_action
from .features import observe
from .matching import coalition_role_map
from .observations import FUSION_SCHEMA
from .sac import (BOIDS_END, EGO_DIM, LowerPolicy, MeanObservationEmbedding,
                  POLICY_DISTRIBUTION, pack_observation)

FORMAT = "course-sac-inference-v1"
SCHEMA = "course-anchored-fusion-v1"
CONTRACT = dict(schema=SCHEMA, packed_dim=77, layout=FUSION_SCHEMA, role_frame=COURSE_FRAME,
                rule="formation-course-v1", decision_input="mask_rule_actuators",
                policy_distribution=POLICY_DISTRIBUTION, policy_mode="fusion")


class DecisionEmbedding(MeanObservationEmbedding):
    def forward(self, state):
        masked = state.clone()
        masked[:, EGO_DIM:BOIDS_END] = 0.
        return super().forward(masked)


def mask_teacher(actor):
    """Install before constructing the policy optimizer or collecting data."""
    if actor.spec.schema != FUSION_SCHEMA or actor.spec.packed_dim != 77:
        raise ValueError("Require the external-context layout")
    layer = DecisionEmbedding("fusion", FUSION_SCHEMA)
    layer.load_state_dict(actor.observation.state_dict())
    actor.observation = layer.to(actor.mean.weight.device)
    return actor


def inputs(world):
    if world.config.get("role_frame") != COURSE_FRAME:
        raise ValueError("The trained policy requires course-frame references")
    rule = course_action(world)
    obs = observe(world, mode="fusion", schema=FUSION_SCHEMA)
    obs["boids"] = rule.astype(np.float32)
    return rule, obs, pack_observation(obs)


def load_course_actor(checkpoint):
    record = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
    if record.get("format") != FORMAT or record.get("contract") != CONTRACT:
        raise ValueError("Incompatible course policy or observation contract")
    if record.get("updates", 0) <= 0 or record.get("bc_updates", 0) <= 0:
        raise ValueError("Development checkpoint must contain both imitation and SAC training")
    with torch.random.fork_rng(devices=[]):
        actor = mask_teacher(LowerPolicy(policy_mode="fusion", observation_schema=FUSION_SCHEMA))
    actor.load_state_dict(record["actor"], strict=True)
    if any(not torch.isfinite(p).all() for p in actor.parameters()):
        raise ValueError("Nonfinite course actor weights")
    return actor.eval()


class TrainedCourseController(FusionController):
    version = "course-trained-sac-v1"

    def __init__(self, checkpoint, *, weight=None):
        if weight is not None and not 0. <= weight <= 1.:
            raise ValueError("Weight must be in [0,1]")
        super().__init__(baseline="Boids")
        self.actor = load_course_actor(checkpoint)
        self.baseline = "CourseTrainedSAC"
        self.checkpoint = str(checkpoint)
        self.weight = weight

    def action_details(self, world):
        rule, obs, packed = inputs(world)
        joint = self.actor.behavior(packed, explore=False)
        decision = joint[:, :2]
        theta = joint[:, 2:3].astype(float)
        if self.weight is not None:
            theta.fill(self.weight)
        maps = {}
        for j, ids in enumerate(world._crews):
            if not len(ids):
                continue
            fixed = world.coalition_configs[j].get("lambdas")
            if fixed is not None:
                theta[ids, 0] = fixed
            maps[j] = coalition_role_map(world, j, lambdas=theta[ids, 0])
        action = (1.-theta)*rule + theta*decision
        if not np.isfinite(action).all() or np.abs(action).max() > 1.+1e-9:
            raise FloatingPointError("Invalid course policy action")
        return dict(action=action, theta=theta, decision=decision, boids=rule, observation=obs,
                    role_maps=maps, role_frame=COURSE_FRAME, observation_schema=SCHEMA)
