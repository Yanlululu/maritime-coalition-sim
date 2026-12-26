"""Feedback with a translating formation; explicitly versioned v5 transfer probe."""
import numpy as np

from env.world import COURSE_FRAME
from .controller import FusionController
from .course_feedback import course_action
from .features import observe
from .matching import coalition_role_map
from .observations import FUSION_SCHEMA
from .sac import pack_observation


class CourseController(FusionController):
    """Use the new rule alone or a declared mix with an existing v5 actor.

    This is a compatibility experiment. The actor saw a rotating role frame
    and a different rule action during training. The deployed frame and the
    actual rule action are recorded separately from the checkpoint schema.
    Fixed weights supplied via World always take precedence in a rollout.
    """
    version = "formation-course-v1"

    def __init__(self, checkpoint=None, *, weight=0.):
        if not 0. <= weight <= 1. or (checkpoint is None and weight != 0.):
            raise ValueError("A positive weight requires a v5 checkpoint")
        super().__init__(checkpoint, baseline="ARBoids" if checkpoint else "Boids", seed=41)
        self.weight = float(weight)
        if self.actor is not None:
            spec = self.actor.spec
            if spec.schema != FUSION_SCHEMA or spec.packed_dim != 77:
                raise ValueError("Only the 77-feature actor is supported for the transfer probe")
        self.baseline = "CourseRule" if self.actor is None else "CourseFusionTransfer"

    def action_details(self, world):
        rule = course_action(world)
        theta = np.full((world.n_usv, 1), self.weight)
        maps = {}
        for j, ids in enumerate(world._crews):
            if not len(ids):
                continue
            fixed = world.coalition_configs[j].get("lambdas")
            if fixed is not None:
                theta[ids, 0] = fixed
            maps[j] = coalition_role_map(world, j, lambdas=theta[ids, 0])
        decision = np.zeros_like(rule)
        obs = None
        if self.actor is not None:
            obs = observe(world, mode="fusion", schema=FUSION_SCHEMA)
            obs["boids"] = rule.astype(np.float32)
            decision = self.actor.behavior(pack_observation(obs), explore=False)[:, :2]
        elif theta.any():
            raise ValueError("A positive configuration weight requires a learned policy")
        action = (1.-theta)*rule + theta*decision
        if not np.isfinite(action).all() or np.abs(action).max() > 1.+1e-9:
            raise FloatingPointError("Invalid course command")
        return dict(action=action, theta=theta, decision=decision, boids=rule, observation=obs,
                    role_maps=maps, role_frame=COURSE_FRAME,
                    observation_schema="course-v5-transfer-v1" if obs else None)
