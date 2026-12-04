"""Versioned physical-only SAC and rule-guided fusion neural contracts."""
from dataclasses import dataclass

ROLE_FRAME = "target-motion-front-clockwise-v1"
LEGACY_FUSION_SCHEMA = "marine-fusion-role-v3"
NEAREST_FUSION_SCHEMA = "marine-fusion-physical-context-v4"
FUSION_SCHEMA = "marine-fusion-external-context-v5"
FUSION_CONTEXT_SCHEMAS = (NEAREST_FUSION_SCHEMA, FUSION_SCHEMA)
PURE_SAC_SCHEMA = "marine-physical-sac-v1"


@dataclass(frozen=True)
class ObservationSpec:
    schema: str
    policy_mode: str
    ego_dim: int
    context_dim: int
    context_kind: str
    own_dim: int = 19
    neighbor_dim: int = 7
    max_neighbors: int = 5

    @property
    def context_end(self):
        return self.own_dim + self.context_dim

    @property
    def mask_start(self):
        return self.context_end + self.max_neighbors * self.neighbor_dim

    @property
    def packed_dim(self):
        return self.mask_start + self.max_neighbors

    def metadata(self):
        return {"schema": self.schema, "policy_mode": self.policy_mode,
                "ego_dim": self.ego_dim, "own_dim": self.own_dim,
                "context_dim": self.context_dim, "context_kind": self.context_kind,
                "neighbor_dim": self.neighbor_dim, "max_neighbors": self.max_neighbors,
                "packed_dim": self.packed_dim, "role_frame": ROLE_FRAME}


LEGACY_FUSION_OBSERVATION = ObservationSpec(LEGACY_FUSION_SCHEMA, "fusion", 27, 10, "boids_forces_and_action")
NEAREST_FUSION_OBSERVATION = ObservationSpec(NEAREST_FUSION_SCHEMA, "fusion", 27, 18,
                                   "boids_forces_action_and_obstacle_kinematics")
FUSION_OBSERVATION = ObservationSpec(FUSION_SCHEMA, "fusion", 27, 18,
                                   "boids_forces_action_and_external_obstacle_kinematics")
PURE_SAC_OBSERVATION = ObservationSpec(PURE_SAC_SCHEMA, "sac", 19, 8, "observable_obstacle_kinematics")


LOCAL_MOTION_SCHEMA = 'marine-physical-sac-observed-acceleration-diagnostic-v1'
PURE_MOTION_OBSERVATION = ObservationSpec(LOCAL_MOTION_SCHEMA, "sac", 21, 8, "current_physical_context_and_measured_target_acceleration", own_dim=21)

def observation_spec(mode="fusion", schema=None):
    if mode == "pure":
        mode = "sac"
    if mode not in ("fusion", "sac"):
        raise ValueError("Observation mode must be fusion or sac")
    if mode == "sac":
        spec = PURE_MOTION_OBSERVATION if schema == LOCAL_MOTION_SCHEMA else PURE_SAC_OBSERVATION
    elif schema == LEGACY_FUSION_SCHEMA:
        spec = LEGACY_FUSION_OBSERVATION
    elif schema == NEAREST_FUSION_SCHEMA:
        spec = NEAREST_FUSION_OBSERVATION
    else:
        spec = FUSION_OBSERVATION
    if schema is not None and schema != spec.schema:
        raise ValueError("Observation schema does not match the declared training role")
    return spec
