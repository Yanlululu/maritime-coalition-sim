"""Foundation event-driven scheduling, independent of legacy marine/RL code."""

from .base import BaseScheduler, ScheduleDecision
from .baselines import Fixed3Parallel, NearestDistance, NoReinforcement
from .alns import GenericALNS
from .calibration import CalibratedEfficacyEstimator, fit_efficacy_calibration
from .engine import MissionResult, run_mission
from .execution import EXECUTION_POLICY_VERSION, FleetExecutionController, ensure_fleet_execution_controller
from .attention_baselines import HeteroMRTAWrapper, SADCHERWrapper, TorchAttentionBackend
from .attention_smoke import smoke_attention_wrappers
from .model_core import (
    AnalyticEfficacyEstimator,
    BaseEfficacyEstimator,
    ConstraintIssue,
    ConstraintViolation,
    DecodedSchedule,
    EfficacyEstimate,
    EPSILON_P,
    LexicographicObjective,
    NominalStatePredictor,
    TaskTiming,
    check_hard_constraints,
    compare_objectives,
    decode_plan,
    decode_schedule,
    estimate_current_efficacy,
    lexicographic_objective,
    validate_decision,
)

__all__ = [
    "BaseScheduler", "ScheduleDecision", "NearestDistance", "Fixed3Parallel",
    "NoReinforcement", "GenericALNS", "BaseEfficacyEstimator", "EfficacyEstimate",
    "AnalyticEfficacyEstimator", "CalibratedEfficacyEstimator", "fit_efficacy_calibration", "ConstraintIssue", "ConstraintViolation",
    "DecodedSchedule", "TaskTiming", "LexicographicObjective", "check_hard_constraints",
    "validate_decision", "decode_plan", "decode_schedule", "estimate_current_efficacy",
    "lexicographic_objective", "MissionResult", "run_mission",
    "EPSILON_P", "NominalStatePredictor", "compare_objectives",
    "HeteroMRTAWrapper", "SADCHERWrapper", "TorchAttentionBackend",
    "smoke_attention_wrappers",
    "EXECUTION_POLICY_VERSION", "FleetExecutionController", "ensure_fleet_execution_controller",
]
