"""Foundation event-driven scheduling, independent of legacy marine/RL code."""

from .base import BaseScheduler, ScheduleDecision
from .baselines import Fixed3Parallel, NearestDistance, NoReinforcement
from .alns import GenericALNS
from .calibration import CalibratedEfficacyEstimator, fit_efficacy_calibration
from .engine import MissionResult, run_mission
from .model_core import (
    AnalyticEfficacyEstimator,
    BaseEfficacyEstimator,
    ConstraintIssue,
    ConstraintViolation,
    DecodedSchedule,
    EfficacyEstimate,
    LexicographicObjective,
    TaskTiming,
    check_hard_constraints,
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
]
