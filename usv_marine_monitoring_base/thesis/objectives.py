"""Strict search ordering and separate, set-based final tolerance selection.

This module implements proposal pages 17--19. It is intentionally not the old
pairwise epsilon comparator. The old v1.2 functions retain their old semantics.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import fsum, isfinite
from typing import Callable, Iterable, TypeVar

T = TypeVar("T")


@dataclass(frozen=True, order=True)
class Objective:
    shortfall: float
    makespan: float

    def __post_init__(self) -> None:
        if not isfinite(self.shortfall) or self.shortfall < 0:
            raise ValueError("Reliability shortfall must be finite and nonnegative")
        if not isfinite(self.makespan) or self.makespan < 0:
            raise ValueError("Makespan must be finite and nonnegative")

    @classmethod
    def from_probabilities(cls, probabilities: Iterable[float], *, p_min: float,
                           completion_times: Iterable[float], batch_start: float = 0.0) -> "Objective":
        probabilities, completion_times = list(probabilities), list(completion_times)
        if len(probabilities) != len(completion_times):
            raise ValueError("Every task needs a probability and completion time")
        if not isfinite(p_min) or not 0 <= p_min <= 1 or not isfinite(batch_start):
            raise ValueError("Invalid probability threshold or batch start")
        if any(not isfinite(p) or not 0 <= p <= 1 for p in probabilities):
            raise ValueError("Probabilities must be finite and in [0,1]")
        if any(not isfinite(t) or t < batch_start for t in completion_times):
            raise ValueError("Completion times must be finite and not precede batch start")
        return cls(fsum(max(0.0, p_min - p) for p in probabilities),
                   max(completion_times, default=batch_start) - batch_start)


def compare_strict(left: Objective, right: Objective) -> int:
    return (left > right) - (left < right)


def nondominated(candidates: Iterable[T], *, objective: Callable[[T], Objective] = lambda x: x,
                 tie_break: Callable[[T], object] = lambda x: ()) -> list[T]:
    """Keep one canonical representative of each nondominated objective pair.

    Ordering by increasing risk permits a monotone scan. Equal-risk candidates
    with a longer duration and equal-duration candidates with a greater risk are
    dominated. Ties with identical objective pairs use the supplied stable key.
    """
    ordered = sorted(candidates, key=lambda x: (objective(x), tie_break(x)))
    result, best_time = [], float("inf")
    for item in ordered:
        value = objective(item)
        if not isinstance(value, Objective):
            raise TypeError("A thesis Objective is required")
        if value.makespan < best_time:
            result.append(item)
            best_time = value.makespan
    return result


def select_final(candidates: Iterable[T], *, epsilon: float,
                 objective: Callable[[T], Objective] = lambda x: x,
                 tie_break: Callable[[T], object] = lambda x: ()) -> T:
    """Zero deficit wins absolutely; otherwise use the fixed minimum-risk band.

    The reference comes from *all* evaluated complete valid candidates in this
    search, not from a chain of pairwise comparisons. This function never changes
    strict current-solution or historical-best updates during the search.
    """
    if not isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be finite and nonnegative")
    front = nondominated(candidates, objective=objective, tie_break=tie_break)
    if not front:
        raise ValueError("At least one complete valid candidate is required")
    reference = min(objective(x).shortfall for x in front)
    limit = 0.0 if reference == 0.0 else reference + epsilon
    eligible = [x for x in front if objective(x).shortfall <= limit]
    return min(eligible, key=lambda x: (objective(x).makespan, objective(x).shortfall, tie_break(x)))
