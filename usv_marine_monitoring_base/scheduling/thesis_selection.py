"""Re-reviewed proposal §4.1.3. Keep the v1.2 pairwise tolerance isolated."""
from __future__ import annotations

from dataclasses import dataclass
from math import isclose, isfinite


def strict_key(value):
    pair = (float(value.shortfall), float(value.makespan))
    if not all(isfinite(v) and v >= 0 for v in pair):
        raise ValueError("Require finite nonnegative reliability deficit and duration")
    return pair


def strictly_better(candidate, incumbent):
    key = strict_key(candidate)
    return incumbent is None or key < strict_key(incumbent)


@dataclass(frozen=True)
class Entry:
    objective: object
    plan: object
    key: tuple


class RoundArchive:
    """One event, fixed tolerance. Search, strict record and final choice differ."""

    def __init__(self, epsilon):
        if not isfinite(epsilon) or epsilon < 0:
            raise ValueError("Invalid preset tolerance")
        self._epsilon = float(epsilon)
        self.current = self.best = None
        self.front = []
        self.evaluated = 0

    @property
    def epsilon(self):
        return self._epsilon

    def consider(self, item):
        value = strict_key(item.objective)
        self.evaluated += 1
        # A restart may change the current plan, never the historical record.
        improved = self.current is None or strictly_better(item.objective, self.current.objective)
        if improved:
            self.current = item
        if self.best is None or strictly_better(item.objective, self.best.objective):
            self.best = item
        for old in self.front:
            prior = strict_key(old.objective)
            if (prior[0] <= value[0] and prior[1] <= value[1]
                    and (prior != value or old.key <= item.key)):
                return improved
        self.front = [old for old in self.front if
                      old.objective.shortfall < value[0] or old.objective.makespan < value[1]]
        self.front.append(item)
        return improved

    def select(self):
        if not self.front:
            raise ValueError("No complete plan with supported conditional durations")
        minimum = self.best.objective.shortfall
        limit = 0.0 if minimum == 0.0 else minimum + self.epsilon
        # A sum of binary probability differences can exceed a decimal
        # boundary by a few ulps. Never relax the zero-deficit rule or ε=0.
        eligible = [e for e in self.front if e.objective.shortfall <= limit or
                    (minimum > 0. and self.epsilon > 0. and
                     isclose(e.objective.shortfall, limit, rel_tol=0., abs_tol=1e-12))]
        return min(eligible, key=lambda e: (e.objective.makespan, e.objective.shortfall, e.key))
