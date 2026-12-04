"""Explicit extension points; no unimplemented method is used by baselines."""

from abc import ABC, abstractmethod


class AbstractFutureCostEstimator(ABC):
    @abstractmethod
    def predict(self, features):
        """Return a learned cost estimate once a separate research method exists."""
        raise NotImplementedError


class CEMPlanner:
    """Reserved future extension, deliberately not a functional optimizer."""

    def optimize(self, *args, **kwargs):
        raise NotImplementedError("CEM is not implemented in the research foundation")
