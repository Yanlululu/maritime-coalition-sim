"""Scheduling contracts. Decisions describe assignments, never physical motion."""

from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass
class ScheduleDecision:
    """Immediate additions and a complete, revisable plan for unstarted tasks.

    ``pending_order`` excludes tasks that are already active or are started by
    ``new_coalitions``. Its members may be busy now: the decoder waits for their
    estimated releases. A pending assignment is advisory, not a reservation.
    """

    new_coalitions: list[dict[str, Any]] = field(default_factory=list)
    reinforcements: list[dict[str, Any]] = field(default_factory=list)
    pending_order: list[int] = field(default_factory=list)
    pending_coalitions: dict[int, list[int]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return deepcopy({
            "new_coalitions": self.new_coalitions,
            "reinforcements": self.reinforcements,
            "pending_order": self.pending_order,
            "pending_coalitions": self.pending_coalitions,
            "metadata": self.metadata,
        })

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ScheduleDecision":
        return cls(
            new_coalitions=deepcopy(list(value.get("new_coalitions", []))),
            reinforcements=deepcopy(list(value.get("reinforcements", []))),
            pending_order=[int(i) for i in value.get("pending_order", [])],
            pending_coalitions={
                int(k): [int(i) for i in v]
                for k, v in value.get("pending_coalitions", {}).items()
            },
            metadata=deepcopy(dict(value.get("metadata", {}))),
        )


class BaseScheduler(ABC):
    """A scheduler must not mutate the supplied snapshot or advance time."""

    @abstractmethod
    def schedule(self, global_state: Mapping[str, Any]) -> ScheduleDecision:
        raise NotImplementedError
