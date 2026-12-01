"""Run the published HeteroMRTA policy on a snapshot of offline observation jobs."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
import sys

import numpy as np
import torch


@dataclass(frozen=True)
class AgentView:
    id: str
    xy: tuple[float, float]
    busy: bool


@dataclass(frozen=True)
class TaskView:
    id: str
    xy: tuple[float, float]
    required: int
    assigned: int
    hold_seconds: float
    done: bool


_UPSTREAM = Path(__file__).resolve().parents[1] / "third_party" / "heteromrta"
_NATIVE_SPEED = 0.2  # TaskEnv's fixed speed on its unit square
_REFERENCE_METRES_PER_SECOND = 1.0  # conversion of durations into native time units


def _make_network():
    from third_party.heteromrta import parameters

    # The pinned, unmodified attention.py imports its sibling by this absolute name.
    previous = sys.modules.get("parameters")
    sys.modules["parameters"] = parameters
    try:
        from third_party.heteromrta.attention import AttentionNet
    finally:
        if previous is None:
            del sys.modules["parameters"]
        else:
            sys.modules["parameters"] = previous

    settings = parameters.TrainParams
    with torch.random.fork_rng(devices=[]):
        return AttentionNet(
            settings.AGENT_INPUT_DIM, settings.TASK_INPUT_DIM, settings.EMBEDDING_DIM
        ).cpu()


class PublishedAllocator:
    """Rank the supplied feasible jobs with the authors' CPU model and greedy decoder.

    Each observer supplies one unit of the first of the five native traits. The
    other four traits are zero. The nominal service duration is the requested
    observation hold, known at decision time. The three per-agent time fields
    are zero because a replay snapshot supplies no individual travel, service
    or waiting-time estimates. A busy observer is marked assigned. The depot
    token denotes the acting observer's present position and is never selectable.
    """

    def __init__(self):
        checkpoint = _UPSTREAM / "model" / "save" / "checkpoint.pth"
        if not checkpoint.is_file() or not (_UPSTREAM / "attention.py").is_file():
            raise FileNotFoundError(
                "Missing HeteroMRTA submodule or checkpoint. Run git submodule update --init."
            )
        # The public archive also holds a NumPy float64 metric. Permit only the
        # scalar/dtype constructors it uses while retaining the restricted loader.
        try:
            from numpy._core.multiarray import scalar
        except ImportError:
            from numpy.core.multiarray import scalar
        safe_types = [(scalar, "numpy.core.multiarray.scalar"), np.dtype, type(np.dtype("float64"))]
        with torch.serialization.safe_globals(safe_types):
            archive = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model = _make_network()
        self.model.load_state_dict(archive["best_model"], strict=True)
        self.model.eval()

    @torch.inference_mode()
    def choose(
        self,
        agent_id: str,
        agents: list[AgentView],
        tasks: list[TaskView],
        allowed: list[str],
        coordinate_scale: float,
    ) -> tuple[str, dict[str, float]]:
        """Score eligible observation records. Positions and coordinate_scale use metres."""
        agent_ids = [agent.id for agent in agents]
        task_ids = [task.id for task in tasks]
        if len(set(agent_ids)) != len(agents) or len(set(task_ids)) != len(tasks):
            raise ValueError("Agent IDs and task IDs must be unique within their respective lists.")
        if agent_id not in agent_ids:
            raise ValueError(f"Acting agent {agent_id!r} is missing from the snapshot.")
        allowed_ids = set(allowed)
        available = {task.id for task in tasks if not task.done}
        if not allowed_ids or not allowed_ids.issubset(available):
            raise ValueError("At least one eligible unfinished task is required; check allowed IDs.")
        if not isfinite(coordinate_scale) or coordinate_scale <= 0:
            raise ValueError("coordinate_scale must be finite and positive.")
        if any(
            task.required <= 0 or task.assigned < 0 or not isfinite(task.hold_seconds)
            or task.hold_seconds < 0 for task in tasks
        ):
            raise ValueError("Task demand must be positive and counts and durations nonnegative.")

        actor = agent_ids.index(agent_id)
        agent_xy = np.asarray([agent.xy for agent in agents], dtype=np.float64)
        task_xy = np.asarray([task.xy for task in tasks], dtype=np.float64)
        if agent_xy.shape != (len(agents), 2) or task_xy.shape != (len(tasks), 2):
            raise ValueError("Each position must contain x and y.")
        if not np.isfinite(agent_xy).all() or not np.isfinite(task_xy).all():
            raise ValueError("Observer and task positions must be finite.")

        # Match TaskEnv.get_current_agent_status and get_current_task_status,
        # including the sign of the offsets (acting observer minus row position).
        agent_rows = np.zeros((len(agents), 11), dtype=np.float32)
        agent_rows[:, 0] = 1
        agent_rows[:, 8:10] = (agent_xy[actor] - agent_xy) / coordinate_scale
        agent_rows[:, 10] = [agent.busy for agent in agents]

        site_offsets = (agent_xy[actor] - task_xy) / coordinate_scale
        native_time_in_seconds = coordinate_scale * _NATIVE_SPEED / _REFERENCE_METRES_PER_SECOND
        task_rows = np.zeros((len(tasks) + 1, 15), dtype=np.float32)
        task_rows[0, 5:10] = -1  # native depot token
        task_rows[0, 14] = 1
        task_rows[1:, 0] = [task.required - task.assigned for task in tasks]
        task_rows[1:, 5] = [task.required for task in tasks]
        task_rows[1:, 10] = [task.hold_seconds / native_time_in_seconds for task in tasks]
        task_rows[1:, 11] = np.linalg.norm(site_offsets, axis=1) / _NATIVE_SPEED
        task_rows[1:, 12:14] = site_offsets
        task_rows[1:, 14] = [task.done or task.assigned >= task.required for task in tasks]

        mask = torch.tensor([[True, *(task.id not in allowed_ids for task in tasks)]])
        selected_agent = torch.tensor([[[actor]]], dtype=torch.long)
        probabilities, _ = self.model(
            torch.from_numpy(task_rows).unsqueeze(0),
            torch.from_numpy(agent_rows).unsqueeze(0),
            mask,
            selected_agent,
        )
        scores = {
            task.id: float(probabilities[0, index])
            for index, task in enumerate(tasks, start=1) if task.id in allowed_ids
        }
        if not all(isfinite(value) for value in scores.values()):
            raise RuntimeError("HeteroMRTA returned a non-finite probability.")
        return max(scores, key=scores.__getitem__), scores
