"""Transfer HeteroMRTA's published best model to APF marine observation."""

from pathlib import Path

import numpy as np
import torch


def initialize_from_reference(policy, path=None):
    """Embed measured marine features in the input space of the pretrained policy.

    The two constant matrices are folded into the trainable input layers once.
    The subsequent REINFORCE training and inference use the ordinary policy.
    Source input order follows TaskEnv.get_current_{agent,task}_status.
    """
    if policy.observation_schema != "range":
        raise ValueError("The pretrained input mapping requires the range observation")
    if path is None:
        path = Path(__file__).resolve().parents[2] / "refs/HeteroMRTA/model/save/checkpoint.pth"
    path = Path(path)
    # The upstream archive includes a NumPy scalar as metadata. Restrict its
    # deserialization to the three numeric types also used in source_check.
    scalar_builder = np.float64(0).__reduce__()[0]
    numeric_types = [(scalar_builder, "numpy.core.multiarray.scalar"), np.dtype, type(np.dtype("float64"))]
    with torch.serialization.safe_globals(numeric_types):
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["best_model"]

    task = torch.zeros(15, 12)
    # A single shared skill. Three boats at 2/3 skill each meet a demand of 2
    # (within the source training range). Idle has the original depot marker:
    # negative requirements in every skill column and its feasible flag set.
    task[0, 7] = 2
    task[5, 0] = 2
    task[5, 1] = -3
    task[6:10, 1] = -1
    task[10, 10] = 1                         # elapsed hold fraction
    task[11, 8] = 2.5                        # range-only feature, metres / 20
    task[12, 2] = task[13, 3] = -0.5         # deciding USV minus buoy, metres / 100
    task[14, 9] = task[14, 1] = 1            # confirmed buoy or idle token

    agent = torch.zeros(11, 11)
    agent[0, 0] = 2.0 / 3.0
    agent[8, 1] = agent[9, 2] = -0.5         # deciding USV minus peer, metres / 100
    agent[10, 8] = 1                          # committed to an observation
    # Source travel, waiting and estimated work times stay zero. New heading
    # and velocity columns begin at zero weight and remain learnable.
    mapped = dict(state)
    for prefix, matrix in (("task_embedding", task), ("agent_embedding", agent)):
        key = prefix + ".weight"
        mapped[key] = state[key] @ matrix.to(state[key].dtype)
    policy.load_state_dict(mapped, strict=True)
    return path
