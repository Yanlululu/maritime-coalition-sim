"""Explicit adapters to real upstream attention networks, not heuristic aliases.

SADCHER: Bichler et al., arXiv:2510.14851, sections IV-A/B;
https://github.com/jakbichler/Sadcher/blob/main/models/scheduler_network.py
robot/task GATs, independent Transformers, distance MLP, task and idle heads.
HeteroMRTA: https://github.com/marmotlab/HeteroMRTA/blob/main/attention.py
task/agent encoders, bidirectional cross decoders, global decoder and pointer.

Callers supply the actual network instance, compatible feature encoder and
checkpoint provenance. There is no silent replacement by a rule or random
policy. Only an explicit ``allow_untrained_smoke`` permits an unloaded network.
The shared USV projection is an exact finite assignment of predicted rewards
with 3..6 crews and current non-withdrawal constraints. It adapts the original
task/capability domains; it is not a claim to reproduce their published scores.
HeteroMRTA is queried once per robot against the same observable event state.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import hashlib
import inspect
from itertools import combinations
from pathlib import Path

import numpy as np

from .base import BaseScheduler, ScheduleDecision
from .baselines import _idle_ids, dispatch_ready_plan
from .model_core import AnalyticEfficacyEstimator, decode_plan, state_maps, validate_decision


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def nominal_attention_features(state, current):
    """Declared USV adaptation: 9 robot / 8 task features, not native skill bits.

    An upstream network must be constructed/trained for these dimensions, or a
    caller must provide its own documented native feature_encoder. All times
    are planning estimates/observations, never known physical task durations.
    """
    usvs, targets = state_maps(state)
    now = float(state.get("time", 0.0))
    robot_ids = sorted(usvs)
    target_ids = sorted(tid for tid, target in targets.items() if not target.get("confirmed", False))
    robots, tasks = [], []
    for uid in robot_ids:
        u = usvs[uid]
        heading = float(u.get("heading", 0.0))
        body = u.get("body_velocity", [0.0, 0.0, 0.0])
        robots.append([*np.asarray(u["position"]) / 100.0, max(0.0, current.resource_release[uid] - now) / 100.0,
                       float(str(u.get("status", "IDLE")) == "IDLE"), body[0] / 3.0, body[1] / 3.0,
                       np.cos(heading), np.sin(heading), 1.0])
    for tid in target_ids:
        t = targets[tid]
        tasks.append([*np.asarray(t["position"]) / 100.0, max(0.0, float(t.get("T_hold", 8.0)) - float(t.get("hold", 0.0))) / 100.0,
                      max(0.0, float(t.get("deadline", now + 100.0)) - now) / 100.0,
                      float(not t.get("members")), float(bool(t.get("members"))), 1.0, 0.5])
    return {"robot_ids": robot_ids, "target_ids": target_ids,
            "robot_features": np.asarray(robots, dtype=np.float32),
            "task_features": np.asarray(tasks, dtype=np.float32),
            "task_adjacencies": np.eye(len(tasks), dtype=np.float32),
            "feature_contract": "usv_nominal_9x8_v12"}


def action_eligibility(state, robot_ids, target_ids):
    """True permits an addition/future selection; idle always remains legal.

    Busy members may join a complete *future* initial crew after release. They
    cannot be withdrawn or immediately reassigned to an active task.
    """
    usvs, targets = state_maps(state)
    return np.asarray([[not targets[tid].get("members") or (
        str(usvs[uid].get("status", "IDLE")).upper() == "IDLE" and len(targets[tid]["members"]) < 6)
        for tid in target_ids] + [True] for uid in robot_ids], dtype=bool)


class TorchAttentionBackend:
    """Strict checkpoint loader and native upstream forward-signature adapter."""

    COMPONENTS = {
        "SADCHER": ("robot_embedding", "task_embedding", "robot_GATN", "task_GATN",
                    "robot_transformer_encoder", "task_transformer_encoder", "distance_mlp", "reward_mlp", "idle_mlp"),
        "HeteroMRTA": ("agent_embedding", "task_embedding", "taskEncoder", "agentEncoder",
                      "crossDecoder1", "crossDecoder2", "globalDecoder", "pointer"),
    }

    def __init__(self, model, *, family, provenance, checkpoint=None,
                 feature_encoder=nominal_attention_features, allow_untrained_smoke=False, device="cpu"):
        import torch
        if family not in self.COMPONENTS:
            raise ValueError("Unknown attention architecture family.")
        missing = [name for name in self.COMPONENTS[family] if not hasattr(model, name)]
        if missing:
            raise ValueError(f"The supplied {family} network lacks upstream components: {missing}")
        if not provenance.get("source_url") or not provenance.get("source_revision"):
            raise ValueError("Attention backend requires declared architecture source and revision.")
        if checkpoint is None and not allow_untrained_smoke:
            raise ValueError("A trained checkpoint is required; untrained smoke must be explicit.")
        self.model, self.family, self.device = model.to(device), family, device
        self.feature_encoder = feature_encoder
        self.provenance = deepcopy(provenance)
        self.provenance.update(architecture_family=family, feature_encoder=feature_encoder.__name__,
                               training_status="untrained_smoke" if checkpoint is None else "trained_checkpoint",
                               checkpoint_sha256=None, strict_weight_loading=True)
        source_file = inspect.getsourcefile(type(model))
        self.provenance["backend_source_sha256"] = _sha256(source_file) if source_file and Path(source_file).is_file() else None
        if checkpoint is not None:
            if int(provenance.get("training_steps", 0)) <= 0:
                raise ValueError("Trained provenance must identify positive recorded training steps.")
            digest = _sha256(checkpoint)
            if provenance.get("checkpoint_sha256", digest) != digest:
                raise ValueError("Attention checkpoint identity mismatch.")
            payload = torch.load(checkpoint, map_location=device, weights_only=True)
            state = payload.get("best_model", payload.get("state_dict", payload))
            state = state.get("policy", state)
            state = {key.removeprefix("scheduler_net."): value for key, value in state.items()}
            self.model.load_state_dict(state, strict=True)  # No random leftover layers.
            self.provenance["checkpoint_sha256"] = digest
        self.model.eval()

    def predict(self, state, current):
        import torch
        features = self.feature_encoder(deepcopy(state), current)
        eligibility = action_eligibility(state, features["robot_ids"], features["target_ids"])
        features["action_eligibility"] = eligibility
        robots = torch.as_tensor(features["robot_features"], dtype=torch.float32, device=self.device).unsqueeze(0)
        tasks = torch.as_tensor(features["task_features"], dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            if self.family == "SADCHER":
                adjacency = torch.as_tensor(features["task_adjacencies"], dtype=torch.float32, device=self.device)
                rewards = self.model(robots, tasks, adjacency).squeeze(0)
            else:
                idle = torch.zeros_like(tasks[:, :1])
                idle[..., -1] = 1.0  # Explicit non-padding idle action.
                tasks = torch.cat((tasks, idle), dim=1)
                outputs = []
                for index in range(robots.shape[1]):
                    mask = torch.as_tensor(~eligibility[index], dtype=torch.bool, device=self.device).reshape(1, 1, -1)
                    query = torch.tensor([[[index]]], dtype=torch.long, device=self.device)
                    probabilities, _ = self.model(tasks, robots, mask, query)
                    outputs.append(probabilities.squeeze(0))
                rewards = torch.stack(outputs)
        matrix = rewards.detach().cpu().numpy()
        expected = (len(features["robot_ids"]), len(features["target_ids"]) + 1)
        if matrix.shape != expected or not np.isfinite(matrix).all():
            raise ValueError(f"Attention output must be finite robot-by-(task+idle) rewards of shape {expected}.")
        return features, matrix


class _AttentionWrapper(BaseScheduler):
    family = None

    def __init__(self, backend=None, estimator=None):
        if backend is None or backend.family != self.family:
            raise ValueError(f"{self.family} requires its explicit compatible attention backend.")
        self.backend, self.estimator = backend, estimator or AnalyticEfficacyEstimator()

    def schedule(self, global_state):
        usvs, targets = state_maps(global_state)
        current = decode_plan(global_state, ScheduleDecision(), self.estimator, require_complete_plan=False)
        remaining = [tid for tid, t in targets.items() if not t.get("confirmed", False)]
        if not remaining:
            return ScheduleDecision(metadata={"scheduler": type(self).__name__, "backend": deepcopy(self.backend.provenance)})
        if not 3 <= len(usvs) <= 12:
            raise ValueError("The exact foundation attention projection supports 3..12 vessels.")
        features, rewards = self.backend.predict(global_state, current)
        ids, tids = features["robot_ids"], features["target_ids"]
        if len(set(ids)) != len(ids) or len(set(tids)) != len(tids) or set(ids) != set(usvs) or set(tids) != set(remaining):
            raise ValueError("Backend feature IDs must cover all vessels and only unconfirmed tasks.")
        idle = set(_idle_ids(global_state))
        choices = []
        for column, tid in enumerate(tids):
            existing = targets[tid].get("members", [])
            pool = [i for i, uid in enumerate(ids) if not existing or uid in idle]
            sizes = range(1, 7 - len(existing)) if existing else range(3, min(6, len(ids)) + 1)
            options = [(0, 0.0, ())]
            for size in sizes:
                for indices in combinations(pool, size):
                    score = sum(float(rewards[i, column] - rewards[i, -1]) for i in indices)
                    options.append((sum(1 << i for i in indices), score, tuple(ids[i] for i in indices)))
            choices.append(options)

        @lru_cache(None)
        def solve(column, used):
            if column == len(tids):
                return 0.0, ()
            best = (-float("inf"), ())
            for mask, score, members in choices[column]:
                if used & mask:
                    continue
                value, tail = solve(column + 1, used | mask)
                value += score
                if value > best[0] + 1e-12:
                    best = value, (members, *tail)
            return best

        score, allocations = solve(0, 0)
        plan, selected = ScheduleDecision(), set()
        for tid, members in zip(tids, allocations):
            if targets[tid].get("members"):
                if members:
                    plan.reinforcements.append({"target_id": tid, "members": list(members)})
            elif members:
                plan.pending_order.append(tid)
                plan.pending_coalitions[tid] = list(members)
                selected.add(tid)
        for column, tid in enumerate(tids):
            if targets[tid].get("members") or tid in selected:
                continue
            nonempty = [option for option in choices[column] if option[2]]
            _, _, members = max(nonempty, key=lambda option: (option[1], -len(option[2])))
            plan.pending_order.append(tid)
            plan.pending_coalitions[tid] = list(members)
        decoded = decode_plan(global_state, plan, self.estimator)
        decision = dispatch_ready_plan(global_state, plan, decoded, allowed_starts=selected)
        decision.metadata.update(scheduler=type(self).__name__, backend=deepcopy(self.backend.provenance),
                                  feature_contract=features.get("feature_contract", "caller_declared"),
                                  projection="exact_shared_constraint_reward_assignment", network_reward=score,
                                  physical_time_advanced=False, objective=list(decoded.objective.as_tuple()),
                                  action_mask={"robot_ids": list(ids), "target_ids_and_idle": [*tids, "idle"],
                                               "eligible": action_eligibility(global_state, ids, tids).tolist(),
                                               "enforced_by": "shared_coalition_projection_and_Hetero_pointer_mask" if self.family == "HeteroMRTA" else "shared_coalition_projection"})
        validate_decision(global_state, decision, require_complete_plan=True)
        return decision


class HeteroMRTAWrapper(_AttentionWrapper):
    family = "HeteroMRTA"


class SADCHERWrapper(_AttentionWrapper):
    family = "SADCHER"
