"""Fixed-heading survey speed control using the original ARBoids adaptive actor."""

from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "models" / "survey_actor.pt"
SCHEMA = "survey-cruise-speed-v1"
FEATURE_DIMS = (3, 2)
ACTION_DIM = 3
HIDDEN = 32
FORCE_LIMIT_N = 400.0


def observation(references, speeds, peer_speeds, previous):
    """Build the two native feature blocks and one two-value group embedding."""
    ref, speed, group, last = (np.asarray(v, dtype=np.float64)
                               for v in (references, speeds, peer_speeds, previous))
    if ref.ndim != 1 or any(v.shape != ref.shape for v in (speed, group, last)):
        raise ValueError("Cruise inputs must be equal-length one-dimensional arrays")
    if not all(np.isfinite(v).all() for v in (ref, speed, group, last)):
        raise ValueError("Cruise inputs must be finite")
    if (ref < 0).any() or (np.abs(last) > 1.0 + 1e-7).any():
        raise ValueError("References must be nonnegative and previous commands in [-1, 1]")

    # Nominal longitudinal drag in the pinned WAM-V is 100*u + 150*|u|*u.
    # The feedforward term is shared equally between its two thrusters.
    cruise = (100 * ref + 150 * ref**2) / 2 + 180 * (ref - speed)
    velocity_alignment = 45 * (group - speed)
    rule = np.clip((cruise + velocity_alignment) / FORCE_LIMIT_N, -1, 1)
    # ActorAdap reads the last two entries of the second block as its Boids action.
    values = np.column_stack((ref, speed, last, rule, rule, group, group - speed))
    return values.astype(np.float32), rule


def projected_command(raw, rule):
    """Combine the two learned components and the rule without generating yaw."""
    raw = np.asarray(raw)
    rule = np.asarray(rule)
    if raw.shape != (len(rule), ACTION_DIM) or not np.isfinite(raw).all():
        raise ValueError("Expected three finite adaptive actor outputs per vessel")
    learned = np.clip(raw[:, :2].mean(axis=1), -1.0, 1.0)
    gate = np.clip(raw[:, 2], 0.0, 1.0)
    command = np.clip((1 - gate) * rule + gate * learned, -1.0, 1.0)
    return command, gate, learned


def actor_actions(actor, features, deterministic):
    with torch.no_grad():
        actions, _ = actor(torch.from_numpy(features), deterministic=deterministic,
                           with_logprob=False)
    return actions.cpu().numpy()


class SurveyController:
    """Use a trained CPU actor to advance cruise speed on a preassigned heading."""

    def __init__(self, checkpoint=DEFAULT_CHECKPOINT):
        from third_party.arboids.train.policy.networks import ActorAdap

        payload = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
        if payload.get("schema") != SCHEMA:
            raise ValueError("Checkpoint does not use the survey cruise feature schema")
        with torch.random.fork_rng(devices=[]):
            self.actor = ActorAdap(*FEATURE_DIMS, ACTION_DIM, HIDDEN, 1.0)
        self.actor.load_state_dict(payload["actor_state_dict"], strict=True)
        self.actor.eval()

    def commands(self, references, speeds, peer_speeds, previous):
        """Return equal-thrust commands and the three constituents for auditing."""
        features, rule = observation(references, speeds, peer_speeds, previous)
        if not len(rule):
            return []
        raw = actor_actions(self.actor, features, deterministic=True)
        command, gate, learned = projected_command(raw, rule)
        return [
            {"force_n": float(c * FORCE_LIMIT_N), "command": float(c),
             "gate": float(g), "rule": float(r), "learned": float(a)}
            for c, g, r, a in zip(command, gate, rule, learned)
        ]
