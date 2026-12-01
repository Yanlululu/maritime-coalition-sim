"""Track a preannounced survey speed and absolute heading in the WAM-V simulation."""

from pathlib import Path

import numpy as np
import torch

from .control import ACTION_DIM, FORCE_LIMIT_N, HIDDEN, ROOT, actor_actions, observation


SCHEMA = "survey-absolute-course-v1"
DEFAULT_CHECKPOINT = ROOT / "models" / "course_actor.pt"
FEATURE_DIMS = (7, 2)


def wrapped(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def course_observation(references, speeds, peer_speeds, heading_errors, yaw_rates, previous_pairs):
    """Use cruise measurements and signed (planned minus measured) heading error in radians."""
    ref, speed, peers, errors, yaw = (np.asarray(v, dtype=float) for v in
                                      (references, speeds, peer_speeds, heading_errors, yaw_rates))
    previous = np.asarray(previous_pairs, dtype=float)
    if ref.ndim != 1 or any(v.shape != ref.shape for v in (speed, peers, errors, yaw)):
        raise ValueError("Course inputs must be equal-length one-dimensional arrays")
    if ref.size == 0 and previous.shape == (0,):
        previous = previous.reshape(0, 2)
    if previous.shape != (ref.size, 2):
        raise ValueError("One pair of previous normalized inputs is required per vessel")
    if not all(np.isfinite(v).all() for v in (previous, errors, yaw)) or (np.abs(previous) > 1 + 1e-7).any():
        raise ValueError("Heading and yaw must be finite; previous commands must be in [-1, 1]")
    _, cruise = observation(ref, speed, peers, previous.mean(axis=1))
    error = wrapped(errors)
    # The native model gives positive yaw moment for positive (left - right) force.
    differential = np.clip(0.78 * error - 1.10 * yaw, -0.65, 0.65)
    rule = np.clip(np.column_stack((cruise + differential, cruise - differential)), -1, 1)
    # The native actor consumes the rule pair in its second block and one group
    # observation in its final two-wide embedding.
    features = np.column_stack((ref, speed, np.sin(error), np.cos(error), yaw,
                                previous, rule, peers, peers - speed))
    return features.astype(np.float32), rule


def blended_commands(action, rule):
    action = np.asarray(action)
    if action.shape != (len(rule), ACTION_DIM) or not np.isfinite(action).all():
        raise ValueError("Expected a finite native left/right action and gate for each vessel")
    learned = np.clip(action[:, :2], -1.0, 1.0)
    gate = np.clip(action[:, 2], 0.0, 1.0)
    applied = (1 - gate[:, None]) * rule + gate[:, None] * learned
    return np.clip(applied, -1, 1), gate, learned


class CourseController:
    def __init__(self, path=DEFAULT_CHECKPOINT):
        from third_party.arboids.train.policy.networks import ActorAdap

        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        if payload.get("schema") != SCHEMA:
            raise ValueError("Expected a survey absolute-course actor checkpoint")
        with torch.random.fork_rng(devices=[]):
            self.actor = ActorAdap(*FEATURE_DIMS, ACTION_DIM, HIDDEN, 1.0)
        self.actor.load_state_dict(payload["actor_state_dict"], strict=True)
        self.actor.eval()

    def course_commands(self, references, speeds, peer_speeds, heading_errors, yaw_rates, previous_pairs):
        """Return both simulated propulsion inputs and the learned/rule record for each vessel."""
        features, rule = course_observation(references, speeds, peer_speeds, heading_errors,
                                            yaw_rates, previous_pairs)
        if not len(rule):
            return []
        native = actor_actions(self.actor, features, deterministic=True)
        applied, gates, learned = blended_commands(native, rule)
        return [
            {"left_n": float(left * FORCE_LIMIT_N), "right_n": float(right * FORCE_LIMIT_N),
             "left": float(left), "right": float(right), "gate": float(gate),
             "rule_left": float(rule_l), "rule_right": float(rule_r),
             "learned_left": float(actor_l), "learned_right": float(actor_r)}
            for (left, right), gate, (rule_l, rule_r), (actor_l, actor_r)
            in zip(applied, gates, rule, learned)
        ]
