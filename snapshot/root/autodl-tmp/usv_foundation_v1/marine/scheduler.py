"""Causal event-driven coalition allocation for dynamic marine observations."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .attention import AttentionNet


MIN_MEMBERS = 3
MAX_MEMBERS = 6
AGENT_DIM = 11
TASK_DIM = 12
UPPER_FORMAT = "marine-observation-upper-v2"


@dataclass
class Decision:
    tasks: np.ndarray
    agents: np.ndarray
    mask: np.ndarray
    usv: int
    action: int


def make_upper(observation="legacy"):
    if observation not in ("legacy", "range"):
        raise ValueError("Upper observations must select legacy or range")
    policy = AttentionNet(AGENT_DIM, TASK_DIM, embedding_dim=128)
    policy.observation_schema = observation
    return policy


def load_upper(path, device="cpu"):
    data = torch.load(Path(path), map_location=device, weights_only=True, mmap=True)
    if data.get("format") != UPPER_FORMAT:
        raise ValueError("Expected a marine-observation-upper-v2 checkpoint")
    policy = make_upper(data.get("config", {}).get("observation", "legacy")).to(device)
    policy.load_state_dict(data["policy"])
    return policy.eval()


def _counts(assignments, n_targets):
    return np.bincount(assignments[assignments >= 0], minlength=n_targets)


def _rows(world, usv, assignments, counts, observation="legacy"):
    state = world.state
    origin = state[usv, :2]
    assigned = assignments >= 0
    goal = np.zeros((len(state), 2))
    goal[assigned] = (world.target_pos[assignments[assigned]] - origin) / 50.0
    agents = np.column_stack((
        np.ones(len(state)), (state[:, :2] - origin) / 50.0,
        np.sin(state[:, 2]), np.cos(state[:, 2]), state[:, 3:5] / 3.0,
        state[:, 5], assigned, goal,
    )).astype(np.float32)
    # Index zero allows waiting at the current state. It never instructs a
    # vehicle to drive back to a depot. No entry predicts a task duration.
    tasks = np.zeros((len(counts) + 1, TASK_DIM), dtype=np.float32)
    tasks[0, :2] = 1.0
    tasks[1:] = np.column_stack((
        np.ones(len(counts)), np.zeros(len(counts)),
        (world.target_pos - origin) / 50.0, world.target_vel / 0.5,
        counts / MAX_MEMBERS, np.maximum(0, MIN_MEMBERS - counts) / MIN_MEMBERS,
        (MAX_MEMBERS - counts) / MAX_MEMBERS, world.confirmed,
        world.hold / world.T_hold, np.full(len(counts), world.time / world.horizon),
    ))
    if observation == "range":
        tasks[1:, 8] = np.linalg.norm(world.target_pos - origin, axis=1) / 50.0
    return tasks, agents


def _action_mask(world, counts, remaining, cfm, open_limit=1):
    """An event may stage partial teams; it must be possible to complete them all.

    'remaining' counts other still-undecided boats, including boats postponed
    within this same event. No physical step sees a provisional assignment.
    """
    partial = (counts > 0) & (counts < MIN_MEMBERS)
    reserve = int((MIN_MEMBERS - counts[partial]).sum())
    # Starting an empty task consumes two more boats. Filling an unfinished
    # draft frees one reservation; reinforcing a complete team consumes none.
    after_choice = reserve + np.where(counts == 0, MIN_MEMBERS - 1, -partial.astype(int))
    feasible = (~world.confirmed) & (counts < MAX_MEMBERS) & (after_choice <= remaining)
    if cfm and int(partial.sum()) >= open_limit:
        # Original CFM maximum-open-task component, mapped to unfinished
        # same-event drafts. A complete active coalition is not an open draft.
        feasible &= counts > 0
    wait_ok = reserve <= remaining
    if not counts.any() and remaining + 1 == MIN_MEMBERS and feasible.any():
        # Preserve one serviceable team when the whole fleet would otherwise
        # elect to stay idle. Any surplus can still wait at this decision.
        wait_ok = False
    mask = np.r_[not wait_ok, ~feasible]
    if mask.all():
        raise RuntimeError("Infeasible provisional allocation")
    return mask


def _allocate(world, policy, rng, sample, cfm, blocked_since, experience, trace, open_limit=1):
    assignments = world.assignments.copy()
    counts = _counts(assignments, len(world.confirmed))
    if np.any((counts > 0) & ((counts < MIN_MEMBERS) | (counts > MAX_MEMBERS))):
        raise RuntimeError("Physical coalition outside the 3..6 member constraint")
    if np.any(counts[world.confirmed] > 0):
        raise RuntimeError("Completed targets must release all assigned vessels")
    available = np.flatnonzero(assignments < 0).tolist()
    if cfm:
        previously_blocked = [i for i in available if i in blocked_since]
        new = [i for i in available if i not in blocked_since]
        rng.shuffle(new)
        queue = new + sorted(previously_blocked, key=blocked_since.__getitem__)
    else:
        queue = available
    stats = {"deferred": 0, "same_event_retries": 0, "cross_event_retries": 0,
             "policy_choices": 0, "forced_choices": 0}
    actions = []
    device = next(policy.parameters()).device
    round_id = 0
    while queue:
        deferred = []
        committed = False
        for k, usv in enumerate(queue):
            remaining = len(queue) - k - 1 + len(deferred)
            mask = _action_mask(world, counts, remaining, cfm, open_limit)
            blocked_at = blocked_since.get(usv)
            if round_id:
                stats["same_event_retries"] += 1
            elif blocked_at is not None:
                stats["cross_event_retries"] += 1
            if cfm and mask[1:].all():
                deferred.append(usv)
                blocked_since.setdefault(usv, float(world.time))
                stats["deferred"] += 1
                if trace:
                    actions.append({"usv": usv, "decision": "defer", "round": round_id,
                                    "first_blocked_at": blocked_since[usv]})
                continue
            blocked_since.pop(usv, None)
            valid = np.flatnonzero(~mask)
            if len(valid) == 1:
                action = int(valid[0])
                stats["forced_choices"] += 1
            else:
                tasks, agents = _rows(world, usv, assignments, counts, policy.observation_schema)
                with torch.no_grad():
                    p, _ = policy(
                        torch.as_tensor(tasks[None], device=device),
                        torch.as_tensor(agents[None], device=device),
                        torch.as_tensor(mask[None], device=device),
                        torch.tensor([usv], device=device),
                    )
                weights = p[0, valid].cpu().numpy().astype(np.float64)
                if not np.isfinite(weights).all() or weights.sum() <= 0:
                    raise FloatingPointError("Non-finite or empty scheduler action distribution")
                if sample:
                    action = int(rng.choice(valid, p=weights / weights.sum()))
                else:
                    action = int(valid[weights.argmax()])
                if experience is not None:
                    experience.append(Decision(tasks, agents, mask, usv, action))
                stats["policy_choices"] += 1
            if action:
                assignments[usv] = action - 1
                counts[action - 1] += 1
                committed = True
            if trace:
                actions.append({"usv": usv, "decision": int(action - 1), "round": round_id,
                                "first_blocked_at": blocked_at})
        if not committed or not deferred:
            break
        queue = deferred
        round_id += 1
    if np.any((counts > 0) & ((counts < MIN_MEMBERS) | (counts > MAX_MEMBERS))):
        raise RuntimeError("Attempt to advance the physical clock with an invalid coalition")
    return assignments, actions, stats


def nearest_allocation(world):
    """Open the available service with the lowest sum of three approach distances.

    Existing members remain assigned. Spare vessels may reinforce the nearest
    open service with room; all travel, manoeuvring and holding are simulated.
    """
    assignments = world.assignments.copy()
    n_targets = len(world.confirmed)
    counts = _counts(assignments, n_targets)
    distances = np.linalg.norm(world.state[:, None, :2] - world.target_pos[None, :, :], axis=-1)
    free = np.flatnonzero(assignments < 0)
    unopened = np.flatnonzero((counts == 0) & ~world.confirmed)
    while len(free) >= MIN_MEMBERS and len(unopened):
        rank = np.argsort(distances[np.ix_(free, unopened)], axis=0, kind="stable")[:MIN_MEMBERS]
        nearest = free[rank]
        best = int(distances[nearest, unopened[None, :]].sum(axis=0).argmin())
        target = int(unopened[best])
        members = nearest[:, best]
        assignments[members] = target
        counts[target] = len(members)
        free = np.flatnonzero(assignments < 0)
        unopened = np.delete(unopened, best)
    for usv in free:
        candidates = np.flatnonzero((counts >= MIN_MEMBERS) & (counts < MAX_MEMBERS) & ~world.confirmed)
        if not len(candidates):
            break
        target = int(candidates[distances[usv, candidates].argmin()])
        assignments[usv] = target
        counts[target] += 1
    return assignments


def run_mission(world, lower, scheduler, *, period=12.0, sample=False, seed=0,
                trace=False, cfm=False, experience=None, cfm_open_limit=1):
    """Advance one shared World until its terminal event. Time is in seconds.

    CFM can reorder commitments before time advances and carry infeasible
    decisions to later events. It never assigns a decision to an elapsed
    physical timestep. 'experience' receives only nontrivial on-policy choices.
    """
    if not np.isfinite(period) or period <= 0:
        raise ValueError("period must be a positive finite number of seconds")
    if not isinstance(cfm_open_limit, int) or cfm_open_limit < 1:
        raise ValueError("cfm_open_limit must be a positive integer")
    if isinstance(scheduler, str) and scheduler != "greedy":
        raise ValueError("Expected a learned policy or the 'greedy' baseline")
    greedy = isinstance(scheduler, str)
    rng = np.random.default_rng(seed)
    blocked_since = {}
    trajectory = {key: [] for key in (
        "time", "state", "target_pos", "assignments", "hold", "gaps", "valid_counts", "confirmed"
    )}
    events = []
    totals = {"deferred": 0, "same_event_retries": 0, "cross_event_retries": 0,
              "policy_choices": 0, "forced_choices": 0}
    steps = 0
    event_count = 0
    previous_event_time = float(world.time)
    previous_event_physics_steps = int(world.physics_steps)
    next_check = float(world.time) + period
    triggers = ["initial"]
    previous_assignments = world.assignments.copy()
    previous_confirmed = world.confirmed.copy()

    while True:
        if triggers:
            event_count += 1
            before = world.assignments.copy()
            state_before = world.state.copy()
            target_state_before = world.target_pos.copy()
            time_before = float(world.time)
            released = np.flatnonzero((previous_assignments >= 0) & (before < 0))
            newly_confirmed = np.flatnonzero(world.confirmed & ~previous_confirmed)
            actions = []
            if not world.done:
                if greedy:
                    selected = nearest_allocation(world)
                else:
                    selected, actions, stats = _allocate(
                        world, scheduler, rng, sample, cfm, blocked_since, experience, trace, cfm_open_limit
                    )
                    for k, value in stats.items():
                        totals[k] += value
                if not np.array_equal(selected, before):
                    world.set_assignments(selected)
            if (not np.array_equal(state_before, world.state)
                    or not np.array_equal(target_state_before, world.target_pos)
                    or float(world.time) != time_before):
                raise RuntimeError("A scheduling decision changed physical state or time")
            elapsed = float(world.time) - previous_event_time
            physics_delta = int(world.physics_steps) - previous_event_physics_steps
            if trace:
                events.append({
                    "time": float(world.time), "triggers": triggers.copy(),
                    "elapsed_since_event_s": elapsed, "physics_steps_since_event": physics_delta,
                    "cfm_mode": "causal_homogeneous" if cfm else "feasibility_only",
                    "cfm_open_limit": cfm_open_limit,
                    "newly_confirmed": newly_confirmed.tolist(), "released": released.tolist(),
                    "assignments_previous_step": previous_assignments.tolist(),
                    "assignments_before": before.tolist(), "assignments_after": world.assignments.tolist(),
                    "state_before": state_before.tolist(), "state_after": world.state.tolist(),
                    "actions": actions, "blocked_since": {str(i): t for i, t in blocked_since.items()},
                })
            previous_event_time = float(world.time)
            previous_event_physics_steps = int(world.physics_steps)
        if trace:
            trajectory["time"].append(float(world.time))
            trajectory["state"].append(world.state.tolist())
            trajectory["target_pos"].append(world.target_pos.tolist())
            trajectory["assignments"].append(world.assignments.tolist())
            trajectory["hold"].append(world.hold.tolist())
            trajectory["gaps"].append(world.gaps.tolist())
            trajectory["valid_counts"].append(world.valid_counts.tolist())
            trajectory["confirmed"].append(world.confirmed.tolist())
        if world.done:
            break
        previous_assignments = world.assignments.copy()
        previous_confirmed = world.confirmed.copy()
        old_time = world.time
        world.step(lower.act(world.observation(), explore=False), max_dt=next_check - old_time)
        steps += 1
        if world.time < old_time or (world.time == old_time and not world.done):
            raise RuntimeError("Physical integrator returned without advancing the clock")
        triggers = []
        if np.any(world.confirmed & ~previous_confirmed):
            triggers.append("confirmation")
        if world.time + 1e-8 >= next_check:
            triggers.append("periodic")
            while next_check <= world.time + 1e-8:
                next_check += period
        if world.done:
            triggers.append(world.reason)
    return {
        "reason": world.reason, "time": float(world.time),
        "makespan": float(world.time) if world.reason == "success" else None,
        "completed": int(np.sum(world.confirmed)),
        "completion_times": [float(t) if np.isfinite(t) else None for t in world.completion_times],
        "steps": steps, "physics_steps": int(world.physics_steps),
        "min_usv_distance": float(world.min_usv_distance),
        "min_target_distance": float(world.min_target_distance),
        "event_count": event_count, "cfm_stats": totals,
        "events": events, "trajectory": trajectory,
    }
