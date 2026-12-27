"""Finite, event-triggered configurations for a simulated three-boat crew.

Create one instance per mission. Call update after dispatch and before the
fleet command. Rollouts use the underlying feedback controller, never this
outer selector. They advance the simulated environment, including unobserved
target dynamics, so this baseline requires a simulator. It does not read any
saved future labels or predict the outcome of later dispatches.
"""
from copy import deepcopy

import numpy as np

from control.matching import hungarian_assignment
from control.rollout import RolloutCost
from data.records import snapshot_hash

REVIEW_AGE = 12.
HORIZON = 8.
REFERENCE = (.5,) * 3


def selection(trials):
    """Only screened, penalty-free options compete. Index zero is incumbent."""
    legal = [i for i, t in enumerate(trials) if t["feasible"] and t["penalty"] == 0.
             and np.isfinite(t["J"])]
    return min(legal, key=lambda i: (trials[i]["J"], i), default=None)


def shortlist(current, original_pi, anchor, grid, scores):
    """The proposal model never gets to remove either feedback comparator."""
    if len(scores) != len(grid) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per static configuration")
    ranks = sorted(range(len(grid)), key=lambda i: (scores[i], grid[i] != anchor, grid[i]))
    best = grid[ranks[0]]
    alternative = next(grid[i] for i in ranks if grid[i][0] != best[0])
    unique = {}
    for label, key in (("current", current), ("adaptive", (original_pi, None)),
                       ("reference", anchor), ("predicted", best), ("different_pi", alternative)):
        unique.setdefault(key, []).append(label)
    return unique


class RollingConfig:
    """Trigger at dispatch, age 12 s, and first interruption, at most once each.

    Simultaneously due crews are served by target ID, at most one per actual
    control step. Co-occurring landmarks for a crew share one decision. A due
    landmark during an uninterrupted hold is consumed without any change.
    Reinforcement changes the crew size and World resets the member mapping.
    """

    def __init__(self, fleet, grid, score_fn):
        self.fleet = fleet
        self.grid = tuple(grid)
        self.score_fn = score_fn
        self.original = {}
        self.seen = set()

    def update(self, world):
        if world.done:
            raise ValueError("Cannot configure a terminal mission")
        for tid, members in enumerate(world._crews):
            if len(members) != 3:
                continue
            cfg = world.coalition_configs[tid]
            age = float(world.time - world.started_at[tid])
            due = ["dispatch"]
            if age >= REVIEW_AGE - 1e-9:
                due.append("age")
            if world.hold_resets[tid] > 0:
                due.append("first_reset")
            due = [key for key in due if (tid, key) not in self.seen]
            if not due:
                continue
            self.original.setdefault(tid, tuple(cfg["pi"]))
            event = dict(time=world.time, age=age, target_id=tid, members=members.tolist(),
                         triggers=due, hold=float(world.hold[tid]), resets=int(world.hold_resets[tid]),
                         active_crews=sum(bool(len(c)) for c in world._crews), changed=False)
            if world.hold[tid] > 0:
                event.update(status="hold_protected", trials=[], selected=None)
            else:
                self._evaluate(world, tid, event)
            self.seen.update((tid, key) for key in due)
            return event
        return None

    def _evaluate(self, world, tid, event):
        cfg = world.coalition_configs[tid]
        incumbent = (tuple(cfg["pi"]), None if cfg["lambdas"] is None else tuple(cfg["lambdas"]))
        anchor = (tuple(hungarian_assignment(world, tid)), REFERENCE)
        snapshot = world.save_state()
        policy = deepcopy(self.fleet.save_state())
        identity = snapshot_hash(snapshot)
        scores = self.score_fn(world, tid, self.grid)
        options = shortlist(incumbent, self.original[tid], anchor, self.grid, scores)
        engine = RolloutCost(world, self.fleet)
        trials = []
        for (pi, values), labels in options.items():
            result = engine.rollout_cost(snapshot, pi, values, HORIZON, tid)
            if snapshot_hash(world.save_state()) != identity or self.fleet.save_state() != policy:
                raise RuntimeError("Counterfactual rollout leaked into the live mission")
            row = {k: result[k] for k in ("pi", "lambdas", "J", "components", "elapsed",
                                          "target_confirmed", "feasible", "reason", "penalty")}
            row.update(labels=labels, predicted=None if values is None else
                       float(scores[self.grid.index((pi, values))]))
            trials.append(row)
        i = selection(trials)
        event.update(snapshot=identity, trials=trials, selected=i, scores=scores,
                     status="none_passed" if i is None else "retained" if i == 0 else "switched")
        if i is not None and i != 0:
            choice = trials[i]
            world.set_coalition_config(choice["pi"], choice["lambdas"], target_id=tid)
            event["changed"] = True
