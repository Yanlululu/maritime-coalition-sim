"""Development-only Chapter 5 paired trials in physical multi-target batches.

A deterministic probe reserves one triple from Fixed3Parallel's initial plan.
The last task waits for that triple plus the first task's original members.
No new jobs are dispatched during a candidate's follow-up. Other active crews
continue under the same controller; released and standby boats remain physical.
This estimates fixed-crew outcomes under that continuation, not batch success,
unconditional field probabilities or formal training/calibration evidence.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.records import (atomic_json, encode_snapshot, file_sha256,
                          implementation_fingerprint, snapshot_hash)
from data.thesis_protocol import BATCH, task_followup, with_batch_deadline
from env.scenarios import (DEV_SEED_START, TRAIN_SEED_START, benchmark_scenes, canonical_bytes)
from env.world import World
from scheduling import Fixed3Parallel
from scheduling.execution import ensure_fleet_execution_controller
from scripts.collect_ch5_efficacy_data import _decision, observation_features
from scripts.diagnose_thesis import WEIGHTS, weights

EVENTS = ("start", "periodic", "first_hold", "full_crew_ready")
SPLITS = {"train": TRAIN_SEED_START, "dev": DEV_SEED_START}


def candidates(world, target, *, promised=()):
    """Vary composition at equal cardinality as well as crew size."""
    active = len(world._crews[target])
    idle = np.flatnonzero(world.assignments < 0)
    rank = idle[np.argsort(np.linalg.norm(world.state[idle, :2] - world.target_pos[target], axis=1),
                           kind="stable")].tolist()
    if promised:
        if active or not set(promised).issubset(rank):
            raise ValueError("Cannot start before every promised member is free")
        # The original complete crew remains an explicit candidate even if
        # other boats have since become free and rank ahead of these members.
        yield "waited_full_crew", sorted(promised)
    if active:
        yield "maintain", []
    minimum = 1 if active else 3
    maximum = min(6 - active, len(rank))
    if maximum < minimum:
        return
    for n in range(minimum, maximum + 1):
        chosen = sorted(rank[:n])
        if not promised or chosen != sorted(promised):
            yield "nearest", chosen
        if n == minimum and len(rank) > n:
            yield "replace_last_with_farthest", sorted(rank[:n-1] + rank[-1:])


def follow_candidate(world, controller, target, name, additions):
    """Run one fixed-membership continuation on a private physical branch."""
    before = world._crews[target].tolist()
    start, steps = world.time, world.physics_steps
    if additions:
        world.apply_decision(_decision(world, target, additions, reinforcement=bool(before)))
    if (world.time, world.physics_steps) != (start, steps):
        raise AssertionError("Dispatch changed the physical clock")
    crew = world._crews[target].tolist()
    if crew != sorted(before + additions) or not 3 <= len(crew) <= 6:
        raise AssertionError("Invalid candidate crew")
    members, task = observation_features(world, target)
    if task["remaining_deadline_s"] != task["remaining_episode_s"]:
        raise AssertionError("Budget mismatch")
    outside = np.flatnonzero((world.assignments >= 0) & (world.assignments != target))
    distance = None
    if len(outside):
        distance = float(np.linalg.norm(world.state[crew, None, :2] - world.state[outside, :2], axis=2).min())
    released = [i for i in crew if world.release_time[i] == start]
    inputs = dict(member_features=members, task_features=task,
                  external_active=outside.tolist(), min_external_distance_m=distance,
                  member_states=world.state[crew].tolist(), just_released=released)
    while not world.confirmed[target] and not world.done:
        world.step(controller.act(world))
        if not world.confirmed[target] and world._crews[target].tolist() != crew:
            raise AssertionError("Candidate membership changed during follow-up")
    completion = float(world.completion_times[target]) if world.confirmed[target] else None
    sample = dict(target_id=target, time_s=start, deadline_s=world.horizon)
    outcome = task_followup(sample, world.dispatch_log, completion, world.last_collision,
                            world.assignments, world.time)
    if outcome["observation"] in {"crew_changed", "other_deadline"}:
        raise AssertionError("Unexpected intervention or truncated simulation")
    return dict(**sample, **inputs, **outcome, candidate=name, members=crew,
                members_before=before, dispatched=additions,
                action=("start" if not before else "reinforce" if additions else "maintain"),
                steps=world.physics_steps - steps, completion_s=completion,
                stop_s=world.time, collision=world.last_collision,
                terminal_assignments=world.assignments.tolist())


def paired_event(world, controller, event, target, promised=()):
    """Snapshot once. Restore controller state even if an individual trial fails."""
    if world.done or world.confirmed[target]:
        raise ValueError("Cannot sample a terminal state")
    physical = world.save_state()
    control = deepcopy(controller.save_state())
    snapshot = dict(world=physical, controller=control)
    identity = snapshot_hash(snapshot)
    rows = []
    try:
        for name, additions in candidates(world, target, promised=promised):
            controller.restore_state(deepcopy(control))
            trial = world.clone()
            if snapshot_hash(dict(world=trial.save_state(), controller=controller.save_state())) != identity:
                raise AssertionError("Candidate did not start from the common snapshot")
            rows.append(follow_candidate(trial, controller, target, name, additions))
    finally:
        controller.restore_state(deepcopy(control))
    if snapshot_hash(dict(world=world.save_state(), controller=controller.save_state())) != identity:
        raise AssertionError("Paired trials changed the source trajectory")
    if len(rows) < 2 or len({tuple(r["members"]) for r in rows}) != len(rows):
        raise AssertionError("Expected distinct feasible candidates")
    return dict(event=event, time_s=world.time, target_id=target, state_id=identity,
                snapshot=encode_snapshot(snapshot), rows=rows)


def collect_scene(source, controller, *, split, controller_version):
    """Pass a fresh controller with act/save_state/restore_state and a frozen version ID.

    The entire source, all landmark states and all candidates are one split unit.
    """
    size = (source["n_usv"], source["n_targets"])
    if split not in SPLITS or source["split"] != split or size not in ((6, 3), (9, 4)):
        raise ValueError("Expected a matching multi-target train/dev source")
    offset = 40000 if size == (6, 3) else 50000
    if not 0 <= source["seed"] - SPLITS[split] - offset < 100 or not controller_version:
        raise ValueError("Expected split-specific source seed and controller version")
    scene = with_batch_deadline(source)
    world = World(scene)
    controller = ensure_fleet_execution_controller(controller)
    initial = Fixed3Parallel().schedule(world.global_state()).new_coalitions
    primary, reserve = initial[0], initial[-1]
    focal, waiting = primary["target_id"], reserve["target_id"]
    promised = sorted(primary["members"] + reserve["members"])
    if len(set(promised)) != 6:
        raise AssertionError("The waiting plan needs two disjoint triples")
    for other in initial[1:-1]:
        world.apply_decision(_decision(world, other["target_id"], other["members"], False))
    events = {"start": paired_event(world, controller, "start", focal)}
    plan = _decision(world, focal, primary["members"], False)
    # _decision supplies advisory plans for all pending tasks in ID order.
    # This probe specifically waits for this crew first, before any other use.
    plan.pending_order.remove(waiting)
    plan.pending_order.insert(0, waiting)
    plan.pending_coalitions[waiting] = promised
    world.apply_decision(plan)
    if not (all(world.assignments[i] == focal for i in primary["members"])
            and all(world.assignments[i] == -1 for i in reserve["members"])):
        raise AssertionError("The waiting plan failed to inherit occupied members")
    # Only World.step advances time. No deadline rewrite, rewind or substitution
    # of a nominal release prediction for an actual confirmation.
    while not world.done:
        world.step(controller.act(world))
        if world.done:
            break
        if world.confirmed[focal]:
            if not all(world.release_time[i] == world.time for i in primary["members"]):
                raise AssertionError("Crew was not released synchronously")
            events["full_crew_ready"] = paired_event(world, controller, "full_crew_ready", waiting, promised)
            break
        if "periodic" not in events and world.time >= world.config["scheduling_period"] - 1e-9:
            events["periodic"] = paired_event(world, controller, "periodic", focal)
        if "first_hold" not in events and world.hold[focal] > 0:
            events["first_hold"] = paired_event(world, controller, "first_hold", focal)
    stop = world.reason if world.done else "focal_released"
    unavailable = [dict(event=e, reason=stop, time_s=world.time) for e in EVENTS if e not in events]
    return dict(schema="thesis-event-probe-v1", split=split, protocol=BATCH,
                source_id=source["id"], scene_seed=source["seed"],
                source_group=sha256(canonical_bytes(source)).hexdigest(),
                derived_sha256=sha256(canonical_bytes(scene)).hexdigest(),
                controller_version=controller_version, execution_policy=controller.execution_policy,
                formal_evaluation=False, calibration_eligible=False, horizon_s=world.horizon,
                initial_plan=plan.to_dict(), waiting_target=waiting, promised=promised,
                source_stop=stop, source_time_s=world.time, source_collision=world.last_collision,
                events=list(events.values()), unavailable=unavailable)


def summarize(batches):
    if not batches or len({b["source_group"] for b in batches}) != len(batches):
        raise ValueError("Empty or duplicate source groups")
    if len({(b["split"], b["controller_version"]) for b in batches}) != 1:
        raise ValueError("Do not pool data splits or controller versions")
    for b in batches:
        if b["initial_plan"]["pending_order"][0] != b["waiting_target"]:
            raise ValueError("Waiting task must precede subsequent crew use")
        if Counter(e["event"] for e in b["events"] + b["unavailable"]) != Counter(EVENTS):
            raise ValueError("Missing or duplicate event attempt")
    events = [e for b in batches for e in b["events"]]
    rows = [row for e in events for row in e["rows"]]
    if any((r["safe_confirmation"] is None) != r["censored"] or
           (r["conditional_time_s"] is not None) != (r["safe_confirmation"] is True) for r in rows):
        raise ValueError("Invalid censoring or conditional time")
    return dict(split=batches[0]["split"], controller_version=batches[0]["controller_version"],
                formal_evaluation=False, calibration_eligible=False,
                source_groups=len(batches), distinct_states=len({e["state_id"] for e in events}),
                attempts=len(EVENTS)*len(batches), reached=dict(Counter(e["event"] for e in events)),
                unavailable=dict(Counter(e["event"] for b in batches for e in b["unavailable"])),
                candidate_rows=len(rows), actions=dict(Counter(r["action"] for r in rows)),
                crew_sizes=dict(Counter(len(r["members"]) for r in rows)),
                outcomes=dict(Counter(r["observation"] for r in rows)),
                non_nearest=sum(r["candidate"] == "replace_last_with_farthest" for r in rows),
                active_neighbors=sum(bool(r["external_active"]) for r in rows),
                within_40m=sum(r["min_external_distance_m"] is not None and
                               r["min_external_distance_m"] <= 40 for r in rows),
                includes_just_released=sum(bool(r["just_released"]) for r in rows),
                waited_full_crew=sum(r["candidate"] == "waited_full_crew" for r in rows))


def job(args):
    from control.controller import FusionController
    source, seed, assets, out = args
    actor = FusionController(weights(assets, seed), baseline="ARBoids", seed=seed)
    batch = collect_scene(source, actor, split=source["split"],
                          controller_version=f"attempt003-raw-700k-{seed}-{WEIGHTS[seed]}")
    path = out / "sources" / (source["id"] + ".json")
    atomic_json(path, batch)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--split", choices=tuple(SPLITS), required=True)
    p.add_argument("--seed", type=int, choices=tuple(WEIGHTS), default=41)
    p.add_argument("--per-scale", type=int, default=2)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    if not 1 <= args.per_scale <= 100 or args.workers < 1:
        p.error("Expected 1..100 cases per scale and positive workers")
    weights(args.assets, args.seed)
    root = ROOT / "data/benchmarks_v12" / args.split
    sources = [s for scale in ("6_3", "9_4")
               for _, s in list(benchmark_scenes(root, [scale]))[:args.per_scale]]
    args.out.mkdir(parents=True, exist_ok=False)
    atomic_json(args.out / "plan.json", dict(
        split=args.split, groups=[s["id"] for s in sources], events=EVENTS, seed=args.seed,
        checkpoint_sha256=WEIGHTS[args.seed], script_sha256=file_sha256(__file__),
        implementation=implementation_fingerprint(ROOT), protocol=BATCH,
        formal_evaluation=False, calibration_eligible=False, sampling="first N per group, reserve one triple"))
    from evaluate_foundation import _worker_init
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as pool:
        paths = list(pool.map(job, [(s, args.seed, args.assets, args.out) for s in sources]))
    batches = [json.loads(path.read_bytes()) for path in paths]
    if [b["source_group"] for b in batches] != [sha256(canonical_bytes(s)).hexdigest() for s in sources]:
        raise ValueError("Unmatched source groups")
    summary = summarize(batches)
    summary["source_files"] = {path.name: file_sha256(path) for path in paths}
    summary["plan_sha256"] = file_sha256(args.out / "plan.json")
    atomic_json(args.out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
