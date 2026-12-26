"""Enumerate all second crews at true release in the six controlled relay probes.

Only dev fixtures from validate_relay are used. The small, symmetric, two-target
geometry is separate from the train/dev benchmark, calibration and formal tests.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control.controller import FusionController
from data.records import (atomic_json, canonical_json, decode_snapshot, encode_snapshot,
                          file_sha256, implementation_fingerprint, snapshot_hash)
from env.world import World
from scheduling import run_mission
from scheduling.execution import ensure_fleet_execution_controller
from scheduling.thesis_scheduler import ThesisScheduler
from scripts import collect_thesis_events as probe
from scripts import validate_relay as relay
from scripts.diagnose_thesis import weights, WEIGHTS

CASES = tuple(product((3, 4, 5), (.7, 1.3)))
SCOPE = "controlled-relay-followup-dev-v1"


def crews(n):
    return [list(c) for size in range(3, n + 1) for c in combinations(range(n), size)]


def actor(assets):
    return ensure_fleet_execution_controller(
        FusionController(weights(assets, 41), baseline="ARBoids", seed=41))


def capture_release(args):
    n, speed, assets, out = args
    if (n, speed) not in CASES:
        raise ValueError("Outside the controlled relay design")
    scene = relay.relay(n, speed)
    world, controller = World(scene), actor(assets)
    key = scene["id"]
    source = dict(scope=SCOPE, source_group=key, split="dev", diagnostic_only=True,
                  calibration_eligible=False, formal_evaluation=False, n=n, speed=speed,
                  execution_policy=controller.execution_policy, checkpoint_sha256=WEIGHTS[41],
                  scene_sha256=sha256(canonical_json(scene)).hexdigest(), candidates=crews(n))

    def on_event(event):
        if event["kind"] != "usvs_released" or world.done:
            return
        if ("state_id" in source or world.confirmed.tolist() != [True, False]
                or sorted(event["members"]) != list(range(n)) or any(world.assignments != -1)
                or any(world.status != "IDLE") or any(world.release_time != world.time)):
            raise AssertionError("Expected one synchronous release before the second task")
        snapshot = dict(world=world.save_state(), controller=controller.save_state())
        source.update(state_id=snapshot_hash(snapshot), time_s=world.time,
                      snapshot=encode_snapshot(snapshot))

    mission = run_mission(world, controller, ThesisScheduler(epsilon=.01, seed=41, draws=3),
                          event_callback=on_event)
    if mission.constraint_violations or not world.done:
        raise AssertionError("Invalid source trajectory")
    source.update(reference_stop_s=world.time, reference_reason=world.reason,
                  reference_dispatches=world.dispatch_log, available="state_id" in source)
    if not source["available"]:
        source["unavailable"] = dict(reason=world.reason, time_s=world.time)
    atomic_json(out / "sources" / (key + ".json"), source)
    return {k: v for k, v in source.items() if k != "snapshot"}


def follow(args):
    key, members, assets, out = args
    source = json.loads((out / "sources" / (key + ".json")).read_bytes())
    if source["scope"] != SCOPE or not source["available"] or members not in source["candidates"]:
        raise ValueError("Unregistered continuation")
    world = World(relay.relay(source["n"], source["speed"]))
    controller = actor(assets)
    snap = decode_snapshot(source["snapshot"])
    world.restore_state(snap["world"])
    controller.restore_state(snap["controller"])
    if snapshot_hash(dict(world=world.save_state(), controller=controller.save_state())) != source["state_id"]:
        raise AssertionError("Physical/control snapshot changed")
    row = probe.follow_candidate(world, controller, 1, "all_feasible", members)
    row.update(scope=SCOPE, source_group=key, state_id=source["state_id"])
    return row


def reconcile(source, rows):
    expected = crews(source["n"])
    if expected != source["candidates"]:
        raise ValueError("Incomplete planned crew list")
    if not source["available"]:
        if rows or "unavailable" not in source:
            raise ValueError("Invalid unavailable opportunity")
        return dict(reached=False, planned=len(expected), unavailable=source["unavailable"])
    if [r["members"] for r in rows] != expected:
        raise ValueError("Incomplete or duplicate continuation")
    for r in rows:
        if (r["scope"] != SCOPE or r["source_group"] != source["source_group"]
                or r["state_id"] != source["state_id"] or r["time_s"] != source["time_s"]
                or r["just_released"] != r["members"] or r["target_id"] != 1
                or (r["safe_confirmation"] is None) != r["censored"]
                or (r["conditional_time_s"] is not None) != (r["safe_confirmation"] is True)):
            raise ValueError("Invalid relay state or outcome")
    # Replaying the exact reference crew must reproduce its terminal status and time.
    reference = source["reference_dispatches"]
    if (len(reference) != 2 or reference[1]["target_id"] != 1
            or reference[1]["time"] != source["time_s"]):
        raise ValueError("Expected immediate second assignment without later reinforcements")
    same = next(r for r in rows if r["members"] == sorted(reference[1]["members"]))
    if (same["stop_s"] != source["reference_stop_s"]
            or same["safe_confirmation"] != (source["reference_reason"] == "safe_success")):
        raise ValueError("Reference continuation did not reproduce")
    observed = {r["safe_confirmation"] for r in rows}
    return dict(reached=True, time_s=source["time_s"], planned=len(expected),
                outcomes=dict(Counter(r["observation"] for r in rows)),
                both_outcomes={True, False}.issubset(observed),
                same_size_both=any({True, False}.issubset(
                    {r["safe_confirmation"] for r in rows if len(r["members"]) == m})
                    for m in range(3, source["n"]+1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Expected positive workers")
    out = args.out
    weights(args.assets, 41)
    out.mkdir(parents=True, exist_ok=False)
    scripts = {Path(p).name: file_sha256(p) for p in (__file__, relay.__file__, probe.__file__)}
    atomic_json(out/"plan.json", dict(scope=SCOPE, cases=CASES, scripts=scripts,
                checkpoint_sha256=WEIGHTS[41], formal_evaluation=False, calibration_eligible=False,
                implementation=implementation_fingerprint(ROOT),
                design="all subsets with >=3 members after synchronous release; retain non-reached cases"))
    from evaluate_foundation import _worker_init
    with ProcessPoolExecutor(args.workers, initializer=_worker_init) as pool:
        sources = list(pool.map(capture_release, [(n, v, args.assets, out) for n, v in CASES]))
        jobs = [(s["source_group"], m, args.assets, out)
                for s in sources if s["available"] for m in s["candidates"]]
        rows = list(pool.map(follow, jobs))
    cases = {}
    for s in sources:
        key = s["source_group"]
        group = [r for r in rows if r["source_group"] == key]
        cases[key] = reconcile(s, group)
        cases[key]["source_sha256"] = file_sha256(out/"sources"/(key+".json"))
    with (out/"rows.jsonl").open("xb") as stream:
        for row in rows:
            stream.write(canonical_json(row))
    summary = dict(scope=SCOPE, diagnostic_only=True, formal_evaluation=False, calibration_eligible=False,
                   source_groups=len(cases), reached=sum(s["available"] for s in sources),
                   planned=sum(len(s["candidates"]) for s in sources), rows=len(rows),
                   outcomes=dict(Counter(r["observation"] for r in rows)), cases=cases,
                   plan_sha256=file_sha256(out/"plan.json"), rows_sha256=file_sha256(out/"rows.jsonl"))
    atomic_json(out/"summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
