"""Chapter 4 role/weight checks on three additional development geometries.

These paired eight-second futures test larger teams. They are not full-batch
outcomes, training examples, or a continuous optimization performance claim.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control.matching import top_k_matchings
from control.rollout import RolloutCost, _components
from control.trained_course import TrainedCourseController
from data.acquisition import active_external_snapshot
from data.collecting import save_snapshot
from data.records import (atomic_json, canonical_json, decode_snapshot, file_sha256,
                          implementation_fingerprint, snapshot_hash)
from env.thesis import generate_batch
from env.world import COURSE_FRAME, World
from scheduling.base import ScheduleDecision
from scheduling.execution import FleetExecutionController, ensure_fleet_execution_controller
from scripts.collect_ch4_rollout_data import configuration_diagnostics
from scripts.enumerate_thesis_configs import _check_course

CASES = ((4, 401), (5, 402), (6, 403))
SETTINGS = dict(role_frame=COURSE_FRAME, integrator="midpoint", dt_sim=.05,
                dt_control=.2, safety_enabled=True)
HORIZON = 8.


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prepare(m, index):
    """Offset member ids so indexing a member-order vector by physical id fails."""
    if (m, index) not in CASES:
        raise ValueError("Only declared dev geometries can enter the check")
    scene = generate_batch(m + 4, 2, index, split="dev", deadline=210.)
    scene["config"].update(SETTINGS)
    world = World(scene)
    world.apply_decision(ScheduleDecision(new_coalitions=[
        dict(target_id=0, members=list(range(1, m + 1))),
        dict(target_id=1, members=[0, m + 1, m + 2])]))
    ramp = np.linspace(0., 1., m).tolist()
    vectors = [[.5] * m, ramp, ramp[::-1]]
    candidates = [dict(pi=c["pi"], lambdas=v, source=c["source"])
                  for c in top_k_matchings(world, k=3) for v in vectors]
    return world, candidates


def expected_map(world, pi, lambdas):
    members = world._crews[0].tolist()
    inverse = [pi.index(i) for i in range(len(members))]
    return dict(target_id=0, role_frame=COURSE_FRAME, member_ids=members, pi=pi,
                role_to_member_index=inverse, role_to_member_id=[members[i] for i in inverse],
                lambdas_member=lambdas, lambdas_role=[lambdas[i] for i in inverse])


def frame(world):
    return dict(time=world.time, state=world.state.copy(), targets=world.target_pos.copy(),
                assignments=world.assignments.copy(), hold=world.hold.copy(),
                raw=world.last_raw_action.copy(), applied=world.last_action.copy(),
                interventions=world.safety_filter.interventions)


def measure(world, policy, state, identity, candidate, horizon):
    pi, lambdas = candidate["pi"], candidate["lambdas"]
    expected = expected_map(world, pi, lambdas)
    fixed = dict(expected, reference_heading=world.reference_heading(0))
    frames, external, standby = [], [], []

    class Observer(FleetExecutionController):
        def act(self, source):
            _check_course(source, 0, fixed)
            require(self.save_state() == dict(frozen_configuration=False, frozen_targets=[0]),
                    "Expected only the focal team frozen")
            details = super().action_details(source)
            if not source.confirmed[0]:
                ids = source._crews[0]
                require(details["role_maps"][0] == expected, "Role mapping drift")
                theta = np.asarray(lambdas)[:, None]
                mixed = (1.-theta)*details["boids"][ids] + theta*details["decision"][ids]
                require(np.array_equal(details["action"][ids], mixed), "Member weight misapplied")
            others = source._crews[1]
            if len(others):
                require(source.coalition_configs[1].get("lambdas") is None,
                        "Focal override leaked to the external team")
                external.append(details["theta"][others, 0].tolist())
            else:
                external.append(None)
            idle = (source.assignments < 0) & (source.status == "IDLE")
            require(np.array_equal(details["idle_override"], idle) and idle[-1], "Lost standby execution")
            standby.append(details["action"][-1].tolist())
            return details["action"]

    class TraceWorld(World):
        def step(self, action, max_dt=None):
            reward = super().step(action, max_dt=max_dt)
            frames.append(frame(self))
            return reward

    # Instrumentation stays outside saved world/controller state. Construct
    # one independent world from the caller and require restoration even of RNG.
    observed = TraceWorld(world.scene)
    observed.restore_state(state)
    controller = Observer(policy)
    before = controller.save_state()
    result = RolloutCost(observed, controller).rollout_cost(state, pi, lambdas, horizon)
    require(snapshot_hash(observed.save_state()) == identity == snapshot_hash(state)
            and before == controller.save_state(), "Rollout leaked state")
    require(result["role_mapping"] == expected, "Incorrect recorded member-to-role permutation")
    require(len(frames) == len(external) == len(standby) == result["policy_steps"], "Lost control frame")
    changes = sum(a != b for a, b in zip(external, external[1:]) if a is not None and b is not None)
    return dict(**result, source=candidate["source"], trajectory_sha256=sha256(canonical_json(frames)).hexdigest(),
                external_steps=sum(v is not None for v in external), external_theta_changes=changes,
                external_theta_sha256=sha256(canonical_json(external)).hexdigest(),
                standby_steps=len(standby), standby_sha256=sha256(canonical_json(standby)).hexdigest(),
                state_hash_before=identity, state_hash_after=snapshot_hash(observed.save_state()))


def replay(snapshot, selected, checkpoint):
    """Execute through the uninstrumented fleet, outside RolloutCost's loop."""
    saved = json.loads(snapshot.read_text(encoding="utf-8"))
    world = World(saved["scene"])
    world.restore_state(decode_snapshot(saved["snapshot"]))
    require(snapshot_hash(world.save_state()) == selected["state_hash_before"], "Saved snapshot drift")
    fleet = ensure_fleet_execution_controller(TrainedCourseController(checkpoint))
    world.set_coalition_config(selected["pi"], selected["lambdas"])
    weights = RolloutCost(world, fleet).weights
    integral = dict.fromkeys(weights, 0.)
    start, horizon = world.time, selected["horizon_H"]
    stop = min(start + horizon, world.horizon)
    frames = []
    with fleet.frozen_configuration(target_id=0):
        while not world.done and world.time < stop - 1e-10:
            now, values = world.time, _components(world, 0)
            world.step(fleet.act(world), max_dt=stop-now)
            frames.append(frame(world))
            for key in weights:
                integral[key] += (world.time-now)*values[key]
    final = _components(world, 0)
    penalty = 1000. if world.reason.endswith("collision") else 100. if world.reason == "timeout" else 0.
    cost = sum(weights[k]*(integral[k]/horizon + .25*final[k]) for k in weights) + penalty
    require(sha256(canonical_json(frames)).hexdigest() == selected["trajectory_sha256"]
            and world.reason == selected["reason"] and cost == selected["J"],
            "Physical replay did not reproduce the selected candidate")
    return frames


def run(checkpoint, out):
    policy = TrainedCourseController(checkpoint)
    out.mkdir(parents=True, exist_ok=False)
    plan = dict(formal=False, split="dev", settings=SETTINGS, horizon_H_s=HORIZON,
                checkpoint=file_sha256(checkpoint), policy=policy.version,
                execution=ensure_fleet_execution_controller(policy).execution_policy,
                cases=CASES, selection="min J among unpenalized feasible, otherwise inspect lowest J failure",
                sources=implementation_fingerprint(ROOT), script_sha256=file_sha256(__file__))
    atomic_json(out/"plan.json", plan)
    fingerprint = file_sha256(out/"plan.json")
    summaries, all_rows = [], []
    for m, index in CASES:
        world, candidates = prepare(m, index)
        state = world.save_state()
        identity = snapshot_hash(state)
        folder = out/f"crew-{m}"
        snapshot = folder/"snapshot.json"
        save_snapshot(snapshot, world.scene, state, world.global_state())
        atomic_json(folder/"candidates.json", dict(state_hash=identity, candidates=candidates))
        rows = [measure(world, policy, state, identity, c, HORIZON) for c in candidates]
        for c, row in zip(reversed(candidates), reversed(rows), strict=True):
            repeat = measure(world, policy, state, identity, c, HORIZON)
            require(canonical_json(row) == canonical_json(repeat), "Reverse-order replay drift")
        good = [r for r in rows if r["penalty"] == 0. and r["feasible"]]
        selected = min(good or rows, key=lambda row: (row["J"], row["pi"], row["lambdas"]))
        frames = replay(snapshot, selected, checkpoint)
        atomic_json(folder/"replay.json", frames)
        for row in rows:
            row.update(run_fingerprint=fingerprint, horizon_H_s=HORIZON, baseline=policy.version)
        atomic_json(folder/"futures.json", rows)
        all_rows.extend(rows)
        summary = dict(m=m, scene=world.scene["id"], state_hash=identity, snapshot_sha256=file_sha256(snapshot),
                       external=active_external_snapshot(world, 0), repeat_exact=len(rows),
                       candidates=len(rows), unpenalized=len(good), selected_feasible=bool(good),
                       selected=selected["role_mapping"], J=selected["J"], reason=selected["reason"],
                       replay_sha256=file_sha256(folder/"replay.json"), futures_sha256=file_sha256(folder/"futures.json"),
                       external_steps=sum(r["external_steps"] for r in rows),
                       external_theta_changes=sum(r["external_theta_changes"] for r in rows),
                       standby_steps=sum(r["standby_steps"] for r in rows))
        require(summary["replay_sha256"] == selected["trajectory_sha256"], "Replay artifact drift")
        summaries.append(summary)
        print("Verified", world.scene["id"], len(rows), "candidates,", len(good), "unpenalized", flush=True)
    report = dict(plan_sha256=fingerprint, cases=summaries, contrasts=configuration_diagnostics(all_rows))
    atomic_json(out/"summary.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.checkpoint, args.out)
