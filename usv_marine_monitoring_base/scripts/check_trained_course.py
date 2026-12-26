"""Paired development runs for the imitation and final course SAC actors.

These are the existing joint-deadline development cases. They are neither a
selection set nor a substitute for held-out physical tests. A second rollout
on the first case must agree with the training collector in deterministic mode.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control.controller import FusionController
from control.sac import LowerPolicy, pack_observation
from control.trained_course import CONTRACT, TrainedCourseController, mask_teacher
from data.records import atomic_json, atomic_npz, file_sha256
from env.scenarios import canonical_bytes
from env.thesis import generate_batch
from env.world import COURSE_FRAME, World
from scheduling.dispatch_baseline import DispatchBaseline
from scheduling.engine import mission_boundaries
from scheduling.execution import FleetExecutionController
from scripts.train_course import actor_hash, collect


class _ImitationComparison(TrainedCourseController):
    """Warmup reference only. Never used by the trained actor loader."""
    version = "course-imitation-only-v1"

    def __init__(self, path):
        FusionController.__init__(self, baseline="Boids")
        self.actor = mask_teacher(LowerPolicy(policy_mode="fusion"))
        self.actor.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.actor.eval()
        self.weight = None
        self.baseline = "CourseImitation"


def run(scene, controller, out, *, repeat):
    if scene["split"] != "dev":
        raise ValueError("Use development scenes only")
    world = World(scene, config=dict(role_frame=COURSE_FRAME, integrator="midpoint"))
    executor = FleetExecutionController(controller)
    driver = mission_boundaries(world, DispatchBaseline(seed=41))
    boundary = next(driver)
    trace = sha256()
    arrays = {key:[] for key in ("time", "state", "target_pos", "hold", "assignments", "reward",
                                 "decision", "theta", "rule", "raw", "applied", "thrust")}
    while not boundary.done:
        for key in ("time", "state", "target_pos", "hold", "assignments"):
            arrays[key].append(np.copy(getattr(world, key)))
        d = executor.action_details(world)
        if not np.array_equal(d["idle_override"], world.assignments < 0):
            raise AssertionError("Standby override differs from physical assignments")
        command = d["action"]
        boundary = driver.send(command)
        for k, v in dict(reward=boundary.reward, decision=d["decision"], theta=d["theta"],
                         rule=d["boids"], raw=command, applied=world.last_action,
                         thrust=world.last_thrust).items():
            arrays[k].append(np.copy(v))
        if repeat:
            joint = np.column_stack((d["decision"],d["theta"])).astype(np.float32)
            for arr in (arrays["assignments"][-1], pack_observation(d["observation"]),
                        joint, d["boids"], command, world.last_action, boundary.reward,
                        world.state, world.target_pos, world.confirmed):
                trace.update(arr.tobytes())
    if not boundary.world_done or boundary.result.constraint_violations:
        raise AssertionError("Incomplete development rollout")
    if repeat:
        other = collect(scene, controller.actor, deterministic=True)
        if trace.hexdigest() != other["rollout_sha256"]:
            raise AssertionError("Collector and deployment disagree")
    x = {k:np.stack(v) for k,v in arrays.items()}
    active = x["assignments"] >= 0
    merged = (1.-x["theta"])*x["rule"] + x["theta"]*x["decision"]
    if not np.array_equal(merged[active], x["raw"][active]):
        raise AssertionError("Active SAC fusion mismatch")
    target = out / (str(scene["seed"])+".npz")
    atomic_npz(target, **x)
    weight = x["theta"][active]
    command_error = np.abs(x["applied"]-x["raw"])
    return dict(scene=scene["id"], seed=scene["seed"], verified_collector_replay=repeat,
                raw_sha256=file_sha256(target), controls=world.control_steps, active=int(active.sum()),
                idle=int((~active).sum()), terminal=world.reason, elapsed_s=world.time,
                targets=world.n_targets, confirmed=int(world.confirmed.sum()),
                mean_active_reward=float(x["reward"][active].mean()),
                activated_safety=int((command_error>1e-8).any(axis=2).sum()),
                min_distance=world.minimum_separation, resets=world.hold_resets.tolist(),
                release_s=boundary.result.completion_times, dispatches=world.dispatch_log,
                collision=world.last_collision, mean_weight=float(weight.mean()),
                min_weight=float(weight.min()), max_weight=float(weight.max()),
                applied_rule_mae=float(np.abs(x["applied"]-x["rule"])[active].mean()),
                decision_rule_mae=float(np.abs(x["decision"]-x["rule"])[active].mean()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training", type=Path, required=True)
    p.add_argument("--stage", choices=["imitation","sac"], required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    config = json.loads((a.training/"plan.json").read_bytes())
    if config["contract"] != CONTRACT:
        raise ValueError("Training contract mismatch")
    if a.stage == "sac":
        model = a.training/"actor.pt"
        trained = json.loads((a.training/"summary.json").read_bytes())
        controller = TrainedCourseController(model)
        if trained["checkpoint_sha256"] != file_sha256(model) or trained["final_actor"] != actor_hash(controller.actor):
            raise ValueError("Model digest mismatch")
    else:
        model = a.training/"imitation.pt"
        controller = _ImitationComparison(model)
    cases = [generate_batch(n, m, i+offset, split="dev", deadline=210.)
             for n,m,offset in ((6,3,0), (9,4,100)) for i in range(4)]
    a.out.mkdir(parents=True, exist_ok=False)
    atomic_json(a.out/"plan.json", dict(controller=controller.version, stage=a.stage,
                train_plan=file_sha256(a.training/"plan.json"), actor=actor_hash(controller.actor),
                checkpoint_sha256=file_sha256(model), scheduler="DispatchBaseline",
                script_sha256=file_sha256(__file__), scheduler_seed=41,
                integrator="midpoint", scene_digests={s["id"]:sha256(canonical_bytes(s)).hexdigest() for s in cases},
                selection=False, formal_evaluation=False))
    rows = []
    for i, scene in enumerate(cases):
        row = run(scene, controller, a.out, repeat=(i==0))
        print(row["scene"], row["terminal"], row["elapsed_s"], row["mean_weight"], flush=True)
        rows.append(row)
    atomic_json(a.out/"summary.json", dict(plan_sha256=file_sha256(a.out/"plan.json"),
                outcomes=Counter(x["terminal"] for x in rows), confirmed=sum(x["confirmed"] for x in rows),
                targets=sum(x["targets"] for x in rows), cases=rows))


if __name__ == "__main__":
    main()
