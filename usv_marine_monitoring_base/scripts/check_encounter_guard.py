"""Paired safety regressions on previously diagnosed development cases.

The original actor is held fixed. Only the first assignments are retained
for the three fitted-scheduler probes. All later dispatches are recomputed
from the actual state with MotionProxy. These are not fitted-scheduler scores.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control.trained_course import TrainedCourseController
from data.records import atomic_json, file_sha256
from env.encounter_guard import EncounterWorld, VERSION
from env.scenarios import canonical_bytes
from env.thesis import generate_batch
from env.world import COURSE_FRAME, World
from evaluate_foundation import _worker_init
from scheduling import run_mission
from scheduling.base import ScheduleDecision
from scheduling.dispatch_baseline import DispatchBaseline, MotionProxy


def cases():
    # Seven previous probes contain the same geometry twice at 8162.
    # Transfer-8148 in guard-v2 used 9/4, while the old source used 6/3.
    for i, n, deadline in ((2065, 9, 85), (2082, 6, 65), (2090, 6, 85),
                           (8148, 9, 120), (8153, 9, 210), (8162, 9, 85)):
        split = "train" if i < 3000 else "dev"
        yield "prior", generate_batch(n, 1+n//3, i, split=split, deadline=deadline), None
    for i, n, deadline, source in ((8147, 9, 65, "held-trained-fit"),
                                  (8120, 9, 120, "held-trained-alns"),
                                  (8148, 6, 120, "held-trained-alns")):
        yield "initial_orders", generate_batch(n, 1+n//3, i, split="dev", deadline=deadline), source
    for k in range(32):
        n = (6, 9)[k//4 % 2]
        budget = (65, 85, 120, 210)[(k//8+k) % 4]
        yield "guard32", generate_batch(n, 1+n//3, 8200+k, split="dev", deadline=budget), None


class FirstDispatch(DispatchBaseline):
    def __init__(self, initial):
        super().__init__(seed=41, estimator=MotionProxy())
        self.initial = initial

    def schedule(self, state):
        if state["time"] == 0. and self.initial is not None:
            return ScheduleDecision.from_dict(self.initial)
        return super().schedule(state)


def trial(scene, actor, world_class, initial):
    w = world_class(scene, dict(role_frame=COURSE_FRAME, integrator="midpoint"))
    result = run_mission(w, actor, FirstDispatch(initial))
    f = w.safety_filter
    return dict(reason=result.reason, elapsed_s=result.time, confirmed=len(result.confirmed),
                completion_times=result.completion_times, collision=w.last_collision,
                min_distance=w.minimum_separation, interventions=f.interventions,
                unresolved=f.infeasible_predictions, controls=f.calls,
                holds_reset=w.hold_resets.tolist(), dispatches=w.dispatch_log)


def load(path):
    return json.loads(path.read_bytes())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    _worker_init()
    folder, dst = args.archive, args.out
    checkpoint = folder/"actor"/"actor.pt"
    actor_hash = file_sha256(checkpoint)
    actor = TrainedCourseController(checkpoint)
    old = folder/"guard-32"
    historical = load(old/"summary.json")
    original = load(old/"plan.json")
    if (original["actor"] != actor_hash or historical["plan_sha256"] != file_sha256(old/"plan.json")
            or original["estimator"] != "MotionProxy" or original["formal"]):
        raise ValueError("Require the historical development actor and MotionProxy panel")
    previous = {r["scene"]: r for r in historical["rows"]}
    plan, prepared = [], []
    for group, scene, source in cases():
        identity = scene["id"]
        seed = scene["seed"]
        initial = None
        record = dict(group=group, scene=identity, source=source)
        if group != "initial_orders":
            if group == "prior":
                label = "transfer" if seed % 10000 in (2065, 8148) else "trained"
                path = folder/"guard-v2"/f"{label}-{seed%10000}"/"plan.json"
            else:
                path = old/str(seed)/"reactive"/"plan.json"
            reference = load(path)
            expected = reference["scene_sha256"]
            scene = reference["scene"]
            record["source_sha256"] = file_sha256(path)
        if source:
            path = folder/source/"sources"/f"{seed}.json"
            prior = load(path)
            # Some BLAS/NumPy versions differ by an ulp in spawn rotations.
            # Recover the archived initial coordinates, then require the
            # complete scene digest. No subsequent observation is used.
            state = prior["rows"][0]["state"]
            if state["time"] != 0.:
                raise ValueError("Missing initial conditions")
            scene["usv_state"] = [[*b["position"], b["heading"], *b["body_velocity"]] for b in state["usvs"]]
            scene["target_pos"] = [t["position"] for t in state["targets"]]
            scene["target_velocity"] = [t["velocity"] for t in state["targets"]]
            expected = prior["scene_sha256"]
            if file_sha256(path) != load(folder/source/"summary.json")["source_files"][path.name]:
                raise ValueError("Unmatched historical initial assignments")
            order = next(e for e in prior["events"] if e["kind"] == "schedule")
            if order["time"] != 0.:
                raise ValueError("Expected a mission-start decision")
            initial = {k: v for k, v in order["decision"].items() if k != "metadata"}
            record.update(initial=initial, source_sha256=file_sha256(path))
        digest = sha256(canonical_bytes(scene)).hexdigest()
        if digest != expected or scene["id"] != identity:
            raise ValueError("Historical geometry changed")
        record["scene_sha256"] = digest
        if group == "guard32":
            if identity not in previous or original["scenes"][identity] != digest:
                raise ValueError("Wrong historical pairing")
        prepared.append((group, scene, initial))
        plan.append(record)
    dst.mkdir(parents=True, exist_ok=False)
    atomic_json(dst/"plan.json", dict(
        schema="encounter-development-v1", formal=False, protocol=VERSION,
        actor_sha256=actor_hash, script_sha256=file_sha256(__file__),
        guard_sha256=file_sha256(ROOT/"env"/"encounter_guard.py"),
        old_summary_sha256=file_sha256(old/"summary.json"), cases=plan,
        scheduler="DispatchBaseline", estimator="MotionProxy", seed=41,
        note="Same actor in both arms. Initial-orders cases fix the first dispatch only. "
             "Subsequent schedules always use actual events. Guard32 reactive is archived."))
    rows = []
    for group, scene, initial in prepared:
        identity = scene["id"]
        before = (previous[identity]["reactive"] if group == "guard32"
                  else trial(scene, actor, World, initial))
        after = trial(scene, actor, EncounterWorld, initial)
        row = dict(group=group, scene=identity, reactive=before, encounter=after)
        path = dst/f"{group}-{scene['seed']}.json"
        atomic_json(path, row)
        rows.append(dict(group=group, scene=identity, sha256=file_sha256(path),
                         reactive=before["reason"], encounter=after["reason"],
                         min_distance=after["min_distance"], confirmed=after["confirmed"]))
        print(identity, before["reason"], after["reason"], round(after["min_distance"], 3), flush=True)
    counts = {group: Counter(f"{r['reactive']} -> {r['encounter']}" for r in rows if r["group"] == group)
              for group in ("prior", "initial_orders", "guard32")}
    atomic_json(dst/"summary.json", dict(plan_sha256=file_sha256(dst/"plan.json"),
                                         paired=counts, rows=rows))


if __name__ == "__main__":
    main()
