"""Run a single prospective train/dev batch and retain each real decision and release."""
import argparse
from hashlib import sha256
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines.continuous_feedback import ContinuousFeedback
from data.records import atomic_json, atomic_npz, file_sha256, implementation_fingerprint
from env.scenarios import canonical_bytes
from env.thesis import generate_batch
from env.world import World
from scheduling import run_mission
from scheduling.thesis_scheduler import ThesisScheduler


def run(scene, out, *, dt=.05, draws=3, epsilon=.01, assets=None):
    if not math.isfinite(dt) or not 0 < dt <= scene["config"]["dt_control"]:
        raise ValueError("Require a finite integration step within the control interval")
    if scene["split"] not in ("train","dev"):
        raise ValueError("Development scenes only")
    world = World(scene, config=dict(dt_sim=dt, epsilon_p=epsilon))
    scheduler = ThesisScheduler(epsilon=epsilon, draws=draws, seed=41)
    if assets is None:
        controller = ContinuousFeedback()
        model = dict(kind=controller.version, code=file_sha256(ROOT/"baselines/continuous_feedback.py"))
    else:
        from control.controller import FusionController
        from scripts.diagnose_thesis import weights

        path = weights(assets,41)
        controller = FusionController(path, baseline="ARBoids", seed=41)
        schema = controller.actor.spec.metadata()
        if schema["schema"] != "marine-fusion-external-context-v5" or schema["packed_dim"] != 77:
            raise ValueError("Wrong observation version")
        model = dict(kind="attempt003-raw-700k-41", checkpoint_sha256=file_sha256(path), observation=schema)
    out.mkdir(parents=True, exist_ok=False)
    atomic_json(out/"plan.json", dict(scene=scene, scene_sha256=sha256(canonical_bytes(scene)).hexdigest(),
        scheduler="ThesisScheduler", estimator="DispatchProxy", calibrated=False, formal=False,
        controller=model, seed=41, draws=draws, epsilon=epsilon, dt=dt, script_sha256=file_sha256(__file__),
        implementation=implementation_fingerprint(ROOT)))
    frames = {key:[] for key in ("time","state","target_pos","target_vel","assignments","confirmed",
                                 "hold","hold_resets","last_raw_action","last_action","last_thrust")}
    decisions = []

    def record(before, after, action):
        for key in frames:
            value = getattr(world,key)
            frames[key].append(value.copy() if hasattr(value,"copy") else value)

    def event(e):
        if e["kind"] == "schedule":
            decoded = scheduler.last_decode
            forecasts = {} if decoded is None else {
                j:dict(dispatch_s=t.dispatch_time, predicted_confirmation_s=t.completion_time,
                       p=t.probability, predicted_release_states=t.release_states)
                for j,t in decoded.timings.items()}
            decisions.append(dict(time_s=world.time, nominal_only=True, forecasts=forecasts))

    result = run_mission(world, controller, scheduler, step_callback=record, event_callback=event)
    if not world.done or result.constraint_violations or len(decisions)!=result.schedule_calls:
        raise RuntimeError("Incomplete or invalid physical execution")
    import numpy as np
    atomic_npz(out/"trajectory.npz", **{k:np.asarray(v) for k,v in frames.items()})
    atomic_json(out/"predictions.json", decisions)
    # Do not include elapsed CPU time or call latency in reproducible output.
    report = dict(scene=scene["id"], reason=result.reason, simulated_s=result.time,
                  confirmed=result.completion_times, last_release_s=[float(t) if t >= 0. else None for t in world.release_time],
                  hold_resets=world.hold_resets.tolist(), collision=world.last_collision,
                  dispatches=world.dispatch_log, events=result.events,
                  trajectory_sha256=file_sha256(out/"trajectory.npz"))
    atomic_json(out/"observed.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--boats", type=int, required=True)
    p.add_argument("--targets", type=int, required=True)
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--split", choices=("train","dev"), default="dev")
    p.add_argument("--deadline", type=float, required=True)
    p.add_argument("--dt", type=float, default=.05)
    p.add_argument("--epsilon", type=float, default=.01)
    p.add_argument("--draws", type=int, default=3)
    p.add_argument("--actor-assets", type=Path, help="Use raw fusion seed 41 instead of continuous feedback")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    scene = generate_batch(args.boats,args.targets,args.index,split=args.split,deadline=args.deadline)
    result = run(scene,args.out,dt=args.dt,draws=args.draws,epsilon=args.epsilon,assets=args.actor_assets)
    print(result["reason"],result["simulated_s"],result["confirmed"])
