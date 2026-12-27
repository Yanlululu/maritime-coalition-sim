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
from env.world import World, COURSE_FRAME
from scheduling import run_mission
from scheduling.thesis_scheduler import ThesisScheduler
from scheduling.dispatch_baseline import DispatchBaseline
from scheduling.execution import EXECUTION_POLICY_VERSION, ensure_fleet_execution_controller


class _RollingExecution:
    """Update actual coalition configurations once per physical boundary."""

    execution_policy = EXECUTION_POLICY_VERSION

    def __init__(self, controller, path):
        from scripts.check_rolling_config import make_selector
        self.fleet = ensure_fleet_execution_controller(controller)
        self.selector = make_selector(self.fleet, path)
        self.updates = []

    def act(self, world):
        update = self.selector.update(world)
        if update:
            self.updates.append(dict(update, step=world.control_steps))
        return self.fleet.act(world)



def run(scene, out, *, dt=.05, draws=3, epsilon=.01, assets=None, policy="course",
        integrator=None, strategy=None, weight=None,
        trained_course=None, efficacy=None, iterations=4, clearance_guard=False,
        encounter_guard=False, rolling_ranker=None):
    if not math.isfinite(dt) or not 0 < dt <= scene["config"]["dt_control"]:
        raise ValueError("Require a finite integration step within the control interval")
    if scene["split"] not in ("train","dev"):
        raise ValueError("Development scenes only")
    if policy not in ("course", "legacy") or (policy == "legacy" and weight is not None):
        raise ValueError("Expected course or legacy. Only course accepts a transfer weight")
    if not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError("Expected a finite nonnegative tolerance")
    config = dict(dt_sim=dt, epsilon_p=epsilon)
    strategy = strategy or ("compare" if policy == "course" else "random")
    integrator = integrator or ("midpoint" if policy == "course" else "legacy")
    config.update(integrator=integrator)
    if "safety_projection" in scene["config"]:
        raise ValueError("Choose the safety version explicitly on an unmodified physical scene")
    if trained_course and (policy != "course" or assets or weight is not None or integrator != "midpoint"):
        raise ValueError("Trained course requires adaptive inference, midpoint and a dedicated checkpoint")
    if efficacy and (policy != "course" or integrator != "midpoint" or not (trained_course or assets)):
        raise ValueError("Require the controller checkpoint used in physical calibration")
    path = None
    if assets is not None:
        from scripts.diagnose_thesis import weights
        path = weights(assets, 41)
    if trained_course:
        from control.trained_course import CONTRACT, TrainedCourseController
        config.update(role_frame=COURSE_FRAME)
        path = trained_course
        controller = TrainedCourseController(path)
        model = dict(kind=controller.version, weight=None, role_frame=COURSE_FRAME,
                     observation=CONTRACT, checkpoint_sha256=file_sha256(path))
    elif policy == "course":
        from control.course_controller import CourseController
        config.update(role_frame=COURSE_FRAME)
        if weight is None:
            weight = .1 if path else 0.
        controller = CourseController(path, weight=weight)
        model = dict(kind=controller.version, weight=weight, role_frame=COURSE_FRAME,
                     observation="course-v5-transfer-v1" if path else None)
    elif path is None:
        controller = ContinuousFeedback()
        model = dict(kind=controller.version, code=file_sha256(ROOT/"baselines/continuous_feedback.py"))
    else:
        from control.controller import FusionController
        controller = FusionController(path, baseline="ARBoids", seed=41)
        model = dict(kind="attempt003-raw-700k-41")
    if path is not None and not trained_course:
        schema = controller.actor.spec.metadata()
        if schema["schema"] != "marine-fusion-external-context-v5" or schema["packed_dim"] != 77:
            raise ValueError("Wrong observation version")
        model.update(checkpoint_sha256=file_sha256(path), trained_observation=schema)
    if rolling_ranker:
        if (not trained_course or dt != .05 or efficacy or clearance_guard or encounter_guard
                or scene["config"].get("dt_control", .2) != .2 or not scene["config"].get("safety_enabled", True)):
            raise ValueError("Rolling selection requires its trained course actor and original execution contract")
        controller = _RollingExecution(controller, rolling_ranker)
        model.update(ranker_sha256=file_sha256(rolling_ranker), selector="three_member_rolling")
    if encounter_guard:
        if clearance_guard or policy != "course" or integrator != "midpoint":
            raise ValueError("Encounter protection requires its own calibration and course midpoint physics")
        from env.encounter_guard import EncounterWorld
        world = EncounterWorld(scene, config=config)
    elif clearance_guard:
        if efficacy or policy != "course" or integrator != "midpoint":
            raise ValueError("The clearance guard requires separate calibration and course midpoint physics")
        from env.course_guard import GuardedWorld
        world = GuardedWorld(scene, config=config)
    else:
        world = World(scene, config=config)
    estimator = None
    if efficacy:
        from scheduling.conditional_estimator import load_estimator
        estimator = load_estimator(efficacy, controller_hash=model["checkpoint_sha256"],
                                         controller=controller.version, actor_weight=controller.weight)
        from scripts.evaluate_course_stack import validate_projection
        validate_projection(estimator.contract, encounter_guard)
        if scene["design"]["source_group"] in estimator.source_groups:
            raise ValueError("Scene was used to fit or calibrate this estimator")
    if strategy == "portfolio":
        from scheduling.dispatch_portfolio import DispatchPortfolio
        scheduler = DispatchPortfolio(seed=41, estimator=estimator, iterations=iterations)
    elif strategy == "alns":
        from scheduling.dispatch_alns import DispatchALNS
        scheduler = DispatchALNS(seed=41, estimator=estimator, iterations=iterations)
    elif strategy == "random":
        scheduler = ThesisScheduler(epsilon=epsilon, draws=draws, seed=41, estimator=estimator)
    else:
        scheduler = DispatchBaseline(seed=41, strategy=strategy, estimator=estimator)
    out.mkdir(parents=True, exist_ok=False)
    atomic_json(out/"plan.json", dict(scene=scene, scene_sha256=sha256(canonical_bytes(scene)).hexdigest(),
        physical_config=world.config, safety_projection=world.config.get("safety_projection","reactive"),
        scheduler=type(scheduler).__name__, estimator=type(scheduler.estimator).__name__,
        strategy=strategy, integrator=integrator, calibrated=estimator is not None, formal=False,
        efficacy_sha256=estimator.digest if estimator else None, iterations=iterations if strategy in ("portfolio","alns") else None,
        controller=model, seed=41, draws=draws if strategy=="random" else None, epsilon=epsilon, dt=dt, script_sha256=file_sha256(__file__),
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
            decisions.append(dict(time_s=world.time, nominal_only=True, forecasts=forecasts,
                                  local_fallback=e["decision"]["metadata"].get("local_fallback", False)))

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
                  safety_interventions=world.safety_filter.interventions, min_distance=world.minimum_separation,
                  unresolved_constraints=world.safety_filter.infeasible_predictions,
                  dispatches=world.dispatch_log, events=result.events,
                  plan_sha256=file_sha256(out/"plan.json"), predictions_sha256=file_sha256(out/"predictions.json"),
                  trajectory_sha256=file_sha256(out/"trajectory.npz"))
    if rolling_ranker:
        atomic_json(out/"configurations.json", controller.updates)
        report.update(configurations_sha256=file_sha256(out/"configurations.json"),
                      switches=sum(e["changed"] for e in controller.updates))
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
    p.add_argument("--policy", choices=("course", "legacy"), default="course")
    p.add_argument("--integrator", choices=("legacy", "midpoint"))
    p.add_argument("--strategy", choices=("compare", "speed_nearest", "random", "alns", "portfolio"))
    p.add_argument("--encounter-guard", action="store_true", help="Separate experimental encounter protection")
    p.add_argument("--rolling-ranker", type=Path, help="Simulator-only three-member finite rollout selector")
    p.add_argument("--clearance-guard", action="store_true",help="Experimental rate protection. Requires fresh calibration")
    p.add_argument("--iterations", type=int, default=4, help="ALNS iterations per decision")
    p.add_argument("--trained-course", type=Path, help="Adaptive course actor trained by train_course.py")
    p.add_argument("--efficacy", type=Path, help="Matching grouped calibration JSON")
    p.add_argument("--actor-assets", type=Path, help="Use the verified raw seed 41 checkpoint")
    p.add_argument("--weight", type=float, help="Fixed actor share. Default 0 without assets, 0.1 with assets")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    scene = generate_batch(args.boats,args.targets,args.index,split=args.split,deadline=args.deadline)
    result = run(scene,args.out,dt=args.dt,draws=args.draws,epsilon=args.epsilon,assets=args.actor_assets,
                 policy=args.policy, integrator=args.integrator, strategy=args.strategy, weight=args.weight,
                 trained_course=args.trained_course, efficacy=args.efficacy, iterations=args.iterations,
                 clearance_guard=args.clearance_guard, encounter_guard=args.encounter_guard,
                 rolling_ranker=args.rolling_ranker)
    print(result["reason"],result["simulated_s"],result["confirmed"])
