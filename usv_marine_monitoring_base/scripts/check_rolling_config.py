"""Predeclared paired dev missions. Never loads evaluation data or saved futures."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control.rolling_config import HORIZON, REFERENCE, REVIEW_AGE, RollingConfig
from control.trained_course import TrainedCourseController
from data.collecting import worker_init
from data.records import atomic_json, atomic_npz, canonical_json, file_sha256, snapshot_hash
from env.scenarios import canonical_bytes, generate_scene
from env.thesis import generate_batch
from env.world import World
from scheduling.dispatch_baseline import DispatchBaseline
from scheduling.engine import mission_boundaries
from scheduling.execution import EXECUTION_POLICY_VERSION, ensure_fleet_execution_controller
from scripts.enumerate_thesis_configs import GRID
from scripts.fit_course_ranking import (FEATURES, OBSERVED, RIDGE, SEEDS, SETTINGS, load,
                                        observe, predict, require)

ARMS = ("feedback", "rolling")
BUDGETS = (65., 85., 120., 210.)
REPEAT = (0, 8)
SCHEDULER = dict(seed=41, strategy="compare")


def sources():
    scenes = [generate_scene(3, 1, 29_570_000+i, split="dev") for i in range(8)]
    for i in range(16):
        n, m = ((6, 3), (9, 4))[(i//4 + i%4) % 2]
        scenes.append(generate_batch(n, m, 8300+i, split="dev", deadline=BUDGETS[(i%4+i//8) % 4]))
    require(len({s["seed"] for s in scenes}) == len(scenes) and
            not set(SEEDS).intersection(s["seed"] for s in scenes), "Source overlap")
    return scenes


def protocol(actor, model, scenes):
    # Restrict provenance to imported project modules and the two lazy
    # imports reached in observation and nominal scheduling.
    files = {Path(__file__), ROOT/"control/guidance.py", ROOT/"scheduling/nominal_release.py"}
    for name, module in tuple(sys.modules.items()):
        if (name.split(".")[0] in {"control", "env", "scheduling", "data", "scripts"}
                and getattr(module, "__file__", None)):
            files.add(Path(module.__file__))
    return dict(split="dev", formal=False, arms=ARMS, repeats=REPEAT, settings=SETTINGS,
                feedback=TrainedCourseController.version, execution=EXECUTION_POLICY_VERSION,
                actor_sha256=file_sha256(actor), ranker_sha256=file_sha256(model),
                scheduler=SCHEDULER, estimator="uncalibrated MotionProxy",
                grid=GRID, horizon_s=HORIZON, reference_weights=REFERENCE, review_age_s=REVIEW_AGE,
                triggers="dispatch, age, first interruption per triple; consume during hold; one crew per tick by ID",
                shortlist="incumbent, original adaptive, ETA Hungarian, lowest ridge cost, best different permutation",
                selection="minimum penalty-free feasible rollout J; first tie, abstain if empty",
                simulator_access="full physical snapshot and target model, fixed dispatch during each rollout",
                outcomes="paired safe success; observed differences in completion time on joint successes only",
                scenes=[dict(id=s["id"], seed=s["seed"], sha256=sha256(canonical_bytes(s)).hexdigest(),
                             deadline=s["config"]["horizon"], n=s["n_usv"], m=s["n_targets"]) for s in scenes],
                files={str(p.resolve().relative_to(ROOT)): file_sha256(p) for p in files})


def make_selector(fleet, model_path):
    """Bind one mission to the ranker's frozen adaptive feedback contract."""
    model = load(Path(model_path))
    require(getattr(fleet, "execution_policy", None) == EXECUTION_POLICY_VERSION
            and isinstance(fleet.controller, TrainedCourseController)
            and fleet.weight is None and model["actor_sha256"] == file_sha256(fleet.checkpoint),
            "Expected the ranker's adaptive course actor and fleet adapter")
    require(model["script_sha256"] == file_sha256(ROOT/"scripts/fit_course_ranking.py")
            and tuple(model["features"]) == FEATURES and tuple(model["observed"]) == OBSERVED
            and model["alpha"] == RIDGE and model["training_rows"] > 0,
            "Unsupported ranking model version")

    def score(world, tid, grid):
        require(type(world) is World and world.scene["split"] in ("train", "dev")
                and all(world.config.get(k) == v for k, v in SETTINGS.items())
                and world.config.get("safety_projection", "reactive") == "reactive",
                "Incompatible development world for the rolling selector")
        return predict(model, observe(world, tid), grid)

    return RollingConfig(fleet, GRID, score)


def execute(scene, actor, model_path, arm):
    world = World(scene, config=SETTINGS)
    require(world.config.get("safety_projection", "reactive") == "reactive", "Unexpected shield")
    fleet = ensure_fleet_execution_controller(TrainedCourseController(actor))
    selector = make_selector(fleet, model_path) if arm == "rolling" else None
    start = snapshot_hash(world.save_state())
    driver = mission_boundaries(world, DispatchBaseline(**SCHEDULER))
    boundary = next(driver)
    trace = {k: [] for k in ("time", "state", "target_pos", "target_vel", "assignments", "hold",
                              "hold_resets", "confirmed", "role", "theta", "raw", "applied", "end_time")}
    events, durations = [], []
    while not boundary.done:
        now = perf_counter()
        event = selector.update(world) if selector else None
        elapsed = perf_counter()-now
        details = fleet.action_details(world)
        command = details["action"]
        roles = np.full(world.n_usv, -1, dtype=int)
        for tid, members in enumerate(world._crews):
            if len(members):
                cfg = world.coalition_configs[tid]
                roles[members] = cfg["pi"]
                require(details["role_maps"][tid]["pi"] == cfg["pi"], "Wrong mapping")
                if cfg["lambdas"] is not None:
                    require(np.array_equal(details["theta"][members, 0], cfg["lambdas"]), "Wrong weights")
        if event:
            events.append(event)
            durations.append(elapsed)
            event.update(step=boundary.steps)
            if event["changed"]:
                # Same pre-action world and safety state with incumbent restored
                # on a clone. Both commands are evaluated before integration.
                before = world.clone()
                old = event["trials"][0]
                before.set_coalition_config(old["pi"], old["lambdas"], event["target_id"])
                raw = fleet.act(before)
                projected = before.safety_filter.apply(before, raw)
                event["raw_max_delta"] = float(np.max(np.abs(command - raw)))
        for name in ("time", "state", "target_pos", "target_vel", "assignments", "hold",
                     "hold_resets", "confirmed"):
            trace[name].append(np.copy(getattr(world, name)))
        trace["role"].append(roles)
        trace["theta"].append(details["theta"][:, 0].copy())
        trace["raw"].append(command.copy())
        boundary = driver.send(command)
        trace["applied"].append(world.last_action.copy())
        trace["end_time"].append(world.time)
        if event and event["changed"]:
            event["applied_max_delta"] = float(np.max(np.abs(world.last_action-projected)))
    result = boundary.result
    require(boundary.world_done and not result.constraint_violations and
            world.safety_filter.calls == result.steps, "Invalid physical history")
    record = dict(arm=arm, start=start, terminal=snapshot_hash(world.save_state()), reason=result.reason,
                  confirmed=result.confirmed, completion=result.completion_times, elapsed=result.makespan,
                  steps=result.steps, min_separation=world.minimum_separation, collision=world.last_collision,
                  guard_interventions=world.safety_filter.interventions, resets=world.hold_resets,
                  dispatches=world.dispatch_log, choices=events,
                  mission_events=[e for e in result.events if e["kind"] != "schedule"])
    return record, {k: np.asarray(v) for k, v in trace.items()}, durations


def pair(job, actor, model_path, out):
    index, scene = job
    plan = load(out/"plan.json")
    model = load(model_path)
    require(plan["ranker_sha256"] == file_sha256(model_path) and
            plan["actor_sha256"] == model["actor_sha256"] == file_sha256(actor), "Weights changed")
    cases = {}
    for arm in ARMS:
        rec, trace, timings = execute(scene, actor, model_path, arm)
        if index in REPEAT:
            repeat, arrays, _ = execute(scene, actor, model_path, arm)
            require(canonical_json(repeat) == canonical_json(rec) and
                    all(np.array_equal(v, arrays[k]) for k, v in trace.items()), "Mission replay differs")
        path = out/str(index)/(arm+".npz")
        atomic_npz(path, **trace)
        rec.update(trace_sha256=file_sha256(path), selection_wall_s=timings, repeat_exact=index in REPEAT)
        atomic_json(path.with_suffix(".json"), rec)
        cases[arm] = rec
    a, b = cases.values()
    require(a["start"] == b["start"], "Different paired initial states")
    joint = a["reason"] == b["reason"] == "safe_success"
    row = dict(index=index, scene=scene["id"], n=scene["n_usv"], m=scene["n_targets"],
               deadline=scene["config"]["horizon"], feedback=a["reason"], rolling=b["reason"],
               feedback_confirmed=len(a["confirmed"]), rolling_confirmed=len(b["confirmed"]),
               feedback_elapsed=a["elapsed"], rolling_elapsed=b["elapsed"],
               delta_s=b["elapsed"]-a["elapsed"] if joint else None,
               switches=sum(c["changed"] for c in b["choices"]))
    print(index, row["feedback"], row["rolling"], row["delta_s"], row["switches"], flush=True)
    return row


def summarize(rows):
    delta = [r["delta_s"] for r in rows if r["delta_s"] is not None]
    return dict(pairs=len(rows), outcomes={a: Counter(r[a] for r in rows) for a in ARMS},
                both_success=len(delta), mean_delta_s=float(np.mean(delta)) if delta else None,
                median_delta_s=float(np.median(delta)) if delta else None,
                faster=sum(d < -1e-9 for d in delta), slower=sum(d > 1e-9 for d in delta),
                gained=sum(r["rolling"] == "safe_success" != r["feedback"] for r in rows),
                lost=sum(r["feedback"] == "safe_success" != r["rolling"] for r in rows))


def main():
    p = ArgumentParser(description=__doc__)
    for name in ("actor", "model", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    a = p.parse_args()
    scenes = sources()
    plan = protocol(a.actor, a.model, scenes)
    require(load(a.model)["actor_sha256"] == plan["actor_sha256"], "Mismatched actor")
    a.out.mkdir(parents=True, exist_ok=False)
    atomic_json(a.out/"plan.json", plan)
    with ProcessPoolExecutor(2, initializer=worker_init) as pool:
        work = partial(pair, actor=a.actor, model_path=a.model, out=a.out)
        rows = list(pool.map(work, enumerate(scenes)))
    runs = [load(a.out/str(r["index"])/"rolling.json") for r in rows]
    events = [c for run in runs for c in run["choices"]]
    switches = [c for c in events if c["changed"]]
    times = [t for run in runs for e, t in zip(run["choices"], run["selection_wall_s"], strict=True)
             if e["trials"]]
    audit = dict(status=Counter(c["status"] for c in events), screened=sum(len(c["trials"]) for c in events),
                 active_external=sum(c["active_crews"] > 1 and bool(c["trials"]) for c in events),
                 changed_applied=sum(c["applied_max_delta"] > 1.e-9 for c in switches),
                 age_switches=sum("age" in c["triggers"] for c in switches),
                 reset_switches=sum("first_reset" in c["triggers"] for c in switches),
                 wall_s_median_p95=np.percentile(times, [50, 95]), over_step=sum(t > SETTINGS["dt_control"] for t in times))
    require(canonical_json(protocol(a.actor, a.model, scenes)) == (a.out/"plan.json").read_bytes(),
            "Protocol or sources changed")
    summary = dict(plan_sha256=file_sha256(a.out/"plan.json"), pairs=rows, audit=audit,
                   single=summarize([r for r in rows if r["m"] == 1]),
                   multi=summarize([r for r in rows if r["m"] > 1]))
    atomic_json(a.out/"summary.json", summary)


if __name__ == "__main__":
    main()
