"""Execution diagnostics on eight frozen dev cases. Never run a formal evaluation."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.records import atomic_json, atomic_npz, file_sha256
from data.thesis_protocol import BATCH, collision_context, with_batch_deadline
from env.dynamics import to_thrust
from env.scenarios import benchmark_scenes, canonical_bytes
from env.world import World
from scheduling.baselines import Fixed3Parallel, NearestDistance
from scheduling.engine import mission_boundaries
from scheduling.execution import ensure_fleet_execution_controller
from scripts.diagnose_thesis import DEV, WEIGHTS, weights

SCHEMA = "marine-fusion-external-context-v5"
SCHEDULERS = {"rolling": Fixed3Parallel, "nearest": NearestDistance}
UPSTREAM = {"modules.py": "c947be812f9f952b71241f8b0538114ea92cdd5a4f86c72bb4161cebc94b92b2",
            "TADgame.py": "cbfb0d50082d428ac43d92718fb2bb182314bc04f584bbccd9aa58023b723807"}


def execution_files():
    """Scope provenance to these baselines, independently of new policy work."""
    modules = {
        "env": "__init__ dynamics geometry safety scenarios targets thesis world",
        "control": "__init__ constants controller features guidance matching observations sac",
        "scheduling": "__init__ base baselines engine execution model_core",
        "data": "__init__ records thesis_protocol",
        "scripts": "diagnose_thesis collect_ch5_efficacy_data",
    }
    files = [f"{folder}/{name}.py" for folder, names in modules.items() for name in names.split()]
    return {path: file_sha256(ROOT / path) for path in files + ["evaluate_foundation.py"]}


def design():
    for scale in ("6_3", "9_4"):
        for entry, source in list(benchmark_scenes(DEV, [scale]))[:4]:
            if source["split"] != "dev" or entry["sha256"] != sha256(canonical_bytes(source)).hexdigest():
                raise ValueError("Non-development or mismatched source")
            batch = with_batch_deadline(source)
            crews = Fixed3Parallel().schedule(World(batch).global_state()).new_coalitions
            for arm, dt in (("rolling", .05), ("rolling", .025), ("nearest", .05), ("parallel", .05)):
                yield batch, crews, arm, None, dt
            for team in crews:
                for arm in ("isolated", "standby"):
                    yield batch, crews, arm, team["target_id"], .05


def case_key(batch, crews, arm, focus, dt):
    return f"{batch['seed']}-{arm}-{focus if focus is not None else 'fleet'}-{int(dt*1000)}ms"


def setup(batch, crews, arm, focus, dt):
    """Freeze the exact initial partition. Only rolling arms can redispatch.

    Isolated removes other hulls and targets, including their effect on
    reactive target motion. Standby keeps those objects and the common IDLE
    controller. Parallel executes every initial triple, without follow-on work.
    """
    scene = deepcopy(batch)
    scene["id"] = case_key(batch, crews, arm, focus, dt)
    scene["config"]["dt_sim"] = dt
    ids, tids = list(range(scene["n_usv"])), list(range(scene["n_targets"]))
    if arm == "isolated":
        ids = sorted(next(c["members"] for c in crews if c["target_id"] == focus))
        tids = [focus]
        scene.update(n_usv=len(ids), n_targets=1, initial_assignments=[0]*len(ids),
                     usv_state=[scene["usv_state"][i] for i in ids])
        for field in ("target_pos", "target_velocity", "target_heading", "targets"):
            scene[field] = [scene[field][focus]]
        scene["targets"][0]["id"] = 0
    elif arm in ("standby", "parallel"):
        for crew in crews:
            if arm == "parallel" or crew["target_id"] == focus:
                for i in crew["members"]:
                    scene["initial_assignments"][i] = crew["target_id"]
    elif arm not in SCHEDULERS:
        raise ValueError("Unknown arm")
    return World(scene), ids, tids


def classify(confirmed, started, peak_count, peak_hold, resets, min_gap, gap_limit):
    """Most advanced observed milestone. It is not a causal failure label."""
    if confirmed:
        return "confirmed"
    if not started:
        return "pending"
    if resets:
        return "hold_interrupted"
    if peak_hold > 0 or min_gap <= gap_limit:
        return "holding_incomplete"
    return "gap_excess" if peak_count >= 3 else "insufficient_in_ring"


def collect(job):
    from control.controller import FusionController
    from control.sac import pack_observation

    case, root, out = job
    batch, crews, arm, focus, dt = case
    key = case_key(*case)
    world, ids, tids = setup(*case)
    controller = ensure_fleet_execution_controller(FusionController(weights(root, 41), seed=41))
    driver = mission_boundaries(world, SCHEDULERS[arm]()) if arm in SCHEDULERS else None
    boundary = next(driver) if driver else None
    if arm in ("rolling", "parallel") and any(
            sorted(c["members"]) != world._crews[c["target_id"]].tolist() for c in crews):
        raise AssertionError("Initial plans differ")
    fixed = np.flatnonzero(np.isfinite(world.started_at))
    arrays = defaultdict(list)
    # 'time' and physical states have N+1 rows. Every other tensor has N
    # rows, indexed by the assignment at action time, before any redispatch.
    while True:
        for name in ("time", "state", "target_pos", "target_vel", "confirmed", "hold", "hold_resets",
                     "valid_counts", "gaps"):
            arrays[name].append(np.copy(getattr(world, name)))
        if world.done or (driver is None and world.confirmed[fixed].all()):
            break
        details = controller.action_details(world)
        packed = pack_observation(details["observation"])
        if details["observation_schema"] != SCHEMA or packed.shape != (world.n_usv, 77):
            raise AssertionError("The fixed 700k observation contract changed")
        arrays["observation"].append(packed)
        arrays["assignment"].append(world.assignments.copy())
        for field in ("boids", "decision", "theta", "policy_action", "idle_override", "action"):
            arrays[field].append(details[field].copy())
        if driver:
            boundary = driver.send(details["action"])
            reward = boundary.reward
        else:
            reward = world.step(details["action"])
        arrays["reward"].append(reward)
        arrays["projected_action"].append(world.last_action.copy())
        arrays["thrust_N"].append(world.last_thrust.copy())
        arrays["guard_infeasible"].append(world.safety_filter.last_prediction_feasible is False)
    if driver:
        driver.close()
        if not boundary.done or boundary.result.constraint_violations:
            raise AssertionError("Invalid rolling execution")
    a = {k: np.array(v) for k, v in arrays.items()}
    if not np.allclose(a["policy_action"], (1-a["theta"])*a["boids"] + a["theta"]*a["decision"],
                       rtol=0, atol=1e-6) or not np.array_equal(to_thrust(a["projected_action"]), a["thrust_N"]):
        raise AssertionError("Action or thrust trace mismatch")
    if np.any(np.diff(a["time"]) <= 0) or np.any((a["assignment"] < 0) != a["idle_override"]):
        raise AssertionError("Invalid integration or IDLE ownership")
    active = ~a["idle_override"]
    if not np.array_equal(a["policy_action"][active], a["action"][active]):
        raise AssertionError("Standby layer changed a dispatched action")
    reason = world.reason if world.done else "initial_tasks_complete"
    tasks = {}
    for j, original in enumerate(tids):
        # Confirmed targets retain historical gap/count in World. Those values
        # do not generate new active time here.
        valid = a["valid_counts"][:, j]
        gap = a["gaps"][:, j]
        minimum = float(gap[valid >= 3].min(initial=2*np.pi))
        peak = float(a["hold"][:, j].max())
        completed = bool(world.confirmed[j])
        started = np.isfinite(world.started_at[j])
        tasks[original] = dict(
            stage=classify(completed, started, valid.max(), peak, world.hold_resets[j], minimum, world.phi_gap_max),
            start_s=float(world.started_at[j]) if started else None,
            completion_s=float(world.completion_times[j]) if completed else None,
            peak_in_ring=int(valid.max()), best_gap_deg=float(np.rad2deg(minimum)) if valid.max() >= 3 else None,
            peak_hold_s=peak, resets=int(world.hold_resets[j]))
    directory = Path(out) / "raw"
    trace = directory / (key + ".npz")
    atomic_npz(trace, **a)
    events = directory / (key + ".json")
    atomic_json(events, dict(tasks=tasks, scene=world.scene, hull_index_to_source=ids, target_index_to_source=tids,
                             lifecycle=world.lifecycle, dispatches=world.dispatch_log, collision=world.last_collision,
                             events=boundary.result.events if driver else []))
    complete = [t["completion_s"] for t in tasks.values() if t["completion_s"] is not None]
    active = a["assignment"] >= 0
    action_change = np.any(np.abs(a["projected_action"] - a["action"]) > 1.e-8, axis=-1)
    return dict(key=key, scene=batch["design"]["source_scene_id"], arm=arm, focus=focus, dt=dt, reason=reason,
                elapsed_s=world.time, tasks=tasks, collision=collision_context(world.last_collision, world.assignments),
                after_release_failure=bool(complete and min(complete) < world.time and reason != "safe_success"
                                           and reason != "initial_tasks_complete"),
                minimum_separation_m=world.minimum_separation, steps=world.control_steps, physical_steps=world.physics_steps,
                active_steps=int(active.sum()), theta_sum=float(a["theta"][:, :, 0][active].sum(dtype=float)),
                projected_hull_steps=int(action_change.sum()), infeasible_guard_steps=int(a["guard_infeasible"].sum()),
                trace_sha256=file_sha256(trace), events_sha256=file_sha256(events))


def execute(root, out, workers):
    from evaluate_foundation import _worker_init
    cases = list(design())
    keys = [case_key(*item) for item in cases]
    if len(keys) != 72 or len(set(keys)) != 72:
        raise ValueError("Expected eight cases and twenty initial triples")
    weights(root, 41)
    out.mkdir(parents=True, exist_ok=False)
    atomic_json(out / "plan.json", dict(keys=keys, protocol=BATCH, actor_seed=41, checkpoint_sha256=WEIGHTS[41],
                formal_evaluation=False, observation_schema=SCHEMA, calibration_eligible=False,
                execution_files=execution_files(),
                collector_sha256=sha256(Path(__file__).read_bytes().split(b"\n# Reporting only\n")[0]).hexdigest()))
    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as pool:
        rows = list(pool.map(collect, [(c, root, out) for c in cases]))
    atomic_json(out / "episodes.json", rows)
    return rows

# Reporting only

REFINEMENT_SEEDS = (29140001, 29150001, 29150002)
NUMERICAL_SCREEN = {
    "timing_s": .2,
    "max_position_m": .5,
    "basis": "One control period and 10% of the 5 m clearance. Exploratory review triggers, not a convergence proof.",
    "exact": ["terminal class", "collision context and IDs", "per-target confirmation", "hold reset counts"],
}


def refinement_cases():
    """Targeted follow-up, after observing differences in development only."""
    return [(*case[:4], dt) for case in design()
            if case[0]["seed"] in REFINEMENT_SEEDS and case[2] == "rolling" and case[4] == .05
            for dt in (.0125, .00625)]


def refinement_plan(cases):
    return dict(keys=[case_key(*c) for c in cases], dts=[c[4] for c in cases],
                execution_files=execution_files(), checkpoint_sha256=WEIGHTS[41],
                selection="Follow-up on three dev discrepancies. Not an independent test.")


def refine(root, directory, workers):
    from evaluate_foundation import _worker_init
    directory.mkdir(exist_ok=False)
    cases = refinement_cases()
    atomic_json(directory / "plan.json", refinement_plan(cases))
    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as pool:
        rows = list(pool.map(collect, [(c, root, directory) for c in cases]))
    atomic_json(directory / "episodes.json", rows)


def local_integration(raw, current):
    """Isolate hull integration by restarting every complete 0.2 s interval.

    Keep the initial state, current and executed thrust identical across
    resolutions. This does not assess target motion or closed-loop stability.
    """
    from env.dynamics import advance_hulls
    mask = np.isclose(np.diff(raw["time"]), .2, atol=1e-9, rtol=0)
    start = raw["state"][:-1][mask]
    commands = raw["thrust_N"][mask]
    if not len(start):
        raise ValueError("No full control intervals")
    predictions = []
    for count in (4, 8, 16):
        end = start.copy()
        for _ in range(count):
            advance_hulls(end, commands, current, .2 / count)
        predictions.append(end)
    if not np.allclose(predictions[0], raw["state"][1:][mask], atol=1e-8, rtol=0):
        raise AssertionError("Coarse hull replay disagrees with the saved physics")
    def rmse(left, right):
        delta = (left - right)[..., :2]
        return float(np.sqrt(np.mean(np.sum(delta**2, axis=-1))))
    return dict(hull_intervals=int(mask.sum()*start.shape[1]),
                coarse_to_medium_rmse_m=rmse(*predictions[:2]),
                medium_to_fine_rmse_m=rmse(*predictions[1:]))


def numerical_review(pair):
    a, b = pair["coarse"], pair["fine"]
    flags = []
    for field in ("terminal", "context", "contact_ids", "resets"):
        if a.get(field) != b.get(field):
            flags.append(field)
    tolerance = NUMERICAL_SCREEN["timing_s"] + 1e-8
    if abs(a["t"] - b["t"]) > tolerance:
        flags.append("stop_time")
    for j, (left, right) in enumerate(zip(a["confirmed_s"], b["confirmed_s"], strict=True)):
        if (left is None) != (right is None):
            flags.append(f"confirmation_{j}")
        elif left is not None and abs(left - right) > tolerance:
            flags.append(f"completion_time_{j}")
    if max(pair["hull_max_m"], pair["target_max_m"]) > NUMERICAL_SCREEN["max_position_m"]:
        flags.append("position")
    return dict(review_required=bool(flags), differences=flags)


def first_action_gap(case, a, b):
    """First pre-release change >10% of the normalized action span.

    Report coincident switches, without inferring causality. Reconstruct
    the original role frame only while both initial assignments are intact.
    """
    from control.features import observable_external_kinematics
    from control.guidance import fields
    batch, crews, _, _, _ = case
    world, _, _ = setup(batch, crews, "parallel", None, .05)
    n = min(len(a["assignment"]), len(b["assignment"]))
    comparable = np.isclose(a["time"][:n], b["time"][:n], rtol=0, atol=1.e-8)
    for data in (a, b):
        comparable &= (data["assignment"][:n] == world.assignments).all(axis=1)
        comparable &= ~data["confirmed"][:n].any(axis=1)
    delta = np.abs(a["policy_action"][:n] - b["policy_action"][:n])
    indices = np.flatnonzero(np.logical_and.accumulate(comparable) & (delta.max(axis=(1, 2)) > .2))
    if not len(indices):
        return None
    k = int(indices[0])
    i = int(np.argmax(delta[k].max(axis=-1)))
    samples = []
    for data in (a, b):
        for key in ("state", "target_pos", "target_vel"):
            setattr(world, key, data[key][k])
        _, context = observable_external_kinematics(world)
        rule = fields(world)
        if not np.allclose(rule["boids"], data["boids"][k], atol=1.e-6, rtol=0):
            raise ValueError("Initial assignment does not reproduce recorded rule")
        samples.append(dict(phase_rad=float(rule["phase_error"][i]),
                            nearest_external_target=int(context["target_ids"][i]),
                            nearest_external_hull=int(context["boat_ids"][i]),
                            theta=float(data["theta"][k, i, 0])))
    return dict(time_s=float(a["time"][k]), hull=i, max_abs_action_delta=float(delta[k].max()),
                max_abs_xy_component_m=float(np.max(np.abs(a["state"][k,:,:2]-b["state"][k,:,:2]))),
                coarse=samples[0], fine=samples[1])


def reference_audit(root, out, rows):
    """Run two upstream component checks, not a new training run or a score comparison."""
    directory = root / "ARBoids/train/envs"
    for name, digest in UPSTREAM.items():
        if file_sha256(directory / name) != digest:
            raise ValueError("Unexpected upstream ARBoids source")
    sys.path.insert(0, str(directory.parent.resolve()))
    try:
        from envs import TADgame, modules
    finally:
        sys.path.pop(0)
    if any(Path(module.__file__).resolve().parent != directory.resolve() for module in (TADgame, modules)):
        raise ValueError("Unexpected module import")
    saved_rng = np.random.get_state()
    errors = []
    try:
        np.random.seed(41)
        upstream = TADgame.TADEnv(defender_num=3)
        # Feed identical real project actions from all twenty first decisions
        # to upstream AdaRes. Overwrite only the rule signal, before mixing.
        for row in rows:
            if row["arm"] != "isolated":
                continue
            upstream.reset()
            with np.load(out / "raw" / (row["key"]+".npz"), allow_pickle=False) as a:
                upstream.boids_actions = to_thrust(a["boids"][0])
                joint = np.column_stack((a["decision"][0], a["theta"][0])).astype(float)
                upstream.step(joint, controller="AdaRes")
                measured = [[d.left_thrust, d.right_thrust] for d in upstream.defender_list]
                errors.append(float(np.max(np.abs(to_thrust(a["policy_action"][0])-measured))))
        # Same geometric witness, no dynamics or controller change.
        upstream.reset()
        upstream.attacker.pos = np.array([50., 0.])
        coords = np.array([[45.1, 0.], [10., 15.], [10., -15.]])
        for hull, point in zip(upstream.defender_list, coords):
            hull.pos = point
        upstream._get_obs()
        original_terminal = upstream._isTerminate()
        world, _, _ = setup(*next(c for c in design() if c[2] == "isolated"))
        world.target_pos[0] = upstream.attacker.pos
        world.state[:, :2] = coords
        project_terminal = world._collision(coords, world.target_pos)
        if original_terminal != 3 or project_terminal != "target_collision" or max(errors) > 2e-4:
            raise AssertionError("Source transfer check failed")
        return dict(commit="67bfd8577c94b1e3a52deca4e77006eba1739c82", files=UPSTREAM,
                    paired_first_actions=len(errors), max_abs_adares_thrust_difference_N=max(errors),
                    upstream_observation_dim=upstream.state_dim, project_observation_dim=77,
                    witness_range_m=4.9, upstream_terminal="defender_capture", project_terminal=project_terminal,
                    scope="Shared actuator mixing and termination witness only. No upstream weights or score transfer.")
    finally:
        np.random.set_state(saved_rng)


def sensitivity(coarse, fine, a, b):
    """Interpolate positions on the common 0.2 s grid before either terminal."""
    if (coarse["scene"] != fine["scene"] or coarse["arm"] != fine["arm"] or
            coarse["dt"] != 2*fine["dt"] or
            any(not np.array_equal(a[name][0], b[name][0]) for name in ("state", "target_pos"))):
        raise ValueError("Unpaired physical traces")
    end = min(a["time"][-1], b["time"][-1])
    t = np.arange(int(np.floor(end/.2)) + 1)*.2

    def sample(data, field):
        xy = data[field][:, :, :2]
        times = data["time"]
        return np.stack([np.interp(t, times, v) for v in xy.reshape(len(xy), -1).T], axis=1).reshape(len(t), -1, 2)

    distances = np.linalg.norm(sample(a, "state") - sample(b, "state"), axis=-1)
    target = np.linalg.norm(sample(a, "target_pos") - sample(b, "target_pos"), axis=-1)
    def state(record):
        return dict(dt_s=record["dt"], terminal=record["reason"], context=record["collision"],
                    contact_ids=record.get("contact_ids"), t=round(record["elapsed_s"], 6),
                    resets=[v["resets"] for v in record["tasks"].values()],
                    confirmed_s=[v["completion_s"] for v in record["tasks"].values()])
    pair = dict(scene=coarse["scene"], coarse=state(coarse), fine=state(fine), through_s=float(t[-1]),
                hull_rmse_m=float(np.sqrt(np.mean(distances**2))), hull_max_m=float(distances.max()),
                target_max_m=float(target.max()), early_hull_max_m=float(distances[t <= 10].max()))
    pair.update(numerical_review(pair))
    return pair


def initial_envelope():
    """Empirical min/max at t=0 only. This is not a bound on all training transitions."""
    envelope = {}
    for name, scales in (("single", ["3_1","4_1","5_1","6_1"]), ("multi_all_pairs", ["6_3","9_4"])):
        values = []
        for _, source in benchmark_scenes(DEV.parent / "train", scales):
            hulls = np.asarray(source["usv_state"])
            for pos in source["target_pos"]:
                distance = np.linalg.norm(hulls[:, :2] - pos, axis=1)
                values.append(np.column_stack((distance, hulls[:, 3:])))
        x = np.vstack(values)
        envelope[name] = np.column_stack((x.min(axis=0), x.max(axis=0)))
    return envelope


def summarize_controls(raw, event_data, totals):
    """Compare progress, reward and intervention under action-time assignments."""
    state, targets = raw["state"], raw["target_pos"]
    assignment, hold = raw["assignment"], raw["hold"]
    step, uid = np.nonzero(assignment >= 0)
    tid = assignment[step, uid]
    radius = event_data["scene"]["config"]["radius"]

    def error(k):
        delta = state[k, uid, :2] - targets[k, tid]
        return np.abs(np.linalg.norm(delta, axis=1) - radius)

    positive = raw["reward"][step, uid] > 0
    progress = hold[step+1, tid] > hold[step, tid]
    closer = error(step+1) < error(step)
    moved = np.any(np.abs(raw["projected_action"] - raw["action"]) > 1.e-8, axis=-1)
    saturated = np.any(np.abs(raw["projected_action"][step, uid]) >= 1.-1.e-7, axis=1)
    totals.update(active_hull_steps=len(step), positive_reward=int(positive.sum()),
                  positive_without_hold_or_radial_improvement=int(np.sum(positive & ~progress & ~closer)),
                  radial_improvement=int(closer.sum()), hold_improvement=int(progress.sum()),
                  positive_without_hold_improvement=int(np.sum(positive & ~progress)),
                  active_hull_steps_modified=int(moved[step, uid].sum()),
                  active_hull_steps_saturated=int(saturated.sum()),
                  control_steps=len(assignment), guard_infeasible_steps=int(raw["guard_infeasible"].sum()))
    departures = []
    for dispatch in event_data["dispatches"]:
        if dispatch["time"] <= 0:
            continue
        k = int(np.flatnonzero(raw["time"] == dispatch["time"])[0])
        for i, hull in zip(dispatch["members"], dispatch["physical_state"], strict=True):
            if not np.array_equal(hull, state[k, i]):
                raise AssertionError("Dispatch teleported a released hull")
            if np.any(assignment[:k, i] >= 0):
                distance = np.linalg.norm(targets[k, dispatch["target_id"]] - hull[:2])
                departures.append([float(distance), *hull[3:]])
    return departures


def frame_exposure(raw, gap_limit):
    """Active task-seconds by state at the start of each control interval.

    These approximate exposures are distinct from the swept hold timer.
    A dispatched crew is counted once regardless of its member count.
    """
    assigned = raw["assignment"]
    valid, gaps = raw["valid_counts"][:-1], raw["gaps"][:-1]
    active = (assigned[:, :, None] == np.arange(valid.shape[1])).any(axis=1)
    dt = np.diff(raw["time"])[:, None]
    return dict(insufficient_in_ring=float((dt * (active & (valid < 3))).sum()),
                gap_excess=float((dt * (active & (valid >= 3) & (gaps > gap_limit))).sum()),
                valid_configuration=float((dt * (active & (valid >= 3) & (gaps <= gap_limit))).sum()))


def report(out, root):
    plan = json.loads((out / "plan.json").read_text())
    rows = json.loads((out / "episodes.json").read_text())
    extra = out / "refinement"
    followup = json.loads((extra / "episodes.json").read_text())
    planned = refinement_plan(refinement_cases())
    if (json.loads((extra / "plan.json").read_text()) != planned or
            [r["key"] for r in followup] != planned["keys"] or [r["dt"] for r in followup] != planned["dts"]):
        raise ValueError("Refinement panel mismatch")
    if ([r["key"] for r in rows] != plan["keys"] or plan["keys"] != [case_key(*case) for case in design()]
            or plan["execution_files"] != execution_files() or plan["protocol"] != BATCH
            or plan["observation_schema"] != SCHEMA or plan["formal_evaluation"] or plan["calibration_eligible"]
            or plan["checkpoint_sha256"] != WEIGHTS[41] or plan["collector_sha256"] !=
            sha256(Path(__file__).read_bytes().split(b"\n# Reporting only\n")[0]).hexdigest()):
        raise ValueError("Execution plan mismatch")
    envelope = initial_envelope()
    by_arm, linked, controls, departures = defaultdict(list), {}, defaultdict(Counter), []
    exposure = defaultdict(Counter)
    def npz(row):
        folder = extra if row["dt"] < .025 else out
        return folder / "raw" / (row["key"] + ".npz")

    for r in rows + followup:
        events = npz(r).with_suffix(".json")
        if file_sha256(npz(r)) != r["trace_sha256"] or file_sha256(events) != r["events_sha256"]:
            raise ValueError("Raw evidence mismatch")
        event_data = json.loads(events.read_text())
        if (event_data["tasks"] != r["tasks"] or event_data["scene"]["id"] != r["key"]
                or event_data["scene"]["config"]["dt_sim"] != r["dt"]):
            raise ValueError("Episode metadata mismatch")
        contact = event_data["collision"]
        if contact:
            r["contact_ids"] = [contact["first"], contact["second"]]
        linked[r["scene"], r["arm"], r["focus"], r["dt"]] = r
        if r["dt"] != .05:
            continue
        by_arm[r["arm"]].append(r)
        with np.load(npz(r), allow_pickle=False) as a:
            exposure[r["arm"]].update(frame_exposure(a, event_data["scene"]["config"]["phi_gap_max"]))
            if r["arm"] in SCHEDULERS:
                departures.extend(summarize_controls(a, event_data, controls[r["arm"]]))
    outcomes = {}
    for arm, subset in by_arm.items():
        outcomes[arm] = dict(episodes=len(subset), terminals=dict(Counter(r["reason"] for r in subset)),
            collisions=dict(Counter(r["collision"] for r in subset if r["collision"])),
            stages=dict(Counter(t["stage"] for r in subset for t in r["tasks"].values() if t["start_s"] is not None)),
            after_release_failure=sum(r["after_release_failure"] for r in subset),
            mean_active_theta=sum(r["theta_sum"] for r in subset)/sum(r["active_steps"] for r in subset))
    comparisons, convergence = {}, []
    for left, right in (("isolated", "standby"), ("standby", "parallel"), ("parallel", "rolling")):
        transitions = Counter()
        for row in by_arm["isolated"]:
            scene, focus = row["scene"], row["focus"]
            def confirmed(arm):
                key = focus if arm in ("isolated", "standby") else None
                return linked[scene, arm, key, .05]["tasks"][str(focus)]["stage"] == "confirmed"
            transitions[str(confirmed(left))+" -> "+str(confirmed(right))] += 1
        comparisons[left+" -> "+right] = dict(transitions)
    local, switches = {}, {}
    cases = {c[0]["design"]["source_scene_id"]: c for c in design() if c[2] == "rolling" and c[4] == .05}
    for r in by_arm["rolling"]:
        current = json.loads(npz(r).with_suffix(".json").read_text())["scene"]["current"]
        with np.load(npz(r), allow_pickle=False) as a:
            local[r["scene"]] = local_integration(a, np.array(current))
        for dt in (.025, .0125, .00625):
            fine = linked.get((r["scene"], "rolling", None, dt))
            if fine is None:
                continue
            coarse = linked[r["scene"], "rolling", None, 2*dt]
            with np.load(npz(coarse), allow_pickle=False) as a, np.load(npz(fine), allow_pickle=False) as b:
                convergence.append(sensitivity(coarse, fine, a, b))
                if dt == .025:
                    switches[r["scene"]] = first_action_gap(cases[r["scene"]], a, b)
    trace = np.array(departures, float).reshape(-1,4)
    support = {}
    for name, limits in envelope.items():
        outside = (trace < limits[:,0]) | (trace > limits[:,1])
        support[name] = dict(training_min_max=limits, outside_by_feature=outside.sum(axis=0),
                             any_outside=int(outside.any(axis=1).sum()))
    summary = dict(scope="Diagnostic development panel. Contexts share the same eight source cases.",
        unique_scenes=8, runs=len(rows)+len(followup), primary_runs=len(rows), targeted_refinements=len(followup),
        observation_schema=SCHEMA, protocol=BATCH, checkpoint_sha256=WEIGHTS[41],
        source=reference_audit(root, out, rows), outcomes=outcomes, controls=controls,
        active_task_seconds_by_control_frame=exposure,
        initial_triple_confirmed_by_stop=comparisons, integration_sensitivity=convergence,
        numerical_screen=NUMERICAL_SCREEN, local_integration=local,
        first_pre_release_action_gap_over_0_2=switches,
        review_scenes=sorted(set(p["scene"] for p in convergence if p["review_required"])),
        numerical_review_required=any(p["review_required"] for p in convergence),
        redispatched_hull_events=len(trace), initial_envelopes=support,
        features=["assigned_range_m", "surge_mps", "sway_mps", "yaw_rate_radps"],
        caveats=["No redispatch in isolated, standby or parallel. Unrelated collisions can stop other tasks.",
                 "Milestones use control frames plus physics reset counters. No cause is inferred.",
                 "Initial envelopes exclude in-flight training states. Repeated hull events are dependent.",
                 "Refinements were prompted by discrepancies. Use exact dt_s. File IDs use truncated milliseconds.",
                 "Local errors use equal commands per 0.2 s interval. Closed-loop pairs use common 0.2 s position grids."],
        refinement_sha256=file_sha256(extra/"episodes.json"), refinement_plan_sha256=file_sha256(extra/"plan.json"),
        episodes_sha256=file_sha256(out/"episodes.json"), plan_sha256=file_sha256(out/"plan.json"),
        report_script_sha256=file_sha256(__file__))
    atomic_json(out / "summary.json", summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", required=True, type=Path, help="Unpacked common-step checkpoints and pinned ARBoids source")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args()
    if not args.report_only:
        execute(args.assets, args.out, args.workers)
        refine(args.assets, args.out / "refinement", args.workers)
    print(json.dumps(report(args.out, args.assets)["outcomes"], indent=2))


if __name__ == "__main__":
    main()
