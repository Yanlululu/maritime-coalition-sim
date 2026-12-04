"""Prepare, then explicitly run a bounded isolated mission-interface preflight.

Preparation uses only standard-library source/manifest reads. It never imports
the project, constructs a World/Actor, or reads eval/holdout. Execution is a
separate, explicit command and is not a training or performance experiment.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

WORK = Path(__file__).resolve().parent
ROOT = WORK / "foundation_v12/usv_marine_monitoring_base"
LIBRARY = ROOT / "data/benchmarks_v12"
CASES = (("6_3/000.json", "Fixed3Parallel"), ("9_4/000.json", "NearestDistance"))
SCHEMAS = (("legacy69", "fusion", "marine-fusion-role-v3", 69),
           ("context77", "fusion", "marine-fusion-physical-context-v4", 77),
           ("pure67", "sac", "marine-physical-sac-v1", 67))
THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def dump(path, value):
    with Path(path).open("x", encoding="utf8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def code_hashes(root):
    return {path.relative_to(root).as_posix(): sha(path)
            for folder in ("env", "control", "scheduling", "data")
            for path in sorted((root / folder).glob("*.py"))}


def prepare(path):
    roots = {name: WORK / f"v12_context_mission_{name}" for name in ("reference", "candidate")}
    dev_path, train_path = LIBRARY / "dev/manifest.json", LIBRARY / "train/manifest.json"
    dev, train = (json.loads(p.read_bytes()) for p in (dev_path, train_path))
    assert dev["split"] == "dev" and train["split"] == "train"
    entries = {entry["path"]: entry for group in dev["groups"] for entry in group["scenes"]}
    cases = []
    for relative, scheduler in CASES:
        source = LIBRARY / "dev" / relative
        assert sha(source) == entries[relative]["sha256"]
        cases.append({"path": str(source), "relative": relative, "scheduler": scheduler,
                      "scene_sha256": sha(source), "scene_id": entries[relative]["id"]})
    protocol = {
        "schema": "usv-context-mission-preflight-v1", "prepared_at_utc": now(),
        "script": str(Path(__file__).resolve()), "script_sha256": sha(__file__),
        "code": {name: {"root": str(root), "sha256": code_hashes(root)} for name, root in roots.items()},
        "libraries": {name: {"path": str(p.parent), "manifest_sha256": sha(p)}
                      for name, p in (("train", train_path), ("dev", dev_path))},
        "mission_cases": cases, "paired_cases": 2, "total_complete_world_missions": 4,
        "collector_schemas": [dict(label=l, mode=m, schema=s, packed_dim=d) for l, m, s, d in SCHEMAS],
        "collector_world_steps_per_schema": 8, "collector_world_steps_total": 24,
        "replay_contract": "Only action-time active rows are inserted; per-vessel policy_terminal is physical world_done OR a confirmed old-task assignment change. Full physical responses remain archived; option completion never stops the mission.",
        "optimizer_updates": 0, "BC_updates": 0, "checkpoint_loading": False,
        "actor_seed": 120203, "collector_rng_seed": 120211,
        "resources": {"threads_per_process": 1, "physics_workers": 2, "worlds": 2,
                      "sequential_probes": True, "whole_process_tree_logical_cpus": 1,
                      "cpu_selected_at_explicit_run": True, "device": "cpu", "minimum_available_ram_gib": 4},
        "comparison": {"physical_arrays": "Exact dtype, shape and C-order bytes; every control frame and every actual integration substep",
                       "integration_observer": "Wrap original advance_hulls once, record returned hull/target arrays at world.time+dt; no dynamics replacement",
                       "events": "Canonical JSON bytes, including physical times; no event fields removed",
                       "result_exclusions": ["elapsed", "schedule_latencies"],
                       "idle": "Compare exact mask and active action bytes; report nonempty IDLE coverage separately; zero observed coverage is not claimed as a nonempty check"},
        "review_findings": ["Legacy69 schema forwarding was missing in BC/serial/nonmission paths; root added explicit arguments and the CLI selector before preparation.",
                            "Root added active-only Replay filtering and separate option terminals; the shared mission loop still runs to physical terminal."],
        "limits": "Two paired development cases and 24 interface steps, not performance, convergence, learning, or formal acceptance evidence. Natural deadlines unchanged; no retries/extra episodes.",
        "eval_or_holdout_access": False, "prepared_without_project_import_or_World": True,
    }
    dump(path, protocol)
    print(json.dumps({"prepared_only": True, "protocol": str(Path(path).resolve()), "sha256": sha(path),
                      "scene_sha256": {row["relative"]: row["scene_sha256"] for row in cases},
                      "missions_if_explicitly_run": 4, "collector_steps_if_explicitly_run": 24,
                      "World_instances_created": 0, "Actor_instances_created": 0}))


def verify(protocol):
    assert sha(__file__) == protocol["script_sha256"], "Preflight script changed after preparation"
    for item in protocol["code"].values():
        assert code_hashes(Path(item["root"])) == item["sha256"], "Prepared source identity changed"
    for item in protocol["libraries"].values():
        assert sha(Path(item["path"]) / "manifest.json") == item["manifest_sha256"]
    for case in protocol["mission_cases"]:
        assert sha(case["path"]) == case["scene_sha256"]


def runtime_resources(cpu):
    import psutil
    process = psutil.Process()
    assert cpu in process.cpu_affinity(), "Requested CPU is outside this process's allowed set"
    process.cpu_affinity([cpu])
    free = psutil.virtual_memory().available
    assert free >= 4 * 1024 ** 3, "Insufficient free RAM for bounded local preflight"
    for name in THREAD_ENV:
        os.environ[name] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    return {"platform": sys.platform, "interpreter": sys.executable,
            "cpu_affinity": process.cpu_affinity(), "available_memory_bytes": free,
            "threads_per_process": 1, "device": "cpu", "recorded_at_utc": now()}


def project_runtime(root):
    sys.path.insert(0, str(root))
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    return torch


def native(value):
    if isinstance(value, dict):
        return {str(k): native(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [native(v) for v in value]
    if hasattr(value, "tolist"):
        return native(value.tolist())
    return value


def canonical(value):
    return json.dumps(native(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf8")


def mission_probe(protocol, version, index, out):
    import numpy as np
    project_runtime(Path(protocol["code"][version]["root"]))
    import env.world as world_module
    from control.controller import FusionController
    from scheduling.baselines import Fixed3Parallel, NearestDistance
    from scheduling.engine import run_mission
    from scheduling.execution import EXECUTION_POLICY_VERSION, FleetExecutionController
    case = protocol["mission_cases"][index]
    scene = json.loads(Path(case["path"]).read_bytes())
    assert scene["split"] == "dev" and sha(case["path"]) == case["scene_sha256"]
    world = world_module.World(scene)
    frame_rows, substeps, actions, callbacks = [], [], [], []

    def frame():
        row = {k: v.copy() for k, v in vars(world).items() if isinstance(v, np.ndarray)}
        row.update({k: np.asarray(getattr(world, k)) for k in ("time", "physics_steps", "control_steps", "done", "minimum_separation")})
        return row

    original_hulls = world_module.advance_hulls

    def recording_hulls(state, thrust, current, dt):
        result = original_hulls(state, thrust, current, dt)
        substeps.append({"time": np.asarray(world.time + dt), "dt": np.asarray(dt),
                         "state": state.copy(), "target_pos": world.target_pos.copy(),
                         "target_vel": world.target_vel.copy(), "target_heading": world.target_heading.copy(),
                         "thrust": thrust.copy(), "current": current.copy()})
        return result

    executor = FleetExecutionController(FusionController(baseline="Boids", device="cpu", seed=120203))

    class RecordingController:
        execution_policy = EXECUTION_POLICY_VERSION

        def act(self, current_world):
            assert current_world is world
            frame_rows.append(frame())
            detail = executor.action_details(world)
            active = world.assignments >= 0
            assert np.array_equal(detail["idle_override"], ~active)
            assert detail["action"][active].tobytes() == detail["policy_action"][active].tobytes()
            actions.append({k: np.asarray(detail[k]).copy() for k in ("action", "policy_action", "idle_override", "theta")})
            return detail["action"]

    def after_step(before, after, action):
        callbacks.append(frame())

    world_module.advance_hulls = recording_hulls
    try:
        scheduler = {"Fixed3Parallel": Fixed3Parallel, "NearestDistance": NearestDistance}[case["scheduler"]]()
        result = run_mission(world, RecordingController(), scheduler, step_callback=after_step)
    finally:
        world_module.advance_hulls = original_hulls
    assert world.done and result.steps == world.control_steps == len(actions) == len(callbacks)
    assert len(substeps) == world.physics_steps
    arrays = {}
    for prefix, rows in (("control_before", frame_rows), ("control_after", callbacks), ("action", actions), ("integration", substeps)):
        assert rows
        for key in rows[0]:
            arrays[prefix + "__" + key] = np.stack([row[key] for row in rows])
    np.savez_compressed(out / "physical_trace.npz", **arrays)
    (out / "events.json").write_bytes(canonical(result.events))
    comparable = result.to_dict()
    comparable.pop("elapsed"); comparable.pop("schedule_latencies")
    (out / "result_comparable.json").write_bytes(canonical(comparable))
    dump(out / "receipt.json", {"passed": True, "version": version, "case": case,
         "source_sha256": protocol["code"][version]["sha256"], "world_missions": 1,
         "world_steps": world.control_steps, "physics_steps": world.physics_steps, "reason": world.reason,
         "natural_terminal": True, "constraint_violations": len(result.constraint_violations),
         "idle_vessel_action_samples": int(sum(x["idle_override"].sum() for x in actions)),
         "terminal_collision": native(world.last_collision), "hold_reset_counts": world.hold_resets.tolist(),
         "formal_evaluation": False, "performance_claim": False})


def collector_probe(protocol, index, out):
    import numpy as np
    torch = project_runtime(Path(protocol["code"]["candidate"]["root"]))
    from control.collectors import ProcessCollector
    from control.sac import LowerPolicy
    from control.train import DEFAULTS, Replay, add_collected_transition
    from scheduling.execution import EXECUTION_POLICY_VERSION
    schema = protocol["collector_schemas"][index]
    torch.manual_seed(protocol["actor_seed"])
    actor = LowerPolicy(policy_mode=schema["mode"], observation_schema=schema["schema"])
    before_actor = {key: value.detach().clone() for key, value in actor.state_dict().items()}
    settings = dict(DEFAULTS, policy_mode=schema["mode"], observation_schema=schema["schema"],
                    mission_training=True, workers=2, worlds=2, threads=1, device="cpu", warmup=0,
                    steps=8, curriculum_steps=80000, agility_start=1.0, agility_end=1.0, agility_jitter=0.0,
                    imitation_steps=0, imitation_updates=0, experiment_role="pilot",
                    train_library=protocol["libraries"]["train"]["path"])
    replay = Replay(256, schema["packed_dim"])
    rng = np.random.default_rng(protocol["collector_rng_seed"])
    rows, arrays, previous, counts, idle_count = [], {}, {}, {"single": 0, "multi": 0}, 0
    insertions = physical_rows = option_ends = assignment_changes = 0
    train_root = Path(settings["train_library"])
    with ProcessCollector(settings, rng, actor) as collector:
        step = 0
        while step < 8:
            transitions = collector.batch(step, 8 - step)
            assert len(transitions) == 2
            for transition in transitions:
                record = transition["record"]
                n = transition["n_usv"]
                assert transition["state"].shape == transition["successor"].shape == (n, schema["packed_dim"])
                assert transition["joint"].shape == (n, 3) and transition["rewards"].shape == (n,)
                assert all(np.isfinite(transition[key]).all() for key in ("state", "joint", "rewards", "successor", "policy_action", "executed_action"))
                assert record["execution_policy"] == EXECUTION_POLICY_VERSION
                assert record["terminal"] is transition["terminal"]
                assert transition["terminal"] == (record["reason"] != "running")
                active = transition["action_time_assignments"] >= 0
                assert np.array_equal(transition["idle_override"], ~active)
                assert transition["executed_action"][active].tobytes() == transition["policy_action"][active].tobytes()
                mask = transition["replay_mask"]
                assert mask.dtype.kind == "b" and np.array_equal(mask, active)
                current = transition["action_time_assignments"]
                physical_next = transition["physical_successor_assignments"]
                next_assignment = transition["successor_assignments"]
                changed = active & (next_assignment != current)
                assert np.all(physical_next[changed] == -1)
                assert np.array_equal(physical_next[active & ~changed], current[active & ~changed])
                expected_terminal = np.full(n, transition["terminal"], dtype=bool) | changed
                assert transition["policy_terminal"].dtype.kind == "b"
                assert np.array_equal(transition["policy_terminal"], expected_terminal)
                assignment_changes += int(changed.sum())
                option_ends += int(expected_terminal[mask].sum())
                idle_count += int(transition["idle_override"].sum())
                assert sha(train_root / record["scenario_path"]) == record["scenario_sha256"]
                assert record["library_manifest_sha256"] == protocol["libraries"]["train"]["manifest_sha256"]
                episode = record["episode_id"]
                old = previous.get(episode, {"policy_steps": 0, "elapsed_s": 0.0})
                assert record["policy_steps"] == old["policy_steps"] + 1
                assert record["elapsed_s"] > old["elapsed_s"] or transition["terminal"]
                previous[episode] = record
                indices = (replay.cursor + np.arange(int(mask.sum()))) % replay.capacity
                inserted = add_collected_transition(replay, transition)
                assert inserted == int(mask.sum())
                insertions += inserted; physical_rows += n
                expected = {"state": transition["state"][mask], "action": transition["joint"][mask],
                            "reward": transition["rewards"][mask, None], "successor": transition["successor"][mask],
                            "terminal": transition["policy_terminal"][mask, None]}
                for key, value in expected.items():
                    stored = getattr(replay, key)[indices]
                    assert stored.tobytes() == np.asarray(value, dtype=np.float32).tobytes()
                for key in ("state", "joint", "rewards", "successor", "action_time_assignments", "physical_successor_assignments", "successor_assignments", "replay_mask", "policy_terminal", "policy_action", "executed_action", "idle_override"):
                    arrays[f"step_{step:02d}__{key}"] = np.asarray(transition[key]).copy()
                rows.append(dict(record, collector_transition_step=step + 1, observation_schema=schema["schema"]))
                counts[record["training_stratum"]] += 1
                step += 1
        unfinished = collector.unfinished_records(step)
        assert all(row["event"] == "budget_boundary" and not row["terminal"] for row in unfinished)
    assert counts == {"single": 4, "multi": 4}
    assert insertions == replay.size and insertions + idle_count == physical_rows
    assert all(torch.equal(before_actor[key], value) for key, value in actor.state_dict().items())
    for key in ("state", "action", "reward", "successor", "terminal"):
        arrays["replay__" + key] = getattr(replay, key)[:replay.size].copy()
    np.savez_compressed(out / "replay_and_transitions.npz", **arrays)
    dump(out / "records.json", {"transitions": rows, "unfinished": unfinished, "settings": settings})
    dump(out / "receipt.json", {"passed": True, "schema": schema, "world_steps": step,
         "worker_strata_steps": counts, "replay_vessel_rows": replay.size, "optimizer_updates": 0,
         "physical_vessel_rows": physical_rows, "replay_vessel_insertions": insertions,
         "option_terminal_rows": option_ends, "active_assignment_changes_observed": assignment_changes,
         "BC_updates": 0, "checkpoint_loading": False, "random_actor_unchanged": True,
         "idle_vessel_action_samples": idle_count, "nonempty_idle_coverage_observed": idle_count > 0,
         "formal_evaluation": False, "performance_claim": False})


def run(protocol_path, out, cpu):
    protocol = json.loads(protocol_path.read_bytes())
    verify(protocol)
    resources = runtime_resources(cpu)
    out.mkdir(parents=True, exist_ok=False)
    (out / "preflight_script.py").write_bytes(Path(__file__).read_bytes())
    (out / "protocol.json").write_bytes(protocol_path.read_bytes())
    dump(out / "launch.json", {"started_at_utc": now(), "resources": resources, "protocol_sha256": sha(protocol_path)})
    jobs = [("mission", version, index) for index in range(2) for version in ("reference", "candidate")]
    jobs += [("collector", "candidate", index) for index in range(3)]
    exits = []
    for kind, version, index in jobs:
        verify(protocol)
        runtime_resources(cpu)
        destination = out / f"{kind}_{index}_{version}"
        destination.mkdir()
        command = [sys.executable, "-X", "utf8", "-B", str(Path(__file__).resolve()), "probe",
                   "--protocol", str(protocol_path), "--out", str(destination), "--cpu", str(cpu),
                   "--kind", kind, "--version", version, "--index", str(index)]
        completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=900)
        (destination / "stdout.log").write_bytes(completed.stdout)
        (destination / "stderr.log").write_bytes(completed.stderr)
        exits.append({"job": destination.name, "exit_code": completed.returncode})
    import numpy as np
    comparisons = []
    for index in range(2):
        left, right = (out / f"mission_{index}_{version}" for version in ("reference", "candidate"))
        differences = []
        if not all((folder / "receipt.json").is_file() for folder in (left, right)):
            differences.append("A paired mission did not produce complete evidence")
        else:
            with np.load(left / "physical_trace.npz", allow_pickle=False) as a, np.load(right / "physical_trace.npz", allow_pickle=False) as b:
                if set(a.files) != set(b.files): differences.append("Trace keys differ")
                for key in sorted(set(a.files) & set(b.files)):
                    if a[key].dtype != b[key].dtype or a[key].shape != b[key].shape or a[key].tobytes() != b[key].tobytes():
                        differences.append(key)
            for name in ("events.json", "result_comparable.json"):
                if (left / name).read_bytes() != (right / name).read_bytes(): differences.append(name)
        comparisons.append({"case": protocol["mission_cases"][index], "passed": not differences, "differences": differences})
    verify(protocol)
    receipts = [json.loads((out / job["job"] / "receipt.json").read_bytes()) for job in exits if (out / job["job"] / "receipt.json").is_file()]
    passed = all(row["exit_code"] == 0 for row in exits) and all(row["passed"] for row in comparisons) and len(receipts) == 7
    dump(out / "summary.json", {"passed": passed, "completed_at_utc": now(), "jobs": exits,
         "paired_physics_comparisons": comparisons, "receipts": receipts,
         "actual_complete_world_missions": sum(row.get("world_missions", 0) for row in receipts),
         "actual_collector_world_steps": sum(row["world_steps"] for row in receipts if "worker_strata_steps" in row),
         "optimizer_updates": 0, "not_a_performance_estimate": True, "sources_unchanged": True,
         "idle_vessel_action_samples": sum(row.get("idle_vessel_action_samples", 0) for row in receipts)})
    dump(out / "SHA256.json", {p.relative_to(out).as_posix(): sha(p) for p in sorted(out.rglob("*")) if p.is_file()})
    print(json.dumps({"passed": passed, "output": str(out), "summary_sha256": sha(out / "summary.json")}))
    return 0 if passed else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "probe"))
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--kind", choices=("mission", "collector"))
    parser.add_argument("--version", choices=("reference", "candidate"))
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.protocol.resolve()); return 0
    if args.out is None or args.cpu is None:
        parser.error("An explicit --out and --cpu are required for actual execution")
    if args.command == "run":
        return run(args.protocol.resolve(), args.out.resolve(), args.cpu)
    protocol = json.loads(args.protocol.read_bytes()); verify(protocol)
    resources = runtime_resources(args.cpu)
    dump(args.out / "resources.json", resources)
    try:
        if args.kind == "mission": mission_probe(protocol, args.version, args.index, args.out)
        elif args.kind == "collector": collector_probe(protocol, args.index, args.out)
        else: parser.error("probe requires an explicit --kind")
        verify(protocol)
        return 0
    except BaseException:
        (args.out / "failure.txt").write_text(traceback.format_exc(), encoding="utf8")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
