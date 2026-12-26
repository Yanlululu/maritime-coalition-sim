"""Reproduce v1.2 from frozen dev/eval libraries and six genuine main runs.

No library is created or modified here. A failed command or measured gate
stops execution and retains all evidence; this driver does not publish tags.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import hashlib
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.records import atomic_json, canonical_json, file_sha256, implementation_fingerprint

VERSION = "v1.2-foundation"
GROUPS = {"3_1", "4_1", "5_1", "6_1", "6_3", "9_4"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def inspect_frozen_libraries(train, dev, evaluation):
    """Verify preregistration before starting any expensive work."""
    from data.scenarios import benchmark_scenes
    evidence = {}
    for split, directory in (("train", Path(train)), ("dev", Path(dev)), ("eval", Path(evaluation))):
        path = directory / "manifest.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing frozen {split} library: {path}; register it before the full pipeline")
        manifest = read_json(path)
        protocol_path=directory.parent/'freeze_protocol.json'
        protocol=read_json(protocol_path)
        if (manifest.get('split')!=split or protocol.get('schema')!='usv-v12-freeze-protocol-v1' or
            protocol.get('splits',{}).get(split,{}).get('sha256')!=file_sha256(path) or
            protocol.get('generator_sha256')!=manifest.get('generator_sha256') or
            protocol.get('generator_sha256')!=file_sha256(ROOT/'env/scenarios.py') or
            protocol.get('final_holdout_generated') is not False or protocol.get('scenario_parameters_mutable_after_freeze') is not False):
            raise ValueError(f'{path}: missing/mismatched immutable v1.2 freeze protocol')
        groups = {g["group"]: g for g in manifest["groups"]}
        if set(groups) != GROUPS or any(len(g["scenes"]) != 100 for g in groups.values()):
            raise ValueError(f"{path}: require six groups of 100 frozen scenarios")
        rows = list(benchmark_scenes(directory))
        if any(s["split"] != split or s["design"].get("generator_version") != 3 for _, s in rows):
            raise ValueError(f"{path}: per-scene split/version disagrees")
        if any(entry["seed"] != scene["seed"] or entry["id"] != scene["id"] for entry, scene in rows):
            raise ValueError(f"{path}: manifest identity differs from scenario")
        seeds, hashes = {s["seed"] for _, s in rows}, {e["sha256"] for e, _ in rows}
        scene_ids = {s["id"] for _, s in rows}
        group_seeds = {(f"{s['n_usv']}_{s['n_targets']}", s["seed"]) for _, s in rows}
        counts = {group: sum(f"{s['n_usv']}_{s['n_targets']}" == group for _, s in rows) for group in GROUPS}
        unique_counts = {group: sum(g == group for g, _ in group_seeds) for group in GROUPS}
        if len(rows) != 600 or len(hashes) != 600 or len(scene_ids) != 600 or len(group_seeds) != 600 or any(counts[g] != 100 or unique_counts[g] != 100 for g in GROUPS):
            raise ValueError(f"{path}: require unique scene IDs/hashes and 100 distinct seeds within every group")
        evidence[split] = {"path": str(directory.resolve()), "sha256": file_sha256(path), "frozen_at_utc": protocol["frozen_at_utc"],
                           "freeze_protocol_sha256":file_sha256(protocol_path), "per_scene_generator_version":3,
                           "seeds": sorted(seeds), "scene_sha256": sorted(hashes),
                           "scene_ids": sorted(scene_ids), "group_seed_identities": [list(v) for v in sorted(group_seeds)]}
    import itertools
    for first, second in itertools.combinations(evidence, 2):
        if set(evidence[first]['seeds']) & set(evidence[second]['seeds']) or set(evidence[first]['scene_sha256']) & set(evidence[second]['scene_sha256']):
            raise ValueError('Frozen train/dev/eval libraries overlap')
    return evidence


def validate_main_origin(directory, saved, provenance, summary):
    directory=Path(directory)
    origin=saved.get('run_origin',{})
    # The real mission collector also executes the event scheduler. Its exact
    # source is part of the immutable learner origin, just as in train.py.
    core={path.relative_to(ROOT).as_posix():file_sha256(path) for folder in ('env','control','scheduling') for path in sorted((ROOT/folder).glob('*.py'))}
    digest=lambda value:hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf8')).hexdigest()
    initial=read_json(directory/'config.json')
    request=read_json(directory/'requested_config.json')
    libraries={split:file_sha256(ROOT/f'data/benchmarks_v12/{split}/manifest.json') for split in ('train','dev','eval')}
    if (origin.get('schema')!='usv-training-origin-v1' or origin.get('experiment_role')!='main' or
        origin.get('policy_mode')!=provenance.get('mode') or origin.get('seed')!=provenance.get('seed') or
        origin.get('core_source_sha256')!=core or initial.get('training_source_sha256')!=core or saved['config'].get('training_source_sha256')!=core or
        origin.get('initial_settings')!=initial or origin.get('library_digests')!=libraries or provenance.get('library_digests')!=libraries or
        origin.get('requested_config')!=request or origin.get('requested_config_sha256')!=digest(request) or
        provenance.get('requested_config_sha256')!=file_sha256(directory/'requested_config.json') or
        summary.get('run_origin_sha256')!=digest(origin)):
        raise ValueError(f'{directory}: immutable original source/library/config identity does not match main checkpoint')
    return digest(origin)


def selected_main_checkpoint(directory, summary, config):
    """One fail-closed selection path for pipeline and interface provenance audits."""
    directory = Path(directory)
    if config.get('observer_protocol'):
        from scripts.averaged_policy_evidence import verify_final_average
        evidence = verify_final_average(directory)
        return Path(evidence['path']), evidence
    if not summary.get("empirical_plateau", {}).get("met") or not summary.get("stable_selection") or summary.get("selected_checkpoint") != "stable_best.pt":
        raise ValueError(f"{directory}: require completed plateau and selected stable_best.pt")
    return directory / 'stable_best.pt', None


def main_checkpoints(training_root, seeds):
    """Reject pilot, fallback or shared-Decision-ablation checkpoints."""
    from control.sac import read_checkpoint
    weights, metadata, seen = {}, [], {"fusion": set(), "sac": set()}
    for mode in ("fusion", "sac"):
        expected_baseline = "ARBoids" if mode == "fusion" else "SAC"
        for seed in seeds:
            directory = Path(training_root) / f"{mode}_seed_{seed}"
            summary, provenance = read_json(directory / "summary.json"), read_json(directory / "provenance.json")
            if provenance.get("foundation_version") != VERSION or provenance.get("run_role") != "main":
                raise ValueError(f"{directory}: missing explicit v1.2 main-run provenance; pilots are not main training")
            if not {"env/dynamics.py", "control/sac.py", "control/train.py"} <= set(provenance.get("source_sha256", {})):
                raise ValueError(f"{directory}: missing physical/training source provenance")
            path, selection_evidence = selected_main_checkpoint(directory, summary, read_json(directory / 'config.json'))
            for relative, expected in provenance.get("source_sha256", {}).items():
                if relative.replace("\\", "/").startswith(("env/", "control/", "scheduling/")):
                    source_path = ROOT / relative
                    if not source_path.is_file() or file_sha256(source_path) != expected:
                        raise ValueError(f"{directory}: physical/control source changed: {relative}")
            saved = read_checkpoint(path)
            config = saved["config"]
            origin_sha=validate_main_origin(directory,saved,provenance,summary)
            if config.get("seed") != seed or config.get("policy_mode") != mode or config.get("baseline") != expected_baseline:
                raise ValueError(f"{path}: incorrect role/seed")
            if int(saved["training"].get("updates", 0)) < 1:
                raise ValueError(f"{path}: no real SAC updates")
            if mode == 'sac' and (summary.get('bc_updates') != 0 or summary.get('bc_env_steps') != 0):
                raise ValueError(f'{directory}: pure SAC requires actual zero-BC receipts')
            if saved.get('format') != 'marine-foundation-sac-v3' or saved.get('width') != 512:
                raise ValueError(f'{directory}: require full-width v1.2 architecture')
            digest = file_sha256(path)
            if digest in seen[mode]:
                raise ValueError(f"{path}: independent seeds share identical weights")
            seen[mode].add(digest)
            weights[mode, seed] = path.resolve()
            metadata.append({"role": mode, "seed": seed, "checkpoint": str(path.resolve()), "sha256": digest,
                             "training_directory": str(directory.resolve()),
                             "selected_checkpoint_SAC_updates": int(saved["training"]["updates"]),
                             "selection_evidence": selection_evidence,
                             "run_origin_sha256":origin_sha,
                             "provenance_sha256": file_sha256(directory / "provenance.json")})
            del saved
    return weights, metadata


def fit_calibration(directories, output):
    """Fit the dev-only analytic estimator from actual physical labels."""
    from scheduling import CalibratedEfficacyEstimator
    rows, sources = [], []
    for directory in directories:
        path = Path(directory) / "dataset.jsonl"
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if any(row["split"] != "dev" for row in records):
            raise ValueError("Calibration input must be actual development records")
        if any(str(row.get("sampling_protocol", "")).startswith("pressure-") or row.get("natural_distribution_calibration_eligible") is False for row in records):
            raise ValueError("Pressure-design sample frequencies cannot calibrate natural-distribution efficacy")
        rows.extend(records)
        sources.append({"path": str(path.resolve()), "sha256": file_sha256(path), "records": len(records)})
    model = CalibratedEfficacyEstimator.fit(rows)
    model.save(output)
    receipt = {"stage": "dev_only_analytic_calibration", "executed": True,
               "finished_at_utc": datetime.now(timezone.utc).isoformat(), "datasets": sources,
               "artifact": str(Path(output).resolve()), "artifact_sha256": file_sha256(output),
               "provenance": model.to_dict()["provenance"]}
    atomic_json(Path(output).with_name("calibration_fit_receipt.json"), receipt)
    return receipt


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "results/foundation_v12/reproduction")
    p.add_argument("--train-dataset", type=Path, default=ROOT / "data/benchmarks_v12/train")
    p.add_argument("--sadcher-source-root", type=Path, required=True)
    p.add_argument("--dev-dataset", type=Path, default=ROOT / "data/benchmarks_v12/dev")
    p.add_argument("--eval-dataset", type=Path, default=ROOT / "data/benchmarks_v12/eval")
    p.add_argument("--training-root", type=Path, help="Formal runs; defaults to OUT/training")
    p.add_argument("--seeds", type=int, nargs="+", default=[41, 73, 109])
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--training-workers", type=int, default=8)
    p.add_argument("--skip-training", action="store_true", help="Use verified completed main selections (raw stable_best or preregistered final Actor mean); reject pilots")
    p.add_argument("--calibration-states-per-seed", type=int, default=240)
    p.add_argument("--ch4-states", type=int, default=240)
    p.add_argument("--ch4-horizon", type=float, default=20.)
    p.add_argument("--ch5-states", type=int, default=4000, help="Declared complete natural landmark population; no outcome-dependent refill")
    p.add_argument("--ch5-design-seed", type=int, default=1212)
    p.add_argument("--collection-seed", type=int, default=41)
    p.add_argument("--alns-iterations", type=int, default=40)
    a = p.parse_args(argv)
    if len(set(a.seeds)) != len(a.seeds) or len(a.seeds) < 3 or a.collection_seed not in a.seeds:
        p.error("provide >=3 unique main seeds including collection-seed")
    if len(a.seeds) != 3 or min(a.workers, a.training_workers, a.calibration_states_per_seed, a.ch4_states, a.ch5_states, a.alns_iterations) < 1 or a.ch4_horizon <= 0:
        p.error('require exactly3 seeds and positive counts/Ch4 horizon')
    a.out = a.out.resolve()
    a.training_root = (a.training_root or a.out / "training").resolve()
    a.train_dataset, a.dev_dataset, a.eval_dataset = a.train_dataset.resolve(), a.dev_dataset.resolve(), a.eval_dataset.resolve()
    libraries = inspect_frozen_libraries(a.train_dataset, a.dev_dataset, a.eval_dataset)
    a.out.mkdir(parents=True, exist_ok=True)
    definition = {"version": VERSION, "libraries": libraries, "seeds": a.seeds,
                  "training_root": str(a.training_root), "collection_seed": a.collection_seed,
                  "calibration_states_per_seed": a.calibration_states_per_seed, "natural_deadline_only": True,
                  "ch4_states": a.ch4_states, "ch4_horizon": a.ch4_horizon, "ch5_states": a.ch5_states,
                  "alns_iterations": a.alns_iterations,
                  "calibration_sampling_protocol": "natural-landmarks-v12", "ch5_sampling_protocol": "natural-landmarks-v12",
                  "ch5_design_seed": a.ch5_design_seed, "final_holdout_generated": False, "final_holdout_read": False,
                  "implementation": implementation_fingerprint(ROOT)}
    manifest = a.out / "pipeline_manifest.json"
    if manifest.exists() and read_json(manifest)["definition"] != definition:
        raise ValueError("Output has another source/scenario/experiment definition; preserve it and use a new directory")
    if not manifest.exists():
        atomic_json(manifest, {"schema": "usv-full-foundation-pipeline-v1.2", "definition": definition,
                               "started_at_utc": datetime.now(timezone.utc).isoformat()})
    journal = a.out / "pipeline_events.jsonl"

    def record(value):
        with journal.open("ab") as stream:
            stream.write(canonical_json(value))

    def execute(name, command):
        command = [sys.executable, "-X", "utf8", *map(str, command)]
        logs = a.out / "console"
        logs.mkdir(exist_ok=True)
        attempt = len(list(logs.glob(name + ".attempt-*.log"))) + 1
        path = logs / f"{name}.attempt-{attempt:03d}.log"
        record({"event": "start", "name": name, "command": command,
                "at_utc": datetime.now(timezone.utc).isoformat(), "log": str(path)})
        print(f"Running {name}; {path}", flush=True)
        with path.open("w", encoding="utf-8") as log:
            completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        record({"event": "finish", "name": name, "returncode": completed.returncode,
                "at_utc": datetime.now(timezone.utc).isoformat(), "log": str(path), "log_sha256": file_sha256(path)})
        if completed.returncode:
            raise RuntimeError(f"{name} failed (exit {completed.returncode}); actual log: {path}")

    if not a.skip_training:
        execute("training", ["scripts/train_foundation.py", "--out", a.training_root,
                             "--workers", a.training_workers, "--train-library", a.train_dataset, "--dev-library", a.dev_dataset, "--modes", "fusion", "sac", "--seeds", *a.seeds])
    weights, metadata = main_checkpoints(a.training_root, a.seeds)
    for model in metadata:
        provenance=read_json(Path(model['training_directory'])/'provenance.json')
        for split, library in libraries.items():
            frozen=datetime.fromisoformat(library['frozen_at_utc'].replace('Z','+00:00')).timestamp()
            if frozen > provenance['started_at_unix']: raise ValueError('Library was not frozen before main training: '+split)
    frozen_models = a.out / "main_checkpoint_manifest.json"
    frozen_definition = {"version": VERSION, "models": metadata}
    if frozen_models.exists() and read_json(frozen_models) != frozen_definition:
        raise ValueError("Main controller freeze changed; preserve previous evidence and use a new output directory")
    if not frozen_models.exists():
        atomic_json(frozen_models, frozen_definition)
    checks = a.out / "checks/actual_checks.json"
    reusable_checks = False
    if checks.is_file():
        rows = read_json(checks).get("checks", [])
        reusable_checks = {r["name"] for r in rows} == {"pytest", "smoke"} and all(
            r.get("executed") is True and r.get("exit_code") == 0 and
            (checks.parent / r["log"]).is_file() and file_sha256(checks.parent / r["log"]) == r["log_sha256"] for r in rows)
        from scripts.check_foundation import tested_source_hashes
        reusable_checks = reusable_checks and read_json(checks).get('source_unchanged_during_checks') is True and read_json(checks).get('tested_source_sha256') == tested_source_hashes()
    if not reusable_checks:
        execute("checks", ["scripts/check_foundation.py", "--out", checks.parent,
                           "--checkpoint", weights["fusion", a.collection_seed], "--sadcher-source-root", a.sadcher_source_root])
    development = []
    for seed in a.seeds:
        directory = a.out / "calibration" / f"dev_seed_{seed}"
        execute(f"calibration_data_seed_{seed}", ["scripts/collect_ch5_efficacy_data.py", "--out", directory,
                 "--checkpoint", weights["fusion", seed], "--split", "dev", "--scenario-dataset", a.dev_dataset,
                 "--sampling-protocol", "natural-landmarks-v12",
                 "--states", a.calibration_states_per_seed, "--workers", a.workers])
        development.append(directory)
    calibration = a.out / "calibration/efficacy_calibration.json"
    record({"event": "calibration_fit", **fit_calibration(development, calibration)})
    single = ["evaluate_foundation.py", "single", "--dataset", a.eval_dataset,
              "--out", a.out / "single", "--workers", a.workers]
    multi = ["evaluate_foundation.py", "multi", "--dataset", a.eval_dataset, "--out", a.out / "multi",
             "--workers", a.workers, "--efficacy-calibration", calibration, "--alns-iterations", a.alns_iterations]
    for seed in a.seeds:
        single.extend(["--checkpoint", f"{seed}={weights['fusion', seed]}", "--checkpoint", f"SAC:{seed}={weights['sac', seed]}"])
        multi.extend(["--checkpoint", f"{seed}={weights['fusion', seed]}"])
    execute("single_full_grid", single)
    execute("multi_full_grid", multi)
    execute("ch4", ["scripts/collect_ch4_rollout_data.py", "--out", a.out / "ch4",
                    "--sampling-design", "legacy-v12",
                    "--checkpoint", weights["fusion", a.collection_seed], "--states", a.ch4_states,
                    "--horizon", a.ch4_horizon, "--workers", a.workers])
    execute("ch5", ["scripts/collect_ch5_efficacy_data.py", "--out", a.out / "ch5",
                    "--checkpoint", weights["fusion", a.collection_seed], "--states", a.ch5_states,
                    "--scenario-dataset", a.train_dataset, "--split", "train", "--sampling-protocol", "natural-landmarks-v12", "--design-seed", a.ch5_design_seed, "--workers", a.workers])
    interface_audit = a.out / 'checks/interface_audit.json'
    execute('interface_audit', ['scripts/audit_v12_interfaces.py','--checks',checks,'--training-root',a.training_root,'--out',interface_audit])
    audit = a.out / "scenario_audit.json"
    audit_command = ["scripts/audit_scenario_parameters.py", "--train", a.train_dataset, "--dev", a.dev_dataset,
              "--eval", a.eval_dataset, "--out", audit, "--require-complete",
              "--evaluation-manifest", a.out / "single/evaluation_manifest.json",
              "--evaluation-manifest", a.out / "multi/evaluation_manifest.json"]
    for model in metadata: audit_command.extend(['--training-provenance', Path(model['training_directory'])/'provenance.json'])
    execute('scenario_audit',audit_command)
    report = ["scripts/build_foundation_report.py", "--train-dataset", a.train_dataset, "--interface-audit", interface_audit, "--dataset", a.eval_dataset, "--dev-dataset", a.dev_dataset,
              "--scenario-audit", audit, "--evaluation", a.out / "single", "--evaluation", a.out / "multi",
              "--ch4", a.out / "ch4", "--ch5", a.out / "ch5", "--checks", checks, "--out", a.out / "report",
              "--hash-all-evidence", "--fail-on-incomplete"]
    for model in metadata:
        report.extend(["--training", model['training_directory']])
    execute("report_and_all_acceptance_gates", report)
    if read_json(a.out / "report/acceptance_gates.json")["overall_status"] != "PASS":
        raise RuntimeError("Final acceptance did not pass; no completion record is created")
    atomic_json(a.out / "pipeline_complete.json", {"version": VERSION, "status": "PASS",
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                "report_sha256": file_sha256(a.out / "report/FOUNDATION_REPORT.md"),
                "acceptance_gates_sha256": file_sha256(a.out / "report/acceptance_gates.json"),
                "report_checksums_sha256": file_sha256(a.out / "report/checksums.json"),
                "checkpoint_manifest_sha256": file_sha256(a.out / "main_checkpoint_manifest.json")})
    print("All v1.2 gates passed: " + str(a.out / "report/FOUNDATION_REPORT.md"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
