"""Measure target-parameter sensitivity and verify frozen-split provenance.

Sensitivity experiments excite a parameter's applicable branch or saturation
constraint using advance_targets itself. They are component diagnostics, not
control benchmarks or success labels. Metadata identifiers need not change
motion. Dataset and chronology claims require actual manifests; this script
never generates, edits, or freezes any benchmark scene.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from env.scenarios import (DEV_SEED_START, EVAL_SEED_START, GROUPS, MODES,
                           generate_scene, load_scene, validate_scene)
from env.targets import PARAMETER_CONSUMERS, advance_targets, validate_target_parameters


METADATA_FIELDS = {"id", "difficulty"}
TASK_FIELDS = {"deadline"}
COMMON_MOTION_FIELDS = ("agility", "max_speed", "max_turn_rate", "cruise_heading",
                        "cruise_speed", "acceleration_max", "response_time")
MODE_FIELDS = {"linear": (), "circle": ("turn_sign",),
               "sine": ("phase", "sine_frequency", "bearing_amplitude"),
               "apf": ("rho_target", "apf_gain"),
               "bearing": ("rho_target", "apf_gain", "bearing_amplitude")}


def diagnostic_spec(mode):
    spec = {"id": 0, "difficulty": "medium", "deadline": 30.0,
            "mode": mode, "agility": 1.0, "max_speed": 2.4,
            "max_turn_rate": 0.7, "cruise_heading": 0.45,
            "cruise_speed": 1.7, "acceleration_max": 0.6,
            "response_time": 1.2}
    if mode == "circle":
        spec["turn_sign"] = 1
    if mode == "sine":
        spec.update(phase=0.35, sine_frequency=0.17, bearing_amplitude=0.9)
    if mode in {"apf", "bearing"}:
        spec.update(rho_target=30.0, apf_gain=2.0)
    if mode == "bearing":
        spec["bearing_amplitude"] = 0.65
    validate_target_parameters(spec)
    return spec


def target_trace(spec, horizon=6.0, dt=0.05, initial_speed=0.0):
    """Run the real motion integrator against fixed, asymmetric sensed hulls.

    Zero initial speed normally excites acceleration. Speed-cap diagnostics
    explicitly use the same overspeed observed initial state in each branch,
    while retaining valid cruise_speed <= max_speed parameter sets. The initial heading
    differs from the cruise heading to excite otherwise inactive turn caps and
    response times. These disturbances are explicit and identical in a pair.
    """
    validate_target_parameters(spec)
    if not np.isfinite(initial_speed) or initial_speed < 0:
        raise ValueError("Initial diagnostic speed must be finite and nonnegative")
    world = SimpleNamespace(target_specs=[copy.deepcopy(spec)],
                            target_pos=np.zeros((1, 2)),
                            target_vel=initial_speed * np.array([[np.cos(-.75), np.sin(-.75)]]),
                            target_heading=np.array([-0.75]),
                            initial_target_heading=np.array([-0.75]),
                            confirmed=np.array([False]), config={"L_agi": 1.0},
                            state=np.array([[-7., -8., 0., 0., 0., 0.],
                                            [-13., -2., 0., 0., 0., 0.],
                                            [-9., 9., 0., 0., 0., 0.]]), time=0.0)
    rows = []
    for _ in range(int(round(horizon / dt))):
        advance_targets(world, dt)
        world.time += dt
        rows.append(np.concatenate((world.target_pos[0], world.target_vel[0], world.target_heading)))
    trace = np.asarray(rows)
    if not np.isfinite(trace).all():
        raise ValueError("Nonfinite target trace in parameter diagnostic")
    return trace


def motion_cases():
    for mode in MODES:
        for parameter in COMMON_MOTION_FIELDS + MODE_FIELDS[mode]:
            original, changed = diagnostic_spec(mode), diagnostic_spec(mode)
            values = {
                "agility": (0.65, 1.2), "max_speed": (0.8, 2.4),
                "max_turn_rate": (0.05, 0.7), "cruise_heading": (-0.2, 1.0),
                "cruise_speed": (0.6, 1.7), "acceleration_max": (0.15, 0.8),
                "response_time": (0.3, 2.4), "turn_sign": (-1, 1),
                "phase": (0.0, 1.2), "sine_frequency": (0.04, 0.3),
                "bearing_amplitude": (0.1, 1.3), "rho_target": (10., 35.),
                "apf_gain": (0.2, 3.5),
            }
            original[parameter], changed[parameter] = values[parameter]
            if parameter == "response_time":
                # Avoid a permanently active turn cap masking response gain.
                original["max_turn_rate"] = changed["max_turn_rate"] = 2.5
            if parameter == "max_speed":
                original["cruise_speed"] = changed["cruise_speed"] = .7
            validate_target_parameters(original)
            validate_target_parameters(changed)
            yield mode, parameter, original, changed
        # Mode changes necessarily change their valid mode-specific field set.
        alternative = "circle" if mode == "linear" else "linear"
        yield mode, "mode", diagnostic_spec(mode), diagnostic_spec(alternative)


def measure_motion_sensitivity():
    records = []
    for mode, parameter, original, changed in motion_cases():
        initial_speed = 2.2 if parameter == "max_speed" else 0.
        a, b = target_trace(original, initial_speed=initial_speed), target_trace(changed, initial_speed=initial_speed)
        delta = float(np.linalg.norm(a[:, :2] - b[:, :2]))
        records.append({"parameter": parameter, "mode": mode,
                        "base_value": original[parameter], "changed_value": changed[parameter],
                        "trajectory_delta_norm": delta,
                        "state_delta_norm": float(np.linalg.norm(a - b)),
                        "horizon_s": 6.0, "dt_s": 0.05,
                        "initial_speed_m_s": initial_speed,
                        "diagnostic_context": "overspeed initial-state saturation challenge, not benchmark initialization" if initial_speed else "zero-speed asymmetric-hull sensitivity diagnostic",
                        "pass": bool(delta > 1e-7)})
    return records


def measure_deadline_effect():
    from env.world import World
    completions = []
    for deadline in (0.4, 0.8):
        scene = generate_scene(3, 1, 61000, split="train", difficulty="low")
        scene["targets"][0]["deadline"] = deadline
        world = World(scene)
        while not world.done:
            world.step(np.full((3, 2), -1 / 3))
        completions.append({"deadline": deadline, "terminal_time": float(world.time), "reason": world.reason})
    return {"parameter": "deadline", "runs": completions,
            "pass": all(row["reason"] == "timeout" and abs(row["terminal_time"] - row["deadline"]) < 1e-8
                        for row in completions)}


def rejection_audit():
    unknown_rejected, inactive_rejected = [], []
    for mode in MODES:
        spec = diagnostic_spec(mode)
        unknown = {**spec, "unregistered_motion_gain": 1.0}
        try:
            validate_target_parameters(unknown)
        except (ValueError, KeyError):
            unknown_rejected.append(mode)
        inactive_field = "turn_sign" if mode != "circle" else "sine_frequency"
        try:
            validate_target_parameters({**spec, inactive_field: 1.0})
        except (ValueError, KeyError):
            inactive_rejected.append(mode)
    return {"unknown_fields_rejected": len(unknown_rejected) == len(MODES),
            "inactive_fields_rejected": len(inactive_rejected) == len(MODES),
            "unknown_rejected_modes": unknown_rejected,
            "inactive_rejected_modes": inactive_rejected}


def split_reservation_audit():
    cases = (("train", EVAL_SEED_START), ("train", DEV_SEED_START),
             ("dev", EVAL_SEED_START), ("eval", DEV_SEED_START))
    rows = []
    for split, seed in cases:
        rejected = False
        try:
            generate_scene(3, 1, seed, split=split, difficulty="low")
        except ValueError:
            rejected = True
        rows.append({"split": split, "seed": seed, "rejected": rejected})
    return {"pass": all(x["rejected"] for x in rows), "cases": rows}


def paired_target_audit():
    rows = []
    keys = ("targets", "target_pos", "target_velocity", "target_heading", "current")
    for index in range(30):
        seed = DEV_SEED_START + index
        tier = ("low", "medium", "high")[index % 3]
        scenes = [generate_scene(n, 1, seed, split="dev", difficulty=tier) for n in (3, 4, 5, 6)]
        identical = all(all(scene[key] == scenes[0][key] for key in keys) for scene in scenes[1:])
        rows.append({"seed": seed, "difficulty": tier, "pass": identical})
    return {"pass": all(x["pass"] for x in rows), "cases": rows,
            "interpretation": "Equal initial target and current; reactive trajectories may diverge with hull feedback."}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _utc(value):
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("timestamp has no timezone")
    return parsed.astimezone(timezone.utc)


def read_dataset_evidence(directory, expected_split):
    if directory is None:
        return {"available": False, "valid": False, "reason": "manifest path not supplied"}
    root = Path(directory).resolve()
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return {"available": False, "valid": False, "reason": "manifest does not exist", "root": str(root)}
    evidence = {"available": True, "valid": False, "root": str(root), "errors": []}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        protocol_path=root.parent/'freeze_protocol.json'
        protocol=json.loads(protocol_path.read_text(encoding='utf8'))
        if (protocol.get('schema')!='usv-v12-freeze-protocol-v1' or
            protocol.get('splits',{}).get(expected_split,{}).get('sha256')!=_sha(manifest_path) or
            protocol.get('generator_sha256')!=manifest.get('generator_sha256') or
            protocol.get('generator_sha256')!=_sha(ROOT/'env/scenarios.py')):
            raise ValueError('Frozen dataset/protocol/generator hash chain disagrees')
        evidence.update(freeze_protocol_sha256=_sha(protocol_path),protocol_frozen_at_utc=protocol['frozen_at_utc'])
        evidence.update(manifest_sha256=_sha(manifest_path), frozen_at_utc=manifest.get("frozen_at_utc"),
                        split=manifest.get("split"), seed_reservation=manifest.get("seed_reservation"))
        _utc(manifest["frozen_at_utc"])
        if manifest.get("split") != expected_split:
            raise ValueError("dataset split metadata does not match its intended role")
        hashes, seeds, fields, group_counts, observed = [], [], set(), {}, 0
        scene_ids, group_seed_ids = set(), set()
        generator_versions = set()
        for group in manifest["groups"]:
            if group["group"] in group_counts:
                raise ValueError("duplicate frozen group")
            group_counts[group["group"]] = len(group["scenes"])
            group_seeds = set()
            for entry in group["scenes"]:
                scene_path = (root / entry["path"]).resolve()
                if not scene_path.is_relative_to(root):
                    raise ValueError("scene path escapes dataset directory")
                scene = load_scene(scene_path, entry["sha256"])
                if scene["seed"] != entry["seed"] or scene["id"] != entry["id"]:
                    raise ValueError("scene identity does not match frozen manifest")
                if scene["split"] != expected_split:
                    raise ValueError("scene split does not match frozen manifest")
                if f"{scene['n_usv']}_{scene['n_targets']}" != group["group"]:
                    raise ValueError("physical scenario cardinality disagrees with manifest group")
                identity = (group["group"], int(scene["seed"]))
                if scene["id"] in scene_ids or identity in group_seed_ids or entry["sha256"] in hashes:
                    raise ValueError("duplicate scene ID/hash or within-group seed")
                scene_ids.add(scene["id"])
                group_seed_ids.add(identity)
                group_seeds.add(int(scene["seed"]))
                generator_versions.add(int(scene.get("design", {}).get("generator_version", 1)))
                hashes.append(entry["sha256"])
                seeds.append(int(entry["seed"]))
                for spec in scene["targets"]:
                    fields.update(spec)
                observed += 1
        if observed != manifest["count"]:
            raise ValueError("manifest count does not match actual hash-verified scenes")
        evidence.update(count=observed, unique_seeds=sorted(set(seeds)), scene_sha256=hashes,
                        unique_scene_ids=len(scene_ids), unique_group_seed_identities=len(group_seed_ids),
                        paired_cross_size_seeds_allowed=True,
                        target_fields=sorted(fields), group_counts=group_counts,
                        generator_versions=sorted(generator_versions),
                        complete_100_scene_sets=(group_counts == {f"{n}_{m}": 100 for n, m in GROUPS}))
        evidence["valid"] = True
    except (ValueError, KeyError, TypeError, OSError) as error:
        evidence["errors"].append(str(error))
    return evidence


def check_dataset_chronology(dev, evaluation, evaluation_manifests=()):
    valid = bool(dev.get("valid") and evaluation.get("valid"))
    disjoint = (valid and set(dev["unique_seeds"]).isdisjoint(evaluation["unique_seeds"])
                and set(dev["scene_sha256"]).isdisjoint(evaluation["scene_sha256"]))
    rows = []
    for path in evaluation_manifests:
        row = {"path": str(path), "pass": False}
        try:
            manifest = json.loads(Path(path).read_text(encoding="utf-8"))
            started = _utc(manifest["evaluation_started_at_utc"])
            frozen = _utc(evaluation["frozen_at_utc"])
            definition = manifest["definition"]
            same_dataset = definition["dataset_manifest_sha256"] == evaluation["manifest_sha256"]
            selected_hashes = set(definition["selected_scene_sha256"])
            selected_valid = bool(selected_hashes) and selected_hashes.issubset(set(evaluation["scene_sha256"]))
            row.update(evaluation_manifest_sha256=_sha(path), evaluation_started_at_utc=started.isoformat(),
                       dataset_hash_matches=same_dataset, selected_scenes_verified=selected_valid,
                       frozen_at_utc=frozen.isoformat(),
                       **{"pass": bool(valid and same_dataset and selected_valid and frozen <= started)})
        except (ValueError, KeyError, TypeError, OSError) as error:
            row["reason"] = str(error)
        rows.append(row)
    return {"dev_eval_disjoint": bool(disjoint),
            "eval_frozen_before_evaluation": bool(rows) and all(row["pass"] for row in rows),
            "evaluation_chronology": rows,
            "chronology_limit": "Checks recorded hashes and UTC ordering; cannot independently prove absence of later manual eval feedback."}


def build_audit(dev_path=None, eval_path=None, evaluation_manifests=(), *, train_path=None, training_provenances=()):
    motion = measure_motion_sensitivity()
    deadline = measure_deadline_effect()
    train = read_dataset_evidence(train_path, "train")
    dev = read_dataset_evidence(dev_path, "dev")
    evaluation = read_dataset_evidence(eval_path, "eval")
    observed_fields = set(train.get("target_fields", ())) | set(dev.get("target_fields", ())) | set(evaluation.get("target_fields", ()))
    registered_physical = set(PARAMETER_CONSUMERS) - METADATA_FIELDS - TASK_FIELDS
    tested = {row["parameter"] for row in motion if row["pass"]}
    unused = sorted((registered_physical - tested) | (observed_fields - set(PARAMETER_CONSUMERS)))
    audit = {
        "schema": "usv-scenario-parameter-audit-v1.2", "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": {"targets.py": _sha(ROOT / "env/targets.py"),
                          "scenarios.py": _sha(ROOT / "env/scenarios.py"),
                          "audit_scenario_parameters.py": _sha(Path(__file__))},
        "parameter_consumers": PARAMETER_CONSUMERS,
        "field_categories": {"motion": sorted(registered_physical), "task": sorted(TASK_FIELDS),
                             "metadata": sorted(METADATA_FIELDS)},
        "unused_physical_fields": unused, "motion_tests": motion, "task_tests": [deadline],
        "split_reservations": split_reservation_audit(), "paired_target_initialization": paired_target_audit(),
        "train_dataset": train, "dev_dataset": dev, "eval_dataset": evaluation,
        **rejection_audit(), **check_dataset_chronology(dev, evaluation, evaluation_manifests),
    }
    audit["parameter_checks_pass"] = bool(not unused and all(row["pass"] for row in motion)
        and deadline["pass"] and audit["unknown_fields_rejected"] and audit["inactive_fields_rejected"]
        and audit["split_reservations"]["pass"] and audit["paired_target_initialization"]["pass"])
    datasets=(train,dev,evaluation)
    import itertools
    disjoint=all(d.get('valid') for d in datasets) and all(set(a['unique_seeds']).isdisjoint(b['unique_seeds']) and set(a['scene_sha256']).isdisjoint(b['scene_sha256']) for a,b in itertools.combinations(datasets,2))
    chronology=[]
    for path in training_provenances:
        row={'path':str(path),'pass':False}
        try:
            provenance=json.loads(Path(path).read_text(encoding='utf8'))
            started=datetime.fromtimestamp(provenance['started_at_unix'],tz=timezone.utc)
            row.update(sha256=_sha(path),role=provenance['mode'],seed=provenance['seed'],started_at_utc=started.isoformat())
            row['pass']=provenance.get('foundation_version')=='v1.2-foundation' and provenance.get('run_role')=='main' and all(_utc(d['protocol_frozen_at_utc'])<=started for d in datasets)
        except (KeyError,ValueError,TypeError,OSError) as error: row['error']=str(error)
        chronology.append(row)
    identities={(r.get('role'),r.get('seed')) for r in chronology}
    audit.update(train_dev_eval_disjoint=bool(disjoint),training_chronology=chronology,
                 all_splits_frozen_before_training=len(identities)==6 and all(r['pass'] for r in chronology),
                 final_holdout_generated=False,final_holdout_read=False)
    audit['pass']=bool(audit['parameter_checks_pass'] and disjoint and audit['all_splits_frozen_before_training'] and
                      audit['eval_frozen_before_evaluation'] and all(d.get('complete_100_scene_sets') and d.get('generator_versions')==[3] for d in datasets))
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--training-provenance",type=Path,action="append",default=[])
    parser.add_argument("--dev", type=Path, help="existing frozen development directory")
    parser.add_argument("--eval", type=Path, help="existing frozen evaluation directory")
    parser.add_argument("--evaluation-manifest", type=Path, action="append", default=[],
                        help="actual evaluation manifest; repeat for independent evaluation batches")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--require-complete", action="store_true", help="also require full dataset and chronology evidence")
    args = parser.parse_args()
    result = build_audit(args.dev, args.eval, args.evaluation_manifest, train_path=args.train, training_provenances=args.training_provenance)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.out), "parameter_checks_pass": result["parameter_checks_pass"],
                      "complete_audit_pass": result["pass"], "motion_tests": len(result["motion_tests"]),
                      "unused_physical_fields": result["unused_physical_fields"]}, ensure_ascii=False))
    return 0 if result["parameter_checks_pass"] and (not args.require_complete or result["pass"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
