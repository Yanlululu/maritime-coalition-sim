"""Reconcile the two development pilots and export a compact audit, never a release gate."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.collecting import collection_integrity
from data.quality import cost_information
from data.records import canonical_json, file_sha256, implementation_fingerprint, validate_cost_record
from data.thesis_protocol import BATCH, LEGACY, with_batch_deadline
from env.scenarios import benchmark_scenes, canonical_bytes
from scripts.collect_ch4_rollout_data import configuration_diagnostics, planned_draw, scene_for_draw
from scripts import diagnose_thesis as replay


def read(path):
    return json.loads(path.read_bytes())


def paired_report(folder, implementation):
    plan = read(folder / "plan.json")
    if (plan["implementation"] != implementation or plan["script"] != file_sha256(replay.__file__)
            or plan["formal_evaluation"] or plan["calibration_eligible"]):
        raise ValueError("Wrong source or experiment scope")
    scenes = {s["id"]: (entry, s) for group in ("6_3", "9_4")
              for entry, s in list(benchmark_scenes(replay.DEV, [group]))[:4]}
    expected = set(product(scenes, replay.WEIGHTS, replay.METHODS, (LEGACY, BATCH)))
    if (plan["episodes"] != len(expected) or plan["sources"] != list(scenes)
            or plan["weights"] != {str(k): v for k, v in replay.WEIGHTS.items()}
            or plan["methods"] != list(replay.METHODS) or plan["protocols"] != [LEGACY, BATCH]):
        raise ValueError("Unexpected development design")
    rows = read(folder / "records.json")
    for row in rows:
        scene, seed, method, arm = (row[k] for k in ("scene", "seed", "method", "protocol"))
        key = f"{scene}-{seed}-{method}-{arm}"
        if (scene, seed, method, arm) not in expected or key != row["key"]:
            raise ValueError("Unexpected or duplicate episode")
        expected.remove((scene, seed, method, arm))
        entry, source = scenes[scene]
        physical = with_batch_deadline(source) if arm == BATCH else source
        if (row["source_sha256"] != entry["sha256"] or row["checkpoint_sha256"] != replay.WEIGHTS[seed]
                or row["scene_sha256"] != sha256(canonical_bytes(physical)).hexdigest()):
            raise ValueError("Unmatched scene or weight")
        trace = read(folder / "episodes" / (key + ".json"))
        if trace["episode"] != row or trace["formal_evaluation"] or trace["calibration_eligible"]:
            raise ValueError("Episode record mismatch")
        if Counter(s["observation"] for s in trace["samples"]) != row["followup"]:
            raise ValueError("Unreconciled landmark observations")
        for sample in trace["samples"]:
            if ((sample["safe_confirmation"] is None) != sample["censored"]
                    or (sample["conditional_time_s"] is not None) != (sample["safe_confirmation"] is True)):
                raise ValueError("Invalid censoring or conditional duration")
    if expected:
        raise ValueError("Missing development episodes")
    summary = replay.summarize(rows)
    if summary != read(folder / "summary.json"):
        raise ValueError("Terminal summary mismatch")
    summary["by_method"] = {m: replay.summarize([r for r in rows if r["method"] == m])
                            for m in replay.METHODS}
    summary["by_scale"] = {g: replay.summarize([r for r in rows if r["scale"] == g])
                           for g in ("6_3", "9_4")}
    summary["records_sha256"] = file_sha256(folder / "records.json")
    return summary


def choice_changes(groups):
    """Only complete 2x2 grids; reversal requires strictly opposite cost order.

    Ex-post finite-grid differences are not online optimizer performance.
    The secondary score excludes the entire approach term (which explicitly
    uses the assigned slot) and is never substituted for J in the collector.
    """
    result = {}
    for criterion in ("J", "coverage_hold_safety_only"):
        eligible = reversals = weight_reversals = cheaper = 0
        gaps = []
        for grid in groups:
            if any(not r["feasible"] or r["penalty"] != 0 for r in grid):
                continue
            scores, geometry = {}, {}
            for r in grid:
                c = r["components"]
                pi = tuple(r["pi"])
                geometry[pi] = r["geometric_cost"]
                scores[pi, tuple(r["lambdas"])] = (r["J"] if criterion == "J" else
                                                   2*c["coverage"] + c["hold"] + 10*c["safety"])
            a, b = sorted(geometry, key=lambda p: (geometry[p], p))
            lo, hi = sorted({w for _, w in scores})
            eligible += 1
            x, y = scores[a, lo], scores[a, hi]
            u, v = scores[b, lo], scores[b, hi]
            def opposite(first, second):
                return min(first, second) < -1e-9 and max(first, second) > 1e-9
            reversals += opposite(x-u, y-v)
            weight_reversals += opposite(x-y, u-v)
            gap = min(x, y) - min(x, y, u, v)
            cheaper += gap > 1e-9
            gaps.append(gap)
        result[criterion] = dict(eligible_states=eligible, matching_rank_reversals=reversals,
                                 endpoint_rank_reversals=weight_reversals,
                                 better_than_geometry_first_in_grid=cheaper,
                                 median_grid_gap=median(gaps) if gaps else None)
    return result


def ch4_report(folder, implementation, interior=False):
    accounting, markers = collection_integrity(folder, require_complete=True, verify_aggregate=True)
    definition = read(folder / "manifest.json")["definition"]
    expected = dict(split="dev", sampling_design="balanced-v1", states=240, seed_start=29_200_000,
                    warmup_times=[0, 3, 6, 9, 12], pi_count=2, random_pi_count=0,
                    baseline="ARBoids", random_lambda_vectors=2 if interior else 0, lambda_grid=[.25, .75] if interior else [0, 1],
                    horizon=4, checkpoint_sha256=replay.WEIGHTS[41], implementation=implementation)
    if any(definition[k] != v for k, v in expected.items()):
        raise ValueError("Unexpected Chapter 4 pilot design or source")
    draws = [planned_draw(i, "dev", definition["warmup_times"]) for i in range(240)]
    if sha256(canonical_json(draws)).hexdigest() != definition["acquisition_design_sha256"]:
        raise ValueError("Draw plan mismatch")
    rows = [json.loads(line) for line in (folder / "dataset.jsonl").read_bytes().splitlines()]
    groups = defaultdict(list)
    for r in rows:
        validate_cost_record(r)
        groups[r["state_id"]].append(r)
    unavailable = Counter()
    for i, (marker, draw) in enumerate(zip(markers, draws, strict=True)):
        state = f"state-{i:06d}"
        if marker["status"] != "collected":
            details = marker["details"]
            if file_sha256(folder / details["terminal_snapshot"]) != details["terminal_snapshot_sha256"]:
                raise ValueError("Missing terminal evidence")
            unavailable[details["terminal_reason"]] += 1
            continue
        grid = groups[state]
        scene = scene_for_draw(draw, "dev")
        lambdas = {(x,)*draw["m"] for x in expected["lambda_grid"]}
        if interior:
            import numpy as np
            rng = np.random.default_rng(np.random.SeedSequence([draw["seed"], 4]))
            lambdas.update(map(tuple, rng.uniform(0., 1., (2, draw["m"]))))
        permutations = {tuple(r["pi"]) for r in grid}
        if (len(grid) != 2*len(lambdas) or len(permutations) != 2
                or {(tuple(r["pi"]),tuple(r["lambdas"])) for r in grid} != set(product(permutations, lambdas))
                or len({r["state_hash_before"] for r in grid}) != 1):
            raise ValueError("Incomplete matching and weight grid")
        for r in grid:
            if (r["scene_id"] != scene["id"] or r["difficulty"] != scene["targets"][0]["difficulty"]
                    or r["target_deadline_s"] != scene["targets"][0]["deadline"]
                    or r["checkpoint_sha256"] != replay.WEIGHTS[41] or r["horizon_H_s"] != 4):
                raise ValueError("Incorrect pilot label or checkpoint")
    uniform = [[r for r in grid if len(set(r["lambdas"])) == 1] for grid in groups.values()]
    extra = {}
    if interior:
        clean = [g for g in groups.values() if all(r["feasible"] and not r["penalty"] for r in g)]
        extra["heterogeneous_weight_check"] = dict(complete_clean_grids=len(clean),
            heterogeneous_lower_J=sum(min(r["J"] for r in g if len(set(r["lambdas"])) > 1)
                + 1e-9 < min(r["J"] for r in g if len(set(r["lambdas"])) == 1) for g in clean))
    return dict(attempts=accounting["expected_states"], observed_states=len(groups),
                unavailable=dict(unavailable), dataset_sha256=file_sha256(folder / "dataset.jsonl"),
                quality=cost_information(rows), contrasts=configuration_diagnostics(rows),
                uniform_choices=choice_changes(uniform), **extra)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paired", type=Path, required=True)
    p.add_argument("--ch4", type=Path, required=True)
    p.add_argument("--interior", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    implementation = implementation_fingerprint(ROOT)
    support = replay.protocol_audit()
    if json.loads(canonical_json(support)) != read(args.paired / "support.json"):
        raise ValueError("Initial feature support mismatch")
    report = dict(scope="Development diagnostics only. No release, calibration or formal performance claim.",
                  implementation_sha256=implementation["sha256"], raw_700k_sha256=replay.WEIGHTS,
                  replay_script_sha256=file_sha256(replay.__file__), initial_support=support,
                  paired=paired_report(args.paired, implementation), ch4=ch4_report(args.ch4, implementation),
                  interior=ch4_report(args.interior, implementation, interior=True))
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
