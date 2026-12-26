"""Audit the archived attempt003 common step. Run python evidence/diagnose_development.py.

Only packaged development episodes are counted. Each training seed, policy and
scheduler reuses the same scenes. A single-target scene seed is also shared by
four fleet sizes. No counterfactual outcomes are inferred from elapsed times.
"""
from collections import Counter
import csv
import gzip
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "v1.2"
DEV = HERE.parent / "usv_marine_monitoring_base/data/benchmarks_v12/dev"
ATTEMPT = "main_training_attempt003"
SEEDS = ("41", "73", "109")
SCHEDULERS = ("NearestDistance", "Fixed3Parallel", "NoReinforcement", "GenericALNS")
OUTCOMES = ("safe_success", "timeout", "target_collision", "intra_collision", "inter_collision")
SERIES = {("single", "raw_actor"): "validation",
          ("single", "actor_mean5"): "averaged_validation",
          ("multi", "actor_mean5"): "multi_validation"}


def read_rows(name):
    with gzip.open(ARCHIVE / name, "rt", encoding="utf-8", newline="") as file:
        yield from csv.DictReader(file)


def development_scenes():
    """The archived validation grid used the first 25 or 4 cases per size."""
    scenes = {}
    manifest = json.loads((DEV / "manifest.json").read_bytes())
    for group in manifest["groups"]:
        limit = 25 if group["n_targets"] == 1 else 4
        for entry in group["scenes"][:limit]:
            raw = (DEV / entry["path"]).read_bytes()
            digest = sha256(raw).hexdigest()
            scene = json.loads(raw)
            if (digest != entry["sha256"] or digest in scenes or scene["split"] != "dev"
                    or scene["seed"] != entry["seed"] or scene["id"] != entry["id"]):
                raise ValueError(f"Invalid frozen dev scene: {entry['path']}")
            scenes[digest] = scene
    return scenes


def select_rows(step):
    return [row for row in read_rows("v12_development_episodes.csv.gz")
            if row["attempt"] == ATTEMPT and int(row["world_step"]) == step]


def check_grid(rows, scenes):
    """Detect missing or swapped cells even when aggregate counts still match."""
    expected = set()
    for digest, scene in scenes.items():
        single = scene["n_targets"] == 1
        policies = ("raw_actor", "actor_mean5") if single else ("actor_mean5",)
        methods = ("ARBoids",) if single else SCHEDULERS
        for seed, policy, method in product(SEEDS, policies, methods):
            expected.add((digest, seed, policy, method))
    for row in rows:
        key = tuple(row[k] for k in ("scene_sha256", "training_seed", "policy", "method"))
        if key not in expected:
            raise ValueError(f"Duplicate or unexpected record: {key}")
        expected.remove(key)
        scene = scenes[key[0]]
        elapsed = float(row["elapsed_s"])
        if (row["split"] != "dev" or row["terminal_reason"] not in OUTCOMES
                or row["kind"] != ("single" if scene["n_targets"] == 1 else "multi")
                or row["scale"] != f"{scene['n_usv']}_{scene['n_targets']}"
                or not 0 < elapsed <= scene["config"]["horizon"] + 1e-7):
            raise ValueError(f"Episode metadata mismatch: {key}")
    if expected:
        raise ValueError(f"Missing {len(expected)} scene, seed, policy or method combinations")


def counts(rows, scenes):
    outcomes = Counter(r["terminal_reason"] for r in rows)
    digests = {r["scene_sha256"] for r in rows}
    return dict(episodes=len(rows), scenes=len(digests),
                scene_seeds=len({scenes[d]["seed"] for d in digests}),
                **{reason: outcomes[reason] for reason in OUTCOMES})


def timeout_positions(rows, scenes):
    positions = Counter()
    for row in rows:
        if row["terminal_reason"] != "timeout":
            continue
        deadlines = sorted(t["deadline"] for t in scenes[row["scene_sha256"]]["targets"])
        elapsed = float(row["elapsed_s"])
        indices = [i for i, deadline in enumerate(deadlines)
                   if math.isclose(elapsed, deadline, rel_tol=0, abs_tol=1e-7)]
        if len(indices) != 1:
            raise ValueError(f"Ambiguous or unmatched deadline: {row['source_file']}")
        i = indices[0]
        positions["first" if i == 0 else "last" if i == len(deadlines) - 1 else "intermediate"] += 1
    return dict(positions)


def diagnose():
    saved = json.loads((ARCHIVE / "verification.json").read_bytes())
    step = saved["common_world_step"]
    rows = select_rows(step)
    scenes = development_scenes()
    check_grid(rows, scenes)
    report = dict(attempt=ATTEMPT, world_step=step, split="dev", formal_evaluation=False,
                  episode_table_sha256=sha256((ARCHIVE / "v12_development_episodes.csv.gz").read_bytes()).hexdigest())
    for (kind, policy), series in SERIES.items():
        selected = [r for r in rows if r["kind"] == kind and r["policy"] == policy]
        total = counts(selected, scenes)
        if saved["common_milestone"][series] != dict(
            episodes=total["episodes"], safe_successes=total["safe_success"],
            collisions=sum(total[k] for k in OUTCOMES if k.endswith("_collision")),
            timeouts=total["timeout"],
        ):
            raise ValueError(f"Recorded common milestone disagrees with rows: {series}")
        result = report[series] = dict(policy=policy, total=total)
        if kind == "single":
            for row in selected:
                row["target_difficulty"] = scenes[row["scene_sha256"]]["targets"][0]["difficulty"]
            fields = ("scale", "training_seed", "target_difficulty")
        else:
            for row in selected:
                row["scene_id"] = scenes[row["scene_sha256"]]["id"]
            fields = ("scale", "training_seed", "method", "scene_id")
            result["timeout_by_deadline_position"] = timeout_positions(selected, scenes)
        for field in fields:
            result["by_" + field] = {
                value: counts([r for r in selected if r[field] == value], scenes)
                for value in sorted({r[field] for r in selected})}
    return report


if __name__ == "__main__":
    print(json.dumps(diagnose(), indent=2))
