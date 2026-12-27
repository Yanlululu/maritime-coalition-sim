"""Audit initial candidate coverage on matched development runs.

Inputs are evaluate_course_stack directories for one trained controller.
For an optional controlled replay, vary only the very first command. Use
the same fitted DispatchBaseline thereafter, including its initial RNG draw.
Neither the proposal generator nor the controller sees any observed outcome.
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
from data.records import atomic_json, canonical_json, file_sha256
from env.scenarios import canonical_bytes
from env.thesis import SEEDS, generate_batch
from env.world import COURSE_FRAME, World
from scheduling.base import ScheduleDecision
from scheduling.conditional_estimator import load_estimator
from scheduling.dispatch_baseline import DispatchBaseline
from scheduling.dispatch_portfolio import DispatchPortfolio
from scripts.check_dispatch_alns import audit_decision, require
from scripts.collect_calibration_cohort import collect


def initial_scene(record):
    """Restore archived round-off in observed coordinates, then verify all bytes."""
    state = record["rows"][0]["state"]
    require(state["time"] == 0 and record["split"] == "dev" and
            all(b["status"] == "IDLE" for b in state["usvs"]), "Expected an idle development start")
    scene = generate_batch(len(state["usvs"]), len(state["targets"]), record["seed"]-SEEDS["dev"],
                           split="dev", deadline=record["deadline_s"])
    scene["usv_state"] = [b["position"] + [b["heading"]] + b["body_velocity"] for b in state["usvs"]]
    for field, key in (("target_pos", "position"), ("target_heading", "heading"),
                       ("target_velocity", "velocity")):
        scene[field] = [t[key] for t in state["targets"]]
    for spec, target in zip(scene["targets"], state["targets"]):
        spec.update({k: target[k] for k in spec if k in target})
    if "current" in state:
        scene["current"] = state["current"]
    require(sha256(canonical_bytes(scene)).hexdigest() == record["scene_sha256"], "Scene digest mismatch")
    return scene


def launch(decision):
    require(not decision.reinforcements, "Unexpected initial reinforcement")
    return sorted((x["target_id"], sorted(x["members"])) for x in decision.new_coalitions)


def possible_launch(key):
    """At an idle start every shared predecessor delays its successor.

    This checks structural coverage even for proposals lacking a supported
    forecast. Every vessel named in a preceding task is required later as
    well, including those waiting for another member of that task.
    """
    added, pending = key
    require(not added, "Unexpected addition before initial dispatch")
    used, immediate = set(), []
    for task, crew in pending:
        if used.isdisjoint(crew):
            immediate.append((task, sorted(crew)))
        used.update(crew)
    return sorted(immediate)


def coverage(first):
    """Require exact first-round coverage, including unsupported candidates."""
    logs = {name: d.metadata["candidate_log"] for name, d in first.items()}
    pool = {canonical_json(r["key"]): r for r in logs["portfolio"]}
    require(len(pool) == len(logs["portfolio"]), "Duplicate pooled key")
    for source in ("motion", "baseline", "alns"):
        original = {canonical_json(r["key"]): r for r in logs[source]}
        require(set(original) == {k for k, row in pool.items() if source in row["sources"]},
                f"Missing or unexpected {source} proposals")
        if source != "motion":
            for k, row in original.items():
                require(canonical_json(row["objective"]) == canonical_json(pool[k]["objective"]),
                        f"Changed {source} score on identical model and state")
    signatures = {name: launch(d) for name, d in first.items()}
    rule, alns = signatures["baseline"], signatures["alns"]
    old_keys = {canonical_json(row["key"]) for row in logs["alns"]}
    rule_key = first["baseline"].metadata.get("selected_key")
    chosen = first["portfolio"].metadata.get("selected")
    return dict(launches=signatures, counts={k: len(v) for k, v in logs.items()},
                baseline_supported=rule_key is not None,
                baseline_key_missing=rule_key is not None and canonical_json(rule_key) not in old_keys,
                baseline_launch_missing=all(possible_launch(row["key"]) != rule for row in logs["alns"]),
                alns_fewer=len(alns) < len(rule), portfolio_fewer=len(signatures["portfolio"]) < len(rule),
                portfolio_changed=signatures["portfolio"] != rule, unsupported=chosen is None,
                selected_zero=chosen is not None and chosen[0] == 0.)


class FirstOnly:
    """Change the initial dispatch only. Keep identical RNG state after it."""

    def __init__(self, initial, estimator, seed):
        self.estimator = estimator
        self.initial = initial
        self.policy = DispatchBaseline(seed=seed, estimator=estimator)

    def schedule(self, state):
        rule = self.policy.schedule(state)
        if self.initial is None:
            return rule
        require(state["time"] == 0, "First command was not at the batch origin")
        command, self.initial = self.initial, None
        return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("motion", "baseline", "alns", "actor", "fit", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--force-index", type=int, nargs="*", default=[], help="Development indices only")
    args = parser.parse_args()
    directories = {n: getattr(args, n) for n in ("motion", "baseline", "alns")}
    actor_hash = file_sha256(args.actor)
    model = load_estimator(args.fit, controller_hash=actor_hash,
                           controller=TrainedCourseController.version, actor_weight=None)
    plans = {n: json.loads((path/"plan.json").read_bytes()) for n, path in directories.items()}
    ref = plans["alns"]
    for name, plan in plans.items():
        require(plan["split"] == "dev" and not plan["formal_evaluation"] and plan["dt"] == .05
                and plan["integrator"] == "midpoint" and plan["scenes"] == ref["scenes"]
                and plan["seed"] == ref["seed"] and plan["checkpoint_sha256"] == actor_hash
                and plan["fit_sha256"] == (None if name == "motion" else model.digest),
                "Unmatched cases, control or estimator")
    names = sorted(f.name for f in (args.alns/"sources").glob("*.json"))
    require(len(set(args.force_index)) == len(args.force_index) and len(names) == len(ref["scenes"]) and
            {str(SEEDS["dev"]+i)+".json" for i in args.force_index} <= set(names),
            "Incomplete sources or unknown forced cases")
    args.out.mkdir(parents=True, exist_ok=False)
    atomic_json(args.out/"plan.json", dict(checkpoint_sha256=actor_hash, fit_sha256=model.digest,
                force_index=args.force_index, seed=ref["seed"], iterations=ref["iterations"],
                script_sha256=file_sha256(__file__), scheduler_sha256=file_sha256(ROOT/"scheduling/dispatch_portfolio.py"),
                plans={k: file_sha256(p/"plan.json") for k, p in directories.items()},
                continuation="DispatchBaseline", formal_evaluation=False))
    checks, totals = Counter(), Counter()
    for name in names:
        originals = {n: json.loads((path/"sources"/name).read_bytes()) for n, path in directories.items()}
        record = originals["alns"]
        scene = initial_scene(record)
        require(scene["design"]["source_group"] not in model.source_groups and
                all(r["scene_sha256"] == ref["scenes"][scene["id"]] and r["seed"] == scene["seed"]
                    and r["events"][0]["time"] == 0 for r in originals.values()), "Unpaired source or fit overlap")
        first = {n: ScheduleDecision.from_dict(r["events"][0]["decision"]) for n, r in originals.items()}
        for method, recorded in originals.items():
            issued = sorted((e["target_id"], sorted(e["members"])) for e in recorded["dispatches"]
                            if e["time"] == 0)
            require(issued == launch(first[method]), "Initial command differs from physical dispatch")
        world = World(scene, config=dict(dt_sim=.05, role_frame=COURSE_FRAME, integrator="midpoint"))
        state = world.global_state()
        portfolio = DispatchPortfolio(seed=ref["seed"], estimator=model, iterations=ref["iterations"])
        first["portfolio"] = portfolio.schedule(state)
        audit_decision(state, first["portfolio"], checks, model)
        report = coverage(first)
        totals.update({k: int(v) for k, v in report.items() if isinstance(v, bool)})
        report.update(seed=scene["seed"], scene_sha256=record["scene_sha256"], first=first["portfolio"].to_dict())
        atomic_json(args.out/"first"/name, report)
        if scene["seed"]-SEEDS["dev"] in args.force_index:
            for method in ("baseline", "alns", "portfolio"):
                result = collect(scene, TrainedCourseController(args.actor),
                                 FirstOnly(first[method], model, ref["seed"]))
                issued = sorted((e["target_id"], sorted(e["members"])) for e in result["dispatches"]
                                if e["time"] == 0)
                require(issued == report["launches"][method], "Initial dispatch changed")
                atomic_json(args.out/"forced"/method/name, result)
        print(name, flush=True)
    atomic_json(args.out/"summary.json", dict(checked=len(names), forced=len(args.force_index),
                                               audit=checks, initial=totals))


if __name__ == "__main__":
    main()
