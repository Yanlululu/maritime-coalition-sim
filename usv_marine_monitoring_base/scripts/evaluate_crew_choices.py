"""Fixed 16-source development audit at the first and second real releases.

A crew is never taken from another live assignment. The first release permits
reserve comparisons on a running task while the pending successor is deferred.
The waiting arm withholds dispatch until a second real release. It then has
its own time, target and snapshot. Only crews within one boundary are ranked.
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
from env.thesis import generate_batch
from scripts import collect_course_handoffs as handoffs
from scripts import collect_course_reserves as reserves


def design():
    combinations = set()
    for i in range(16):
        n, m = ((6, 3), (9, 4))[i//4 % 2]
        budget = (65., 85.)[i//8]
        scene = generate_batch(n, m, 8700+i, split="dev", deadline=budget)
        heading = scene["design"]["heading_family"]
        combinations.add((n, m, budget, heading))
        digest = sha256(canonical_bytes(scene)).hexdigest()
        spec = dict(run_id=scene["id"], source_id=scene["id"], source_group=scene["design"]["source_group"],
                    n_usv=n, n_targets=m, heading_family=heading, arm=f"D{int(budget)}", seed=scene["seed"],
                    source_sha256=digest, derived_sha256=digest, horizon_s=budget, integrator="midpoint",
                    split="dev", wait=True)
        yield spec, scene
    if len(combinations) != 16:
        raise ValueError("Missing size, heading or deadline combination")


def collect(archive, out):
    actor = archive/"actor/actor.pt"
    cases = list(design())
    out.mkdir(parents=True, exist_ok=False)
    plan = dict(checkpoint_sha256=file_sha256(actor), controller=TrainedCourseController.version,
                integrator="midpoint", projection="reactive", scheduler="DispatchBaseline", seed=41,
                role_frame=handoffs.COURSE_FRAME, formal_evaluation=False, calibration_eligible=False,
                candidates={"immediate": handoffs.OPTIONS, handoffs.WAIT: handoffs.OPTIONS,
                            "reserve": reserves.OPTIONS}, sources=[s for s, _ in cases],
                collectors={Path(m.__file__).name: file_sha256(m.__file__) for m in (handoffs, reserves)})
    atomic_json(out/"plan.json", plan)
    files = {}
    for spec, scene in cases:
        rec = handoffs.collect_scene(spec, scene, TrainedCourseController(actor))
        rec["events"].append(reserves.collect(rec, TrainedCourseController(actor)))
        path = out/"sources"/f"{spec['seed']}.json"
        atomic_json(path, rec)
        files[path.name] = file_sha256(path)
        print(path.name, rec["source_stop"], [len(e["rows"]) for e in rec["events"]], flush=True)
    atomic_json(out/"collection.json", dict(source_files=files, plan_sha256=file_sha256(out/"plan.json")))


def evaluate(archive, fit, out, trusted_collection):
    """Verify this run's source records and score each snapshot in isolation."""
    from scheduling.conditional_estimator import load_estimator
    from scheduling.dispatch_baseline import MotionProxy
    from scheduling.execution import ensure_fleet_execution_controller
    from scheduling.model_core import estimate_current_efficacy
    from scripts.check_crew_regret import restore, score, summarize, verified
    from scripts.export_course_samples import join

    index = verified(out/"collection.json", trusted_collection)
    plan = verified(out/"plan.json", index["plan_sha256"])
    actor = archive/"actor/actor.pt"
    if (file_sha256(actor) != plan["checkpoint_sha256"] or plan["formal_evaluation"]
            or plan["projection"] != "reactive" or plan["controller"] != TrainedCourseController.version
            or plan["sources"] != [spec for spec, _ in design()]):
        raise ValueError("Changed source design or controller")
    expected = {f"{spec['seed']}.json" for spec in plan["sources"]}
    if expected != set(index["source_files"]) or expected != {f.name for f in (out/"sources").glob("*.json")}:
        raise ValueError("Incomplete or unexpected source records")
    records = []
    for spec in plan["sources"]:
        name = f"{spec['seed']}.json"
        rec = verified(out/"sources"/name, index["source_files"][name])
        if (any(rec[k] != v for k, v in spec.items()) or rec["checkpoint_sha256"] != plan["checkpoint_sha256"]
                or rec["controller_version"] != plan["controller"] or rec["actor_weight"] is not None
                or [e["intervention"] for e in rec["events"]] != [handoffs.IMMEDIATE, handoffs.WAIT, "reserve"]):
            raise ValueError("Physical run changed")
        records.append(rec)
    rows, unavailable, groups, _ = join(records)
    if len(groups) != 16 or len(rows) + len(unavailable) != 16*3*5:
        raise ValueError("Missing candidate or development source")
    controller = ensure_fleet_execution_controller(TrainedCourseController(actor))
    models = dict(motion=MotionProxy())
    for name, folder in (("original", archive/"fit-trained"), ("expanded", fit/"expanded"),
                         ("conditional", fit/"conditional")):
        model = load_estimator(folder/"model.json", controller_hash=plan["checkpoint_sha256"],
                               controller=controller.version, actor_weight=controller.weight)
        if model.source_groups.intersection(groups):
            raise ValueError("Training or calibration source overlap")
        models[name] = model

    events, metrics = [], {}
    for rec in records:
        for event in rec["events"]:
            tag, trials = event["intervention"], event["rows"]
            options = [r["candidate"] for r in trials + event["unavailable"]]
            if sorted(options) != sorted(plan["candidates"][tag]):
                raise ValueError("Undeclared or lost intervention")
            report = dict(source_group=rec["source_group"], seed=rec["seed"], intervention=tag,
                          arm=rec["arm"], deadline_s=rec["horizon_s"], state_id=event.get("state_id"),
                          target_id=event.get("target_id"), time_s=event.get("time_s"),
                          candidates=len(trials), unavailable=event["unavailable"], scores={})
            events.append(report)
            if not trials:
                continue
            state, _ = restore(rec, event, controller)
            cfg = state["config"]
            if (cfg.get("safety_projection", "reactive") != "reactive" or not cfg["safety_enabled"]
                    or cfg["dt_sim"] != .05 or cfg["dt_control"] != .2):
                raise ValueError("Unexpected integration or projection")
            report.update(floor=cfg["p_min"], epsilon=cfg["epsilon_p"])
            for name, model in models.items():
                estimates = [estimate_current_efficacy(state, event["target_id"], r["members"], model)
                             for r in trials]
                report["scores"][name] = score(trials, estimates, floor=cfg["p_min"], epsilon=cfg["epsilon_p"])

    subsets = dict(all_rows=[e for e in events if e["candidates"]], choices=[e for e in events if e["candidates"]>1])
    for e in events:
        if e["candidates"]:
            subsets.setdefault(e["intervention"]+"/"+e["arm"], []).append(e)
    for label, subset in subsets.items():
        metrics[label] = {n: summarize([e["scores"][n] for e in subset]) for n in models}
    path = out/"events.jsonl"
    path.write_bytes(b"".join(map(canonical_json, events)))
    atomic_json(out/"summary.json", dict(script_sha256=file_sha256(__file__),
                scoring_sha256=file_sha256(ROOT/"scripts/check_crew_regret.py"),
                collection_sha256=trusted_collection, checkpoint_sha256=plan["checkpoint_sha256"],
                model_sha256={n: getattr(m, "digest", None) for n, m in models.items()},
                events_sha256=file_sha256(path), groups=len(groups), events=len(events), rows=len(rows),
                unavailable=Counter(r["reason"] for r in unavailable),
                observations=Counter(row["observation"] for row in rows),
                source_stops=Counter(r["source_stop"] for r in records),
                formal_evaluation=False, calibration_eligible=False, metrics=metrics))
    print(json.dumps(metrics["choices"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "fit", "out"):
        parser.add_argument("--"+k, type=Path, required=True)
    parser.add_argument("--score-only", metavar="COLLECTION_SHA256",
                        help="Recheck a locally collected archive using its known collection.json digest")
    args = parser.parse_args()
    digest = args.score_only
    if digest is None:
        collect(args.archive, args.out)
        digest = file_sha256(args.out/"collection.json")
    evaluate(args.archive, args.fit, args.out, digest)


if __name__ == "__main__":
    main()
