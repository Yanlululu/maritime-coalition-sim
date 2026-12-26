"""Reconcile train traces, both actors and paired physical development logs.

Use the files produced by train_course.py and check_trained_course.py. Times
are paired only if both missions finished safely. This audit does not evaluate
a holdout, choose an actor or infer convergence from training loss.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control.trained_course import CONTRACT, TrainedCourseController
from data.records import atomic_json, file_sha256
from env.dynamics import to_thrust
from env.scenarios import canonical_bytes
from env.thesis import generate_batch
from scripts.check_trained_course import _ImitationComparison
from scripts.train_course import actor_hash, source


def check(ok, context):
    if not ok:
        raise ValueError(f"Course evidence mismatch at {context}")


def read(path):
    return json.loads(path.read_bytes())


def digest(scene):
    return sha256(canonical_bytes(scene)).hexdigest()


def training(path):
    plan = read(path/"plan.json")
    stats = read(path/"summary.json")
    rows = [json.loads(x) for x in (path/"episodes.jsonl").read_bytes().splitlines()]
    updates = read(path/"updates.json")
    imitation = read(path/"imitation.json")
    record = torch.load(path/"actor.pt", map_location="cpu", weights_only=True)
    check(record["plan_sha256"] == file_sha256(path/"plan.json") and plan["contract"] == CONTRACT,
          "training plan")
    check(file_sha256(path/"actor.pt") == stats["checkpoint_sha256"], "checkpoint")
    actors = {"imitation": _ImitationComparison(path/"imitation.pt"),
              "sac": TrainedCourseController(path/"actor.pt")}
    original, final = [p.actor for p in actors.values()]
    check(actor_hash(original) == stats["after_bc"] and actor_hash(final) == stats["final_actor"],
          "weight fingerprints")
    drift = {}
    for head in ("mean", "adapter"):
        change = getattr(final, head).weight - getattr(original, head).weight
        drift[head] = torch.linalg.vector_norm(change).item()
    check(min(drift.values()) > 0., "Decision and Adapter weights")
    n = plan["teacher_episodes"]
    check(len(rows) == n+plan["episodes"] == len(plan["sources"]), "episode count")
    for i, row in enumerate(rows):
        scene = source(i)
        check(scene["split"] == "train" and scene["id"] == row["id"] == plan["sources"][i]["id"]
              and digest(scene) == plan["sources"][i]["sha256"]
              and row["phase"] == ("teacher" if i < n else "sac")
              and row["idle"]+row["active"] == scene["n_usv"]*row["controls"], scene["id"])
    check(sum(r["active"] for r in rows[:n]) == imitation["rows"]
          and len(imitation["trace"]) == record["bc_updates"] == plan["teacher_updates"], "imitation")
    check(sum(r["active"] for r in rows[n:]) == stats["active_insertions"]
          and sum(r["controls"] for r in rows[n:]) == stats["controls"], "SAC replay")
    check(len(updates) == stats["updates"] == record["updates"] == rows[-1]["sac_updates"]
          and [u["step"] for u in updates] == [i for i in range(max(plan["warmup_controls"],1), stats["controls"]+1)
                                              if i % plan["update_period"] == 0], "optimizer steps")
    means = {k: float(np.mean([r[k] for r in updates]))
             for k in ("critic_loss","decision_gradient_norm","adapter_gradient_norm","deterministic_theta_mean")}
    check(min(means[k] for k in ("decision_gradient_norm","adapter_gradient_norm")) > 0., "gradients")
    stages = {}
    for label, phase in (("teacher", rows[:n]), ("sac", rows[n:])):
        totals = {k: sum(row[k] for row in phase) for k in
                  ("controls","active","idle","physical_steps","confirmations","targets","projected","active_reward_sum")}
        stages[label] = dict(**totals, active_reward_mean=totals["active_reward_sum"]/totals["active"],
                             outcomes=Counter(row["terminal"] for row in phase))
    # Report later edits to the working tree separately from the archived weights.
    changed = [name for name,h in plan["code"].items() if file_sha256(ROOT/name) != h]
    return actors, dict(**stats, train_plan=record["plan_sha256"], train_phases=stages,
                       changed_code=changed, bc_updates=record["bc_updates"], mean_update=means,
                       weight_change_l2=drift, files={f.name:file_sha256(f) for f in sorted(path.glob("*")) if f.is_file()})


def verify_trace(row, path):
    check(file_sha256(path) == row["raw_sha256"], path)
    with np.load(path, allow_pickle=False) as z:
        active = z["assignments"] >= 0
        theta, rule, decision = z["theta"], z["rule"], z["decision"]
        expected = (1.-theta)*rule + theta*decision
        raw, applied = z["raw"], z["applied"]
        projected = (np.abs(raw-applied)>1e-8).any(axis=-1)
        check(len(active) == row["controls"] and active.sum() == row["active"]
              and (~active).sum() == row["idle"] and (np.diff(z["time"])>0).all(), "active times")
        check(np.array_equal(expected[active], raw[active]) and np.array_equal(z["thrust"], to_thrust(applied))
              and projected.sum() == row["activated_safety"], "fusion and safety")
        check(row["mean_active_reward"] == z["reward"][active].mean()
              and row["mean_weight"] == theta[active].mean()
              and row["decision_rule_mae"] == np.abs(decision-rule)[active].mean()
              and row["applied_rule_mae"] == np.abs(applied-rule)[active].mean(), "reward and actions")
        return int((projected & active).sum())


def audit(train, imitation, sac):
    actors, training_log = training(train)
    scenes = [generate_batch(n,m,offset+i,split="dev",deadline=210.)
              for n,m,offset in ((6,3,0),(9,4,100)) for i in range(4)]
    development, paired = {}, [dict(scene=s["id"]) for s in scenes]
    for stage, path in (("imitation",imitation), ("sac",sac)):
        stats = read(path/"summary.json")
        plan = read(path/"plan.json")
        model = train/("imitation.pt" if stage=="imitation" else "actor.pt")
        check(stats["plan_sha256"] == file_sha256(path/"plan.json") and plan["stage"] == stage
              and plan["train_plan"] == training_log["train_plan"] and plan["actor"] == actor_hash(actors[stage].actor)
              and plan["checkpoint_sha256"] == file_sha256(model), stage)
        rows = stats["cases"]
        check(len(rows) == len(scenes) and rows[0]["verified_collector_replay"]
              and plan["scene_digests"] == {s["id"]:digest(s) for s in scenes}, "paired scenes")
        projections = 0
        for data, row, scene in zip(paired, rows, scenes):
            check(data["scene"] == row["scene"] and row["seed"] == scene["seed"], stage)
            projections += verify_trace(row, path/(str(row["seed"])+".npz"))
            data[stage] = dict(outcome=row["terminal"], confirmed=row["confirmed"],
                               safe_seconds=row["elapsed_s"] if row["terminal"]=="safe_success" else None)
        totals = {k:sum(r[k] for r in rows) for k in ("active","idle","confirmed","targets","activated_safety")}
        check(totals["confirmed"] == stats["confirmed"] and totals["targets"] == stats["targets"]
              and Counter(r["terminal"] for r in rows) == stats["outcomes"], "outcome totals")
        means = {k:sum(r[k]*r["active"] for r in rows)/totals["active"]
                 for k in ("mean_active_reward","mean_weight","decision_rule_mae","applied_rule_mae")}
        development[stage] = dict(**totals, **means, projected_active=projections,
                                  summary_sha256=file_sha256(path/"summary.json"),
                                  outcomes=Counter(r["terminal"] for r in rows))
    delta = [d["sac"]["safe_seconds"]-d["imitation"]["safe_seconds"] for d in paired
             if all(d[k]["safe_seconds"] is not None for k in actors)]
    return dict(training=training_log, development=development, paired=paired,
                both_safe=len(delta), mean_sac_minus_imitation_s=float(np.mean(delta)) if delta else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("training","imitation","sac","out"):
        p.add_argument("--"+flag, required=True, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    report = audit(args.training, args.imitation, args.sac)
    atomic_json(args.out, report)
    print(json.dumps(report, indent=2))
