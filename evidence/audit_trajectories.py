"""Attribute the 96 historical averaged-policy terminations to recorded events and frames."""
from collections import Counter
from hashlib import sha256
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "usv_marine_monitoring_base"))
from diagnose_development import development_scenes, select_rows, check_grid
from data.thesis_protocol import collision_context


def phase(confirmed, started, peak, hold, resets):
    if confirmed:
        return "confirmed"
    if not started:
        return "not_dispatched"
    if resets > 0:
        return "hold_interrupted"
    if hold > 0:
        return "hold_incomplete"
    if peak < 3:
        return "fewer_than_three_in_ring"
    return "angular_coverage_shortfall"


def audit(root):
    # Read expected hashes from the original published inventory, not a new
    # unverified summary. The archive filenames are also in the episode table.
    import gzip
    manifest = json.loads((HERE.parent / "recovery/snapshot.json").read_bytes())
    inv = next(g for g in manifest["groups"] if g["name"] == "server")["inventory"]
    src = (root / inv["name"]).read_bytes()
    if sha256(src).hexdigest() != inv["sha256"]:
        raise ValueError("Inventory mismatch")
    entries = {r["path"]:r.get("sha256") for r in json.loads(gzip.decompress(src))["entries"]}
    rows = select_rows(700000)
    check_grid(rows, development_scenes())
    result, collision_counts, stages, timeout_stages = [], Counter(), Counter(), Counter()
    for row in rows:
        if row["kind"] != "multi":
            continue
        rel = Path("usv_foundation_v12/results/v12") / row["source_file"]
        paths = [rel.with_suffix(s) for s in (".json", ".events.jsonl", ".npz")]
        for p in paths:
            if sha256((root/p).read_bytes()).hexdigest() != entries[p.as_posix()]:
                raise ValueError(f"Historical evidence changed: {p}")
        r = json.loads((root/rel).read_bytes())
        if (r["reason"] != row["terminal_reason"] or r["scene_sha256"] != row["scene_sha256"]
                or r["method"] != row["method"] or r["trained_seed"] != int(row["training_seed"])):
            raise ValueError(f"Episode mismatch: {rel}")
        events = [json.loads(line) for line in (root/paths[1]).read_bytes().splitlines()]
        starts, releases, reuses = {}, {}, []
        for e in events:
            if e["kind"] in ("task_started", "task_reinforced"):
                starts.setdefault(e["target_id"], e["time"])
                for i in e["members"]:
                    if i in releases:
                        reuses.append((i,releases[i],e["time"],e["target_id"]))
            if e["kind"] == "usvs_released":
                releases.update(dict.fromkeys(e["members"], e["time"]))
        with np.load(root/paths[2], allow_pickle=False) as z:
            collision = json.loads(z["terminal_collision"].item())
            if (collision != r["terminal_collision"] or abs(z["time"][-1] - r["elapsed_s"]) > 1e-7
                    or z["hold_reset_counts"][-1].tolist() != r["hold_reset_counts"]):
                raise ValueError(f"Contradictory terminal evidence: {rel}")
            assignments = z["assignments"][-1]
            context = collision_context(collision, assignments)
            if context:
                collision_counts[context] += 1
            times, holds, counts = z["time"], z["hold"], z["valid_counts"]
            details = []
            for j in range(r["n_targets"]):
                peak = int(counts[:, j].max())
                hold = float(holds[:, j].max())
                resets = r["hold_reset_counts"][j]
                status = phase(z["confirmed"][-1,j], j in starts, peak, hold, resets)
                stages[status] += 1
                if r["reason"] == "timeout":
                    timeout_stages[status] += 1
                details.append(dict(task=j, start_s=starts.get(j), peak_valid=peak, peak_hold_s=hold,
                                    resets=resets, stage=status, peak_valid_at_s=float(times[counts[:,j].argmax()])))
            result.append(dict(source=row["source_file"], scene=r["scene_id"], method=r["method"],
                               seed=r["trained_seed"], reason=r["reason"], elapsed_s=r["elapsed_s"],
                               collision=context, contact=collision, tasks=details, reuse=reuses,
                               confirmed=r["confirmed_count"], interventions=r["safety_interventions"]))
    summary = dict(scope="Archived attempt003 actor_mean5 700k, development only",
                   episodes=len(result), verified_files=3*len(result), inventory_sha256=inv["sha256"],
                   collisions=collision_counts, stages_at_stop=stages, stages_in_timeout_batches=timeout_stages,
                   partial_completion=sum(r["confirmed"]>0 for r in result),
                   failed_after_actual_reuse=sum(bool(r["reuse"]) for r in result),
                   timeouts_after_actual_reuse=sum(bool(r["reuse"]) and r["reason"]=="timeout" for r in result))
    return summary, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary, cases = audit(args.root)
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out / "historical.json").write_text(json.dumps(summary, indent=2)+"\n")
    (args.out / "historical_cases.jsonl").write_text("".join(json.dumps(c, sort_keys=True)+"\n" for c in cases))
    print(json.dumps(summary))
