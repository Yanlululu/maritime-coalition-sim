"""Create small, auditable development tables from the unmodified raw runs."""
from collections import Counter
import json
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[1] / "usv_marine_monitoring_base"
sys.path.insert(0, str(BASE))
from data.records import decode_snapshot, snapshot_hash, file_sha256
from scripts.collect_thesis_events import summarize
from scripts.enumerate_thesis_configs import contrasts


def read(path):
    return json.loads(path.read_bytes())


def require(check, message):
    if not check:
        raise ValueError(message)


def compact(rows):
    # One row per decision. Keep the provenance and labels even for censored trials.
    keys = ("source_group", "state_id", "event", "time_s", "target_id", "members", "candidate",
            "action", "just_released", "external_active", "observation", "observed_s",
            "safe_confirmation", "conditional_time_s", "censored")
    result = []
    for r in rows:
        success, remaining = r["safe_confirmation"], r["conditional_time_s"]
        require((success is None) == r["censored"], "Censoring mismatch")
        if success is True:
            require(r["observation"] == "confirmed" and r["completion_s"] <= r["deadline_s"] + 1e-8
                    and remaining == r["completion_s"] - r["time_s"] and remaining >= 0, "Time mismatch")
        else:
            require(remaining is None and r["completion_s"] is None, "Fabricated completion")
        result.append({k:r[k] for k in keys})
    return result


def event_tables(root):
    used, tables = set(), {}
    for split in ("train","dev"):
        p = root / split
        batches = []
        saved = read(p/"summary.json")
        require(file_sha256(p/"plan.json") == saved["plan_sha256"], "Plan mismatch")
        for path in sorted((p/"sources").glob("*.json")):
            require(file_sha256(path) == saved["source_files"][path.name], "Source mismatch")
            batch = read(path)
            require(batch["split"] == split and batch["source_group"] not in used, "Source split overlap")
            used.add(batch["source_group"])
            batches.append(batch)
        observed = json.loads(json.dumps(summarize(batches)))
        require(all(saved[k]==v for k,v in observed.items()), "Count mismatch")
        rows = []
        for batch in batches:
            for e in batch["events"]:
                require(snapshot_hash(decode_snapshot(e["snapshot"])) == e["state_id"], "Stale snapshot")
                rows.extend(dict(r, state_id=e["state_id"], source_group=batch["source_group"],
                                 event=e["event"]) for r in e["rows"])
        tables[split] = dict(counts=saved, decisions=compact(rows))
    p = root/"relay"
    saved = read(p/"summary.json")
    require(file_sha256(p/"rows.jsonl") == saved["rows_sha256"] and
            file_sha256(p/"plan.json") == saved["plan_sha256"], "Relay source mismatch")
    rows = [json.loads(line) for line in (p/"rows.jsonl").read_bytes().splitlines()]
    require(len(rows)==saved["rows"] and Counter(r["observation"] for r in rows)==saved["outcomes"],
            "Missing relay alternatives")
    tables["controlled_relay"] = dict(counts=saved, decisions=compact(dict(r,event="release") for r in rows))
    return tables


def grid_table(root):
    # Post-hoc sequential baselines use the same tie order as the preregistered grid.
    records = read(root/"records.json")
    results = []
    for case in records:
        if not case["available"]:
            continue
        path = root/"futures"/(case["key"]+".json")
        require(file_sha256(path)==case["raw_sha256"] and case["repeat_exact"], "Grid mismatch")
        rows = read(path)["candidates"]
        arms = contrasts(rows, case["arms"]["reference"]["pi"])["arms"]
        require(json.loads(json.dumps(arms)) == case["arms"], "Choice mismatch")
        opt = arms["joint"]["J"]
        first_pi = min(r["J"] for r in rows if tuple(r["pi"])==arms["pi_only"]["pi"])
        first_lambda = min(r["J"] for r in rows if tuple(r["lambdas"])==arms["lambda_only"]["lambdas"])
        results.append(dict(key=case["key"], reference_rank=arms["reference"]["rank"],
            best_J=opt, pi_first_gap=first_pi-opt, lambda_first_gap=first_lambda-opt,
            rows=[[r[k] for k in ("pi","lambdas","J","hold_resets","guard_interventions","penalty")]
                  for r in rows]))
    return dict(scope="Post-hoc descriptive within-grid analysis, not online prediction.",
        row_columns=["pi","lambdas","J","hold_resets","guard_interventions","penalty"],
        planned=len(records), observed=len(results),
        pi_first_at_min=sum(r["pi_first_gap"]<=1e-9 for r in results),
        lambda_first_at_min=sum(r["lambda_first_gap"]<=1e-9 for r in results), grids=results)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    tables = dict(grid=grid_table(a.grid), **event_tables(a.events))
    a.out.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        (a.out/(name+".json")).write_text(json.dumps(table, ensure_ascii=False, allow_nan=False,
            separators=(",", ":"))+"\n", encoding="utf-8")
