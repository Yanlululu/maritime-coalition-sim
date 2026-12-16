"""Shared collection plumbing; labels are produced only by real World steps."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

from .records import atomic_json, canonical_json, encode_snapshot, file_sha256, implementation_fingerprint


def worker_init():
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def prepare_collection(out, definition, checkpoint):
    from scheduling.execution import EXECUTION_POLICY_VERSION
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    definition = dict(definition)
    count = definition.get("states")
    if type(count) is not int or count < 1:
        raise ValueError("collection must declare its full prospective state count")
    definition["attempt_contract"] = {
        "version": 2, "state_ids": [f"state-{i:06d}" for i in range(count)],
        "candidate_plan_required": definition["schema"] == "usv-ch4-rollout-v1"}
    definition["execution_policy"] = EXECUTION_POLICY_VERSION
    definition["checkpoint_sha256"] = file_sha256(checkpoint) if checkpoint else None
    definition["implementation"] = implementation_fingerprint(Path(__file__).resolve().parents[1])
    if checkpoint:
        from control.sac import read_checkpoint
        saved = read_checkpoint(checkpoint)
        updates = int(saved.get("training", {}).get("updates", 0))
        if updates < 1:
            raise ValueError("learned data collection requires a checkpoint with real SAC updates")
        definition["training"] = {"seed": saved.get("config", {}).get("seed"),
                                  "baseline": saved.get("config", {}).get("baseline", "ARBoids"),
                                  "sac_updates": updates}
    digest = hashlib.sha256(canonical_json(definition)).hexdigest()
    path = out / "manifest.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous.get("fingerprint") != digest or canonical_json(previous.get("definition")) != canonical_json(definition):
            raise FileExistsError("collection directory belongs to a different data definition")
    else:
        if any((out / name).exists() for name in
               ("samples", "plans", "snapshots", "unavailable", "dataset.jsonl", "collection_summary.json")):
            raise FileExistsError("cannot reconstruct a missing prospective manifest from existing collection artifacts")
        atomic_json(path, {"schema": "usv-collection-manifest-v1", "definition": definition,
                           "fingerprint": digest, "label_origin": "real closed-loop physical futures"})
    return digest, definition["checkpoint_sha256"]


def _contract(out, fingerprint=None):
    manifest = json.loads((Path(out) / "manifest.json").read_text(encoding="utf-8"))
    definition = manifest["definition"]
    digest = hashlib.sha256(canonical_json(definition)).hexdigest()
    contract = definition.get("attempt_contract", {})
    count = definition.get("states")
    if (digest != manifest["fingerprint"] or (fingerprint is not None and digest != fingerprint) or
            contract.get("version") != 2 or type(count) is not int or count < 1 or
            contract.get("state_ids") != [f"state-{i:06d}" for i in range(count)] or
            contract.get("candidate_plan_required") != (definition["schema"] == "usv-ch4-rollout-v1")):
        raise ValueError("missing/inconsistent prospective attempt contract; legacy results cannot be silently upgraded")
    return manifest, contract


def _candidate_identity(row):
    return canonical_json({key: row[key] for key in ("pi", "lambdas", "horizon_H_s")})


def declare_candidate_plan(out, name, fingerprint, state_hash, candidates):
    """Persist the complete Ch4 grid before any rollout; resume never rewrites it."""
    out = Path(out)
    _, contract = _contract(out, fingerprint)
    if name not in contract["state_ids"] or not contract["candidate_plan_required"]:
        raise ValueError("candidate plan is outside the declared Ch4 attempt population")
    candidates = [{key: item[key] for key in ("pi", "lambdas", "horizon_H_s")} for item in candidates]
    if not candidates or len({_candidate_identity(item) for item in candidates}) != len(candidates):
        raise ValueError("candidate plan must be nonempty and contain each configuration exactly once")
    plan = {"schema": "usv-ch4-candidate-plan-v1", "fingerprint": fingerprint,
            "state_id": name, "state_hash_before": state_hash, "candidates": candidates}
    relative = f"plans/{name}.json"
    path = out / relative
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != plan:
            raise ValueError("resume candidate plan differs from the immutable pre-rollout plan")
    else:
        if any((out / "samples" / (name + suffix)).exists() for suffix in (".jsonl", ".complete.json")):
            raise ValueError("cannot reconstruct a missing candidate plan from existing outcomes")
        atomic_json(path, plan)
    return {"candidate_plan": relative, "candidate_plan_sha256": file_sha256(path)}


def _validate_sample(out, name, fingerprint, records, status, details):
    _, contract = _contract(out, fingerprint)
    if name not in contract["state_ids"]:
        raise ValueError("sample ID is outside the prospective attempt contract")
    if any(row.get("state_id") != name or row.get("run_fingerprint") != fingerprint for row in records):
        raise ValueError("sample rows have inconsistent state/collection identities")
    if status == "collected":
        if not contract["candidate_plan_required"]:
            if len(records) != 1:
                raise ValueError("a collected Ch5 attempt must have exactly one label")
            return {}
        relative = f"plans/{name}.json"
        path = Path(out) / relative
        if not path.is_file():
            raise ValueError("collected Ch4 state lacks its pre-rollout candidate plan")
        plan = json.loads(path.read_text(encoding="utf-8"))
        digest = file_sha256(path)
        if (plan.get("schema") != "usv-ch4-candidate-plan-v1" or plan.get("fingerprint") != fingerprint or
                plan.get("state_id") != name or not plan.get("candidates")):
            raise ValueError("invalid pre-rollout candidate plan identity")
        expected = Counter(_candidate_identity(row) for row in plan["candidates"])
        if any(n != 1 for n in expected.values()) or Counter(_candidate_identity(row) for row in records) != expected:
            raise ValueError("Ch4 outcomes do not match the complete pre-rollout candidate set")
        if any(row.get("state_hash_before") != plan["state_hash_before"] or
               row.get("candidate_plan") != relative or row.get("candidate_plan_sha256") != digest for row in records):
            raise ValueError("Ch4 outcome is not bound to its original snapshot/candidate plan")
        return {"candidate_plan": relative, "candidate_plan_sha256": digest}
    allowed = "unavailable_before_snapshot" if contract["candidate_plan_required"] else "unavailable"
    field = "terminal_snapshot" if contract["candidate_plan_required"] else "trajectory"
    if status != allowed or records:
        raise ValueError("unavailable attempts cannot retain outcome labels or unknown status")
    evidence = Path(out) / details.get(field, "__missing__")
    if not evidence.is_file() or file_sha256(evidence) != details.get(field + "_sha256"):
        raise ValueError("unavailable attempt lacks retained terminal evidence")
    if contract["candidate_plan_required"] and (Path(out) / f"plans/{name}.json").exists():
        raise ValueError("a state with a pre-rollout candidate plan cannot be reclassified unavailable")
    return {}


def save_snapshot(path, scene, state, global_state):
    atomic_json(path, {"schema": "usv-exact-snapshot-v1", "scene": scene,
                       "global_state": global_state, "snapshot": encode_snapshot(state)})


def completed_sample(out, name, fingerprint):
    _contract(out, fingerprint)
    marker = Path(out) / "samples" / (name + ".complete.json")
    if not marker.exists():
        return None
    record = json.loads(marker.read_text(encoding="utf-8"))
    if record["fingerprint"] != fingerprint:
        raise FileExistsError(f"incompatible completed sample: {marker}")
    if record["records"] != f"samples/{name}.jsonl":
        raise ValueError("completion marker points to a different state")
    path = Path(out) / record["records"]
    if not path.is_file() or file_sha256(path) != record["sha256"]:
        raise ValueError(f"completed collection sample is damaged: {path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if record["count"] != len(rows):
        raise ValueError("completion marker count differs from its actual rows")
    plan = _validate_sample(out, name, fingerprint, rows, record["status"], record.get("details", {}))
    if any(record.get(key) != value for key, value in plan.items()):
        raise ValueError("completion marker is not bound to the pre-rollout candidate plan")
    return record


def finish_sample(out, name, fingerprint, records, status="collected", details=None):
    out = Path(out)
    details = details or {}
    plan = _validate_sample(out, name, fingerprint, records, status, details)
    relative = "samples/" + name + ".jsonl"
    path = out / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_bytes(b"".join(canonical_json(row) for row in records))
    os.replace(temp, path)
    record = {"fingerprint": fingerprint, "records": relative, "count": len(records),
              "sha256": file_sha256(path), "status": status, "details": details, **plan}
    atomic_json(out / "samples" / (name + ".complete.json"), record)
    return record


def collection_integrity(out, *, require_complete=False, verify_aggregate=False):
    """Reconcile actual immutable markers with the prospective population, not claims."""
    out = Path(out)
    manifest, contract = _contract(out)
    expected = set(contract["state_ids"])
    paths = sorted((out / "samples").glob("*.complete.json"))
    actual = {path.name.removesuffix(".complete.json") for path in paths}
    if actual - expected:
        raise ValueError("completion markers contain undeclared state IDs")
    markers = [completed_sample(out, name, manifest["fingerprint"]) for name in sorted(actual)]
    missing = sorted(expected - actual)
    accounting = {"version": 2, "complete": not missing, "expected_states": len(expected),
                  "completed_states": len(actual), "missing_state_ids": missing}
    if require_complete and missing:
        raise ValueError(f"collection is incomplete: {len(missing)} planned attempts missing ({missing[:5]})")
    if verify_aggregate:
        summary = json.loads((out / "collection_summary.json").read_text(encoding="utf-8"))
        digest = hashlib.sha256()
        for marker in markers:
            with (out / marker["records"]).open("rb") as stream:
                for block in iter(lambda: stream.read(1 << 20), b""):
                    digest.update(block)
        if (summary.get("samples") != markers or summary.get("attempt_accounting") != accounting or
                summary.get("states") != len(markers) or summary.get("labels") != sum(m["count"] for m in markers) or
                summary.get("skipped_states") != sum(m["status"] != "collected" for m in markers) or
                summary.get("dataset_sha256") != digest.hexdigest() or file_sha256(out / "dataset.jsonl") != digest.hexdigest()):
            raise ValueError("aggregate does not equal the full retained, plan-validated completion ledger")
    return accounting, markers


def collect_jobs(worker, jobs, workers, out):
    if workers < 1:
        raise ValueError("workers must be positive")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    records = []
    if workers == 1:
        worker_init()
        for job in jobs:
            records.append(worker(job))
            print(json.dumps({"completed_states": len(records), "total_states": len(jobs),
                              "labels": sum(r["count"] for r in records)}), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=worker_init) as pool:
            futures = [pool.submit(worker, job) for job in jobs]
            for future in as_completed(futures):
                records.append(future.result())
                print(json.dumps({"completed_states": len(records), "total_states": len(jobs),
                                  "labels": sum(r["count"] for r in records)}), flush=True)
    out = Path(out)
    # Every shard shares one immutable definition, but owns disjoint state IDs.
    # Rebuild the aggregate from all atomically completed samples, not only the
    # states assigned to the current process. A final merge-only invocation is
    # safe after simultaneous shards finish.
    accounting, records = collection_integrity(out)
    target = out / "dataset.jsonl"
    temp = out / f"dataset.jsonl.{os.getpid()}.tmp"
    with temp.open("wb") as stream:
        for record in sorted(records, key=lambda r: r["records"]):
            with (out / record["records"]).open("rb") as source:
                for block in iter(lambda: source.read(1 << 20), b""):
                    stream.write(block)
    os.replace(temp, target)
    summary = {"states": len(records), "labels": sum(r["count"] for r in records),
               "skipped_states": sum(r["status"] != "collected" for r in records),
               "dataset_sha256": file_sha256(target), "samples": records, "attempt_accounting": accounting}
    atomic_json(out / "collection_summary.json", summary)
    return summary
