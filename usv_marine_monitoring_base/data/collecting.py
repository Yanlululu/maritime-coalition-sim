"""Shared collection plumbing; labels are produced only by real World steps."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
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
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    definition = dict(definition)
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
    if path.exists() and json.loads(path.read_text(encoding="utf-8"))["fingerprint"] != digest:
        raise FileExistsError("collection directory belongs to a different data definition")
    atomic_json(path, {"schema": "usv-collection-manifest-v1", "definition": definition,
                       "fingerprint": digest, "label_origin": "real closed-loop physical futures"})
    return digest, definition["checkpoint_sha256"]


def save_snapshot(path, scene, state, global_state):
    atomic_json(path, {"schema": "usv-exact-snapshot-v1", "scene": scene,
                       "global_state": global_state, "snapshot": encode_snapshot(state)})


def completed_sample(out, name, fingerprint):
    marker = Path(out) / "samples" / (name + ".complete.json")
    if not marker.exists():
        return None
    record = json.loads(marker.read_text(encoding="utf-8"))
    if record["fingerprint"] != fingerprint:
        raise FileExistsError(f"incompatible completed sample: {marker}")
    path = Path(out) / record["records"]
    if not path.is_file() or file_sha256(path) != record["sha256"]:
        raise ValueError(f"completed collection sample is damaged: {path}")
    return record


def finish_sample(out, name, fingerprint, records, status="collected", details=None):
    out = Path(out)
    relative = "samples/" + name + ".jsonl"
    path = out / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_bytes(b"".join(canonical_json(row) for row in records))
    os.replace(temp, path)
    record = {"fingerprint": fingerprint, "records": relative, "count": len(records),
              "sha256": file_sha256(path), "status": status, "details": details or {}}
    atomic_json(out / "samples" / (name + ".complete.json"), record)
    return record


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
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    fingerprint = manifest["fingerprint"]
    records = []
    for marker in sorted((out / "samples").glob("*.complete.json")):
        name = marker.name.removesuffix(".complete.json")
        records.append(completed_sample(out, name, fingerprint))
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
               "dataset_sha256": file_sha256(target), "samples": records}
    atomic_json(out / "collection_summary.json", summary)
    return summary
