"""Reconstruct the paused research system from GitHub, including independent byte checks."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import zipfile

from get_assets import download, require, valid, TAG, REPO
from storage import restore_group, restore_history, source_checkout, ensure_dir, check_import_trees


def resource(name):
    base = Path(__file__).parent
    if base.is_file():
        with zipfile.ZipFile(base) as archive:
            return archive.read(name)
    return (base / name).read_bytes()


def probe(root, reference):
    runtime = root / "runtime"
    project = root / "server/usv_foundation_v12"
    results = []
    for attempt in ("002", "003"):
        with tempfile.TemporaryDirectory() as t:
            script = Path(t) / "probe.py"
            script.write_bytes(resource("probe.py"))
            env = {"PATH": str(runtime / "bin") + ":/usr/bin:/bin", "LD_LIBRARY_PATH": str(runtime / "lib"),
                   "HOME": t, "TMPDIR": t, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                   "MKL_NUM_THREADS": "1", "MPLBACKEND": "Agg", "CUDA_VISIBLE_DEVICES": ""}
            run = subprocess.run([str(runtime / "bin/python3.12"), "-I", "-B", str(script), str(project), attempt],
                                 cwd=t, env=env, text=True, capture_output=True)
            if run.returncode:
                print(run.stderr[-1500:], file=sys.stderr)
                raise RuntimeError("Offline runtime did not load attempt " + attempt)
            current = json.loads(run.stdout.strip().splitlines()[-1])
            baseline = reference[attempt]
            for key in ("packages", "python", "torch"):
                require(current[key] == baseline[key], "Runtime identity mismatch")
            observed = current["checkpoints"]
            require(len(observed) == len(baseline["checkpoints"]), "Missing model")
            for row, expected in zip(observed, baseline["checkpoints"]):
                # Floating-point inference on different CPUs may vary by a few ulps.
                fields = set(expected) - {"deterministic_action_sha256"}
                require(all(row[k] == expected[k] for k in fields), "Checkpoint metadata mismatch")
                row["same_action_bytes_as_source_cpu"] = (
                    row["deterministic_action_sha256"] == expected["deterministic_action_sha256"])
            print("CPU probe OK", attempt, [(r["policy"], r["seed"], r["step"]) for r in observed], flush=True)
            results.append(current)
    return results


def write_json(target, obj):
    with tempfile.NamedTemporaryFile(mode="w", dir=target.parent, encoding="utf-8", delete=False) as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    os.replace(f.name, target)


def test_volume(parent):
    with tempfile.TemporaryDirectory(dir=parent) as folder:
        folder = Path(folder)
        first = folder / "Utils"
        second = folder / "utils"
        first.write_bytes(b"case")
        require(not second.exists(), "Use a case-sensitive Linux filesystem (WSL2 under $HOME, not /mnt/c)")
        second.symlink_to("Utils")
        os.link(first, folder / "hardlink")
        require(second.read_bytes() == b"case", "Filesystem lacks links")


def execute(args):
    raw = resource("snapshot.json")
    m = json.loads(raw)
    require(m["format"] == "usv-restore-v1" and m["repository"] == REPO and m["tag"] == TAG, "Wrong recovery index")
    signature = hashlib.sha256(raw).hexdigest()
    root = args.dest.expanduser().absolute()
    cache = (args.cache.expanduser().absolute() if args.cache else root.parent / (root.name + ".downloads"))
    history_cache = args.history_cache.expanduser().absolute() if args.history_cache else cache
    require(not root.is_symlink() and not cache.is_symlink() and root.resolve() != cache.resolve(), "Invalid destination")
    require(not history_cache.is_symlink() and root.resolve() != history_cache.resolve(), "Invalid history cache")
    require(not (args.core_only and args.rehydrate), "Rehydration needs the history")
    require(not (args.download_only and args.verify_only), "Select download or verification")
    if not args.download_only:
        require(sys.platform.startswith("linux") and platform.machine() in ("x86_64", "amd64"),
                "Restore under Linux x86-64 or WSL2. Download-only works on other platforms.")
        require(shutil.which("git"), "Git is needed for the offline checkout")
        if args.verify_only:
            require(root.is_dir(), "No recovered directory")
        else:
            ensure_dir(root)
            test_volume(root)
        state = root / ".recovery"
        marker = state / "index.sha256"
        if any(root.iterdir()):
            require(not state.is_symlink() and marker.is_file() and not marker.is_symlink()
                    and marker.read_text().strip() == signature, "Use an empty folder or the same interrupted recovery")
        else:
            require(not args.verify_only, "Empty destination")
            ensure_dir(state)
            marker.write_text(signature + "\n")
            (state / "snapshot.json").write_bytes(raw)
    rows, indexes, legacy, prior = [], [], [], []
    for group in m["groups"]:
        indexes.append((cache, group["inventory"]))
        rows.extend([group["inventory"], *group["parts"]])
    if not args.core_only:
        for old in m["history"]:
            indexes.append((history_cache, old["index"]))
            legacy.extend([old["index"], *old["volumes"]])
    if args.include_prior:
        prior = [(cache / "prior" / old["tag"], old["assets"]) for old in m["prior_releases"]]
    all_rows = rows + legacy
    require(len(all_rows) == len({r["name"] for r in all_rows}), "Unexpected asset name collision")
    batches = [(cache, rows)] + ([(history_cache, legacy)] if legacy else []) + prior
    print("Snapshot", m["tag"], "release assets", sum(len(v) for _, v in batches),
          "bytes", sum(r["size"] for _, v in batches for r in v), flush=True)
    if not args.verify_only:
        for folder, entries in batches:
            if not args.offline:
                download(entries, folder, args.jobs)
            else:
                for desc in entries:
                    require(valid(folder / desc["name"], desc), "Offline asset missing or invalid " + desc["name"])
        if args.download_only:
            print("Verified downloads in", cache)
            return
        ensure_dir(state / "indexes")
        for folder, row in indexes:
            dst = state / "indexes" / row["name"]
            if not dst.exists():
                with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False) as tmp:
                    with (folder / row["name"]).open("rb") as f:
                        shutil.copyfileobj(f, tmp)
                os.replace(tmp.name, dst)
            require(valid(dst, row), "Index did not round-trip")
    else:
        cache = state / "indexes"
        history_cache = cache
    report = {"format": "usv-restored-state-v1", "snapshot": m["tag"], "index_sha256": signature,
              "core_only": args.core_only, "groups": {}, "scientific_acceptance": m["science"]}
    for group in m["groups"]:
        name = group["name"]
        report["groups"][name] = restore_group(group, cache, root, args.verify_only)
    if not args.core_only:
        report["history"] = restore_history(m["history"], history_cache, root, args.verify_only, args.rehydrate)
    report["git"] = source_checkout(root, args.verify_only)
    report["only_listed_import_paths"] = check_import_trees(root, m, state / "indexes", args.rehydrate)
    report["runtime"] = probe(root, m["probe_reference"])
    report["verification"] = "PASS"
    if not args.verify_only:
        write_json(state / ("core-verification.json" if args.core_only else "verification.json"), report)
    print("Recovery verification PASS", root)
    print("Scientific release status remains", m["science"]["overall_status"])
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, required=True, help="New Linux directory, or a prior interrupted restore")
    p.add_argument("--cache", type=Path, help="Reusable downloads folder (default DEST.downloads, next to DEST)")
    p.add_argument("--history-cache", type=Path, help="Optional second volume for historical downloads (default same cache)")
    p.add_argument("--jobs", type=int, default=6, help="Concurrent HTTPS range requests, 1 to 32")
    p.add_argument("--offline", action="store_true", help="Use only already downloaded assets, no network access")
    p.add_argument("--core-only", action="store_true", help="Exclude three older offloaded experimental archives")
    p.add_argument("--rehydrate", action="store_true", help="Also restore the missing historical v1.2 paths into the server tree")
    p.add_argument("--include-prior", action="store_true", help="Additionally download untouched v1.0/v1.1 deliverables to cache")
    p.add_argument("--download-only", action="store_true", help="Only fill and verify the cache")
    p.add_argument("--verify-only", action="store_true", help="Recheck an unmodified restoration offline, without the download cache")
    args = p.parse_args()
    if args.verify_only and args.include_prior:
        p.error("Use --download-only --offline --include-prior for previous releases")
    os.umask(0o077)
    try:
        execute(args)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print("Recovery failed:", str(exc), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
