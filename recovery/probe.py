"""Offline checkpoint restoration probe. No optimizer step or simulation is run."""
from __future__ import annotations
import argparse
import copy
import gc
import hashlib
import importlib
from importlib import metadata
import json
from pathlib import Path
import os
import sys
import tarfile
import tempfile


def check(ok, message):
    if not ok:
        raise ValueError(message)


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def legacy_core(base, directory):
    """Attempt 002 predates six core-code changes. Use its own archived implementation."""
    expected = json.loads((base / "fusion_seed_41/config.json").read_bytes())["training_source_sha256"]
    check(len(expected) == 20, "Incorrect historical training core")
    seen = set()
    with tarfile.open(base / "verified_training_core.tar.gz") as tar:
        for rec in tar:
            name = rec.name
            check(rec.isfile() and name in expected and name not in seen and not name.startswith("/")
                  and ".." not in Path(name).parts and name.endswith(".py"), "Unexpected module")
            b = tar.extractfile(rec).read()
            check(hashlib.sha256(b).hexdigest() == expected[name], "Historical source mismatch")
            path = directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b)
            seen.add(name)
    check(set(expected) == seen, "Missing modules")
    return directory


def restore_one(project, main, folder, attempt, train, sac, torch, np):
    checkpoint = folder / "lower.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    settings = copy.deepcopy(saved["config"])
    settings["device"] = "cpu"
    root = project / "data/benchmarks_v12"
    settings["train_library"] = str(root / "train")
    settings["dev_library"] = str(root / "dev")
    for split in ("train", "dev", "eval"):
        info = saved["run_origin"]["library_digests"]
        check(file_hash(root / split / "manifest.json") == info[split], "Frozen manifest mismatch " + split)
    train.validate_training_contract(settings)
    train.validate_resume_origin(saved, settings)
    learner = sac.SharedSAC(settings)
    learner.restore(saved["training"])
    rep = saved["replay"]
    memory = train.Replay(rep["capacity"], rep["observation_dim"])
    memory.restore(rep)
    check(learner.updates == saved["training"]["updates"], "Update count mismatch")
    check(memory.size == rep["size"] and memory.size > 0 and memory.cursor == rep["cursor"], "Replay state mismatch")
    for key in ("state", "action", "reward", "successor", "terminal"):
        check(np.array_equal(getattr(memory, key)[:memory.size], rep[key].numpy()), "Replay changed")
    rng = np.random.default_rng()
    rng.bit_generator.state = saved["numpy_rng"]
    torch.set_rng_state(saved["torch_cpu_rng"])
    learner.actor.eval()
    inputs = memory.state[:16]
    with torch.inference_mode():
        out = learner.actor.behavior(inputs, explore=False)
        repeat = learner.actor.behavior(inputs, explore=False)
    check(out.shape[0] == len(inputs) and np.isfinite(out).all() and np.array_equal(out, repeat),
          "Restored policy produced invalid or inconsistent actions")
    with (folder / "train.jsonl").open(encoding="utf-8") as f:
        last = None
        for line in f:
            if line.strip():
                row = json.loads(line)
                if "step" in row:
                    last = int(row["step"])
    check(last is not None, "Training log has no step records")
    result = {"checkpoint": checkpoint.relative_to(project).as_posix(),
              "sha256": file_hash(checkpoint), "attempt": attempt, "seed": settings["seed"],
              "policy": settings["policy_mode"], "step": saved["step"], "log_last_step": last,
              "rl_updates": learner.updates, "imitation_updates": saved["imitation_updates"],
              "replay": memory.size, "cursor": memory.cursor,
              "deterministic_action_sha256": hashlib.sha256(out.tobytes()).hexdigest(),
              "origin_validated": True}
    if attempt == "003":
        trajectory = sorted((folder / "multi_dev_000700000/records").glob("*.npz"))[0]
        with np.load(trajectory, allow_pickle=False) as a:
            shapes = {k: list(a[k].shape) for k in a.files}
        check(bool(shapes), "Missing trajectory arrays")
        result["trajectory"] = trajectory.relative_to(project).as_posix()
        result["trajectory_fields"] = len(shapes)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("project", type=Path)
    parser.add_argument("attempt", choices=("002", "003"))
    args = parser.parse_args()
    runtime = Path(sys.executable).resolve().parents[1]
    project = args.project.resolve()
    old = ("/root/miniconda3", "/root/autodl-tmp/usv_marine_monitoring",
           "/root/autodl-tmp/usv_foundation_v12", "/root/autodl-tmp/usv_v12_external_cache")
    protected = tuple(n + "/" for n in old if Path(n) not in (project, runtime))

    def guard(event, args):
        if event in ("socket.connect", "socket.getaddrinfo"):
            raise RuntimeError("The offline checkpoint probe cannot use the network")
        if event in ("open", "os.listdir", "os.scandir") and args and isinstance(args[0], (bytes, str)):
            path = os.path.abspath(os.fsdecode(args[0]))
            if (path + "/").startswith(protected):
                raise RuntimeError("Source-host fallback blocked")

    sys.addaudithook(guard)
    check(Path(sys.prefix).resolve() == runtime, "Runtime resolved to the wrong prefix")
    info = json.loads((runtime / "environment.json").read_bytes())
    for name, version in info["packages"].items():
        d = metadata.distribution(name)
        check(d.version == version and Path(d.locate_file("")).resolve().is_relative_to(runtime),
              "Unexpected package origin or version " + name)
    for mod in ("numpy", "scipy", "scipy.optimize", "matplotlib", "matplotlib.pyplot", "jsonschema", "pytest", "torch"):
        obj = importlib.import_module(mod)
        check(Path(obj.__file__).resolve().is_relative_to(runtime), "External import " + mod)
    import torch
    import numpy as np
    torch.set_num_threads(1)
    base = project / "results/v12" / ("main_training_attempt" + args.attempt)
    with tempfile.TemporaryDirectory() as d:
        code = legacy_core(base, Path(d)) if args.attempt == "002" else base / "code"
        sys.path[:0] = [str(code), str(project)]
        from control import train, sac
        check(Path(train.__file__).resolve().is_relative_to(code), "Training code fallback")
        records = []
        for f in sorted(base.glob("*_seed_*/lower.pt")):
            records.append(restore_one(project, base, f.parent, args.attempt, train, sac, torch, np))
            gc.collect()
        check(len(records) == (6 if args.attempt == "002" else 3), "Unexpected checkpoint count")
        if Path("/proc/self/maps").is_file():
            for line in Path("/proc/self/maps").read_text().splitlines():
                fields = line.split(maxsplit=5)
                if len(fields) == 6:
                    check(not fields[5].startswith(protected), "Source-host mapping detected")
        print(json.dumps({"python": sys.version.split()[0], "packages": len(info["packages"]),
                          "torch": torch.__version__, "checkpoints": records,
                          "isolated_cpu": True, "source_host_paths_blocked": len(protected)}, sort_keys=True))


if __name__ == "__main__":
    main()
