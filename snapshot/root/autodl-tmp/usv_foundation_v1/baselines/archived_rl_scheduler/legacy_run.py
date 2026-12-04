"""Train and evaluate the APF marine observation simulator."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
from time import monotonic


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["all", "schedule", "lower", "upper", "evaluate"])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/research.json")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/research")
    parser.add_argument("--lower-weights", type=Path)
    parser.add_argument("--upper-weights", type=Path)
    parser.add_argument("--resume", action="store_true", help="Resume a single training stage using a larger total budget")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.resume and args.stage not in ("lower", "upper"):
        parser.error("Specify lower or upper when resuming training")
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = str(max(section.get("threads", 1) for section in config.values()))
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
    os.environ["MPLBACKEND"] = "Agg"
    import torch

    torch.set_num_interop_threads(1)
    for section in config.values():
        if section.get("device") == "auto":
            section["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    lower_path = (args.lower_weights or out / "lower.pt").resolve()
    upper_path = (args.upper_weights or out / "upper.pt").resolve()
    stages = {"all": ("lower", "upper", "evaluate"), "schedule": ("upper", "evaluate")}.get(args.stage, (args.stage,))
    for stage in stages:
        existing = out / {"lower": "lower.pt", "upper": "upper.pt", "evaluate": "summary.csv"}[stage]
        if existing.exists() and not args.resume:
            raise FileExistsError(f"{existing} already exists. Choose a new --out for a fresh run.")
        if stage != "lower" and not lower_path.is_file():
            raise FileNotFoundError(lower_path)
        if stage == "evaluate" and not upper_path.is_file():
            raise FileNotFoundError(upper_path)
        settings = dict(config[stage])
        if args.resume:
            settings["resume"] = True
        metadata = {"stage": stage, "settings": settings, "python": platform.python_version(),
                    "platform": platform.platform(), "packages": {name: importlib.metadata.version(name)
                    for name in ("numpy", "torch", "scipy", "matplotlib")}, "device": settings.get("device", "cpu")}
        if stage != "lower":
            metadata["lower_weights"] = os.path.relpath(lower_path, out)
        if stage == "evaluate":
            metadata["upper_weights"] = os.path.relpath(upper_path, out)
        meta_path = out / f"{stage}_run.json"
        meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        print(f"Starting {stage} ({metadata['device']})", flush=True)
        started = monotonic()
        if stage == "lower":
            from marine.lower_train import train_lower
            train_lower(settings, out)
        elif stage == "upper":
            from marine.upper_train import train_upper
            train_upper(settings, out, lower_path)
        else:
            from marine.evaluate import evaluate
            evaluate(settings, out, lower_path, upper_path)
            from audit import audit
            audit(out)
        metadata["wall_seconds"] = monotonic() - started
        meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        print(f"Completed {stage} in {metadata['wall_seconds']:.1f} s", flush=True)


if __name__ == "__main__":
    main()
