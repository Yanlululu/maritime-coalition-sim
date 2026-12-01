"""Run the two trained policies on the virtual survey fleet, optionally rebuilding both."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import prepare_sources


ROOT = Path(__file__).resolve().parent
SCENARIOS = ("closed_loop_passage", "closed_loop_fleet", "closed_loop_staffing")


def execute(module, *arguments):
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    subprocess.run([sys.executable, "-X", "utf8", "-m", module, *map(str, arguments)],
                   cwd=ROOT, env=env, check=True)


def summarize(result):
    controls = [item for frame in result["frames"]
                for item in frame.get("control_for_next_interval", ())]
    if not controls:
        raise RuntimeError("The feedback actor did not execute on this scenario")
    return {
        "scenario": result["scenario"], "outcome": result["outcome"],
        "completed_tasks": result["completed_tasks"], "total_tasks": result["total_tasks"],
        "elapsed_s": result["elapsed_s"], "makespan_s": result["batch_makespan_s"],
        "motion_backend": result["motion_backend"], "allocation_backend": result["allocation_backend"],
        "vehicle_feedback_steps": len(controls),
        "gate_range": [min(v["gate"] for v in controls), max(v["gate"] for v in controls)],
        "assigned": sum(e["kind"] == "assigned" for e in result["events"]),
        "additional_members": sum(e["kind"] == "joined_active_task" for e in result["events"]),
        "hold_interruptions": sum(e["kind"] == "hold_interrupted" for e in result["events"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "latest")
    parser.add_argument("--retrain", action="store_true",
                        help="Rebuild both checkpoints into the output directory before evaluation")
    args = parser.parse_args()
    prepare_sources.main()
    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    model_dir = destination / "models" if args.retrain else ROOT / "models"
    controller = model_dir / "survey_actor.pt"
    allocator = model_dir / "survey_allocator.pt"
    if args.retrain:
        model_dir.mkdir(exist_ok=True)
        execute("marine_sim.train_control", "--seed", 31, "--steps", 6400,
                "--output", controller, "--metrics", destination / "control_training.json")
        execute("marine_sim.train_allocation", "--scenario", "examples/closed_loop_fleet.json",
                "--controller", controller, "--seed", 41, "--updates", 8, "--rollouts", 6,
                "--eval-count", 6, "--output", allocator, "--metrics",
                destination / "allocation_training.json")
    for checkpoint in (controller, allocator):
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing {checkpoint}. Use --retrain to build it.")
    summaries = []
    for case in SCENARIOS:
        record = destination / (case + ".json")
        execute("marine_sim", ROOT / "examples" / (case + ".json"), "--controller", controller,
                "--allocator", allocator, "--output", record)
        summaries.append(summarize(json.loads(record.read_text(encoding="utf-8"))))
    (destination / "summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    execute("marine_sim.diagnostics", "--controller", controller, "--allocator", allocator,
            "--output", destination / "mechanism_checks.json")
    for row in summaries:
        print(f"{row['scenario']}: {row['outcome']} ({row['completed_tasks']}/{row['total_tasks']})"
              f", {row['elapsed_s']} s, {row['vehicle_feedback_steps']} vessel feedback steps")


if __name__ == "__main__":
    main()
