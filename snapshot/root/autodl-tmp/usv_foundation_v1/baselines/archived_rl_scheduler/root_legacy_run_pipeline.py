"""Run the continuous mission, or explicitly replay a historical development profile."""

import argparse
import json
import math
from pathlib import Path

import prepare_sources
from run_mission import DEFAULT_SCENE, execute, run_mission


ROOT = Path(__file__).resolve().parent
PROFILES = {
    "speed": ("survey", "train_control", 31,
              ("closed_loop_passage", "closed_loop_fleet", "closed_loop_staffing")),
    "course": ("course", "train_course", 53, ("course_passage", "course_fleet")),
}


def summarize(result):
    controls = [item for frame in result["frames"]
                for item in frame.get("control_for_next_interval", ())]
    if not controls:
        raise RuntimeError("The feedback actor did not execute on this scenario")
    initial = result["frames"][0]["vessel_motion"]
    yaw_excursion = max(abs(math.remainder(motion["heading_rad"] - initial[v]["heading_rad"], math.tau))
                        for f in result["frames"] for v, motion in f["vessel_motion"].items())
    return {
        "scenario": result["scenario"], "outcome": result["outcome"],
        "completed_tasks": result["completed_tasks"], "total_tasks": result["total_tasks"],
        "elapsed_s": result["elapsed_s"], "makespan_s": result["batch_makespan_s"],
        "motion_backend": result["motion_backend"], "allocation_backend": result["allocation_backend"],
        "vehicle_feedback_steps": len(controls),
        "nonzero_differential_steps": sum(abs(c.get("left_n", 0) - c.get("right_n", 0)) > 1e-6
                                          for c in controls),
        "max_heading_excursion_deg": math.degrees(yaw_excursion),
        "gate_range": [min(v["gate"] for v in controls), max(v["gate"] for v in controls)],
        "assigned": sum(e["kind"] == "assigned" for e in result["events"]),
        "additional_members": sum(e["kind"] == "joined_active_task" for e in result["events"]),
        "hold_interruptions": sum(e["kind"] == "hold_interrupted" for e in result["events"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--scene", type=Path, help="Input JSON for the continuous mission")
    parser.add_argument("--roster", help="Duty roster for the continuous mission")
    parser.add_argument("--retrain", action="store_true",
                        help="Rebuild each selected profile's actor and allocator before evaluation")
    parser.add_argument("--profile", choices=("all", *PROFILES),
                        help="Explicitly replay the historical fixed scenarios")
    args = parser.parse_args()
    if args.profile is not None and (args.scene is not None or args.roster is not None):
        parser.error("--scene and --roster apply to a continuous mission. --profile selects historical inputs.")
    prepare_sources.main()
    if args.profile is None:
        destination = (args.output or ROOT / "runs" / "mission").resolve()
        result = run_mission(args.scene or DEFAULT_SCENE, destination, args.retrain, roster=args.roster)
        print(f"{result['scenario']} | {result['outcome']} | "
              f"{result['completed_tasks']}/{result['total_tasks']} | {result['elapsed_s']:g} s")
        print(destination / "mission.json")
        return
    destination = (args.output or ROOT / "runs" / "latest").resolve()
    destination.mkdir(parents=True, exist_ok=True)
    model_dir = destination / "models" if args.retrain else ROOT / "models"
    summaries = []
    profiles = tuple(PROFILES) if args.profile == "all" else (args.profile,)
    for profile in profiles:
        prefix, module, seed, cases = PROFILES[profile]
        controller = model_dir / f"{prefix}_actor.pt"
        allocator = model_dir / f"{prefix}_allocator.pt"
        if args.retrain:
            model_dir.mkdir(exist_ok=True)
            execute(f"marine_sim.{module}", "--seed", seed, "--steps", 6400,
                    "--output", controller, "--metrics", destination / f"{profile}_control_training.json")
            execute("marine_sim.train_allocation", "--scenario", f"examples/{cases[1]}.json",
                    "--controller", controller, "--controller-kind", profile, "--seed", 41,
                    "--updates", 8, "--rollouts", 6, "--eval-count", 6, "--output", allocator,
                    "--metrics", destination / f"{profile}_allocation_training.json")
        for checkpoint in (controller, allocator):
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Missing {checkpoint}. Use --retrain to build it.")
        for case in cases:
            record = destination / (case + ".json")
            execute("marine_sim", ROOT / "examples" / (case + ".json"), "--controller", controller,
                    "--allocator", allocator, "--output", record)
            summaries.append(summarize(json.loads(record.read_text(encoding="utf-8"))))
        diagnostics = "mechanism_checks.json" if profile == "speed" else "course_mechanism_checks.json"
        execute("marine_sim.diagnostics", "--controller", controller, "--allocator", allocator,
                "--profile", profile, "--output", destination / diagnostics)
        execute("marine_sim.compare_components", "--profile", profile, "--controller", controller,
                "--allocator", allocator, "--output", destination / f"{profile}_component_comparison.json")
    (destination / "summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    figure_case = "closed_loop_passage" if args.profile == "speed" else "course_passage"
    execute("marine_sim.plot_run", destination / (figure_case + ".json"),
            destination / "tracks_and_tasks.png")
    for row in summaries:
        print(f"{row['scenario']}: {row['outcome']} ({row['completed_tasks']}/{row['total_tasks']})"
              f", {row['elapsed_s']} s, {row['vehicle_feedback_steps']} vessel feedback steps")


if __name__ == "__main__":
    main()
