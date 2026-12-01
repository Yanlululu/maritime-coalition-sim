"""Train or load both policies, then run one continuous cooperative sampling mission."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import prepare_sources
from marine_sim.mission_input import with_roster


ROOT = Path(__file__).resolve().parent
DEFAULT_SCENE = ROOT / "examples" / "coastal_mission.json"


def execute(module, *arguments):
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    subprocess.run([sys.executable, "-X", "utf8", "-m", module, *map(str, arguments)],
                   cwd=ROOT, env=env, check=True)


def write_record(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def weight_record(path):
    with path.open("rb") as source:
        return {"filename": path.name, "sha256": hashlib.file_digest(source, "sha256").hexdigest()}


def run_mission(scene_path, output, train=False, controller_path=None, allocator_path=None, roster=None):
    scene_path, output = scene_path.resolve(), output.resolve()
    source = json.loads(scene_path.read_text(encoding="utf-8-sig"))
    scene = with_roster(source, roster if roster is not None else source.get("default_roster"))
    vessels = scene["vessels"]
    use_course = any("course_track_rad" in v or "survey_courses_rad" in v for v in vessels)
    feedback = any("survey_speeds_m_s" in v for v in vessels)
    prefix = "coastal" if use_course else "survey"
    output.mkdir(parents=True, exist_ok=True)
    if train:
        if not feedback:
            raise ValueError("Training needs vessel survey references. Recorded positions can be replayed directly.")
        models = output / "models"
        models.mkdir(exist_ok=True)
        controller_path, allocator_path = models / f"{prefix}_actor.pt", models / f"{prefix}_allocator.pt"
        module = "marine_sim.train_course" if use_course else "marine_sim.train_control"
        plan = ["--scenario", scene_path] if use_course else []
        execute(module, *plan, "--seed", 53 if use_course else 31, "--steps", 6400,
                "--output", controller_path, "--metrics", output / "control_training.json")
        execute("marine_sim.train_allocation", "--mission-training", "--scenario", scene_path,
                "--controller", controller_path, "--controller-kind", "course" if use_course else "speed",
                "--seed", 41, "--updates", 8, "--rollouts", 6, "--output", allocator_path,
                "--metrics", output / "allocation_training.json")
    if allocator_path is None:
        allocator_path = ROOT / "models" / f"{prefix}_allocator.pt"
    if feedback and controller_path is None:
        controller_path = ROOT / "models" / f"{prefix}_actor.pt"
    # Load the numerical stack after the training subprocesses have exited.
    import torch
    from marine_sim.allocation import PublishedAllocator
    from marine_sim.control import SurveyController
    from marine_sim.course_control import CourseController
    from marine_sim.engine import run
    from marine_sim.plot_run import plot_run
    from marine_sim.research_records import audit_episode

    torch.set_num_threads(1)
    controller = None
    if feedback:
        controller = (CourseController if use_course else SurveyController)(controller_path)
    result = run(scene, policy=PublishedAllocator(allocator_path), controller=controller)
    records = audit_episode(scene, result)
    result["mission_input"] = scene
    result["weights"] = {"allocator": weight_record(allocator_path)}
    if feedback:
        result["weights"]["controller"] = weight_record(controller_path)
    result["upstream_commits"] = {
        name: prepare_sources.git(ROOT / "third_party" / name, "rev-parse", "HEAD")
        for name in ("arboids", "heteromrta")
    }
    # Write all derivatives before publishing the episode that owns them.
    with TemporaryDirectory(dir=output) as scratch:
        staging = Path(scratch)
        write_record(staging / "jobs.json", {"scenario": result["scenario"], **records})
        plot_run(result, staging / "mission.png")
        write_record(staging / "mission.json", result)
        for name in ("jobs.json", "mission.png", "mission.json"):
            (staging / name).replace(output / name)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", nargs="?", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "mission")
    parser.add_argument("--controller", type=Path, help="Saved controller to execute")
    parser.add_argument("--allocator", type=Path, help="Saved allocation policy to execute")
    parser.add_argument("--roster", help="Declared duty roster to send on this mission")
    parser.add_argument("--train", action="store_true", help="Train both layers before executing this mission")
    args = parser.parse_args()
    if args.train and (args.controller is not None or args.allocator is not None):
        parser.error("Use --train to create both weights, or supply saved weights for execution.")
    prepare_sources.main()
    result = run_mission(args.scene, args.output, args.train, args.controller, args.allocator, args.roster)
    print(f"{result['scenario']} | {result['outcome']} | "
          f"{result['completed_tasks']}/{result['total_tasks']} | {result['elapsed_s']:g} s")
    print(args.output.resolve() / "mission.json")


if __name__ == "__main__":
    main()
