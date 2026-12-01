import argparse
import json
from pathlib import Path
import torch

from .engine import run
from .allocation import PublishedAllocator


def main():
    parser = argparse.ArgumentParser(description="Run a numerical maritime task scenario.")
    parser.add_argument("scenario", type=Path, help="Scenario JSON")
    parser.add_argument("--output", type=Path, help="Write the complete event and sample record")
    parser.add_argument("--allocator", type=Path, help="Fine-tuned HeteroMRTA checkpoint")
    parser.add_argument("--controller", type=Path, help="Survey feedback SAC actor checkpoint")
    args = parser.parse_args()
    torch.set_num_threads(1)
    scenario = json.loads(args.scenario.read_text(encoding="utf-8-sig"))
    control = None
    if args.controller:
        if any("course_track_rad" in vessel or "survey_courses_rad" in vessel
               for vessel in scenario["vessels"]):
            from .course_control import CourseController
            control = CourseController(args.controller)
        else:
            from .control import SurveyController
            control = SurveyController(args.controller)
    result = run(scenario, policy=PublishedAllocator(args.allocator), controller=control)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
                               + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("scenario", "motion_backend", "allocation_backend",
                                              "outcome", "completed_tasks", "total_tasks",
                                              "elapsed_s", "batch_makespan_s")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
