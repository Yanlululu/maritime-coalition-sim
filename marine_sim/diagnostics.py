"""Exercise physical feedback dependence and failure outcomes on the same virtual passage."""

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path

import torch

from .allocation import PublishedAllocator
from .control import ROOT, SurveyController
from .engine import run


class Coasting:
    """Control intervention for the virtual experiment: zero propulsion."""

    def commands(self, references, speeds, peer_speeds, previous):
        return [dict(force_n=0.0, command=0.0, gate=0.0, learned=0.0, rule=0.0)
                for _ in references]

    def course_commands(self, references, speeds, peer_speeds, heading_errors, yaw_rates, previous_pairs):
        return [dict(left_n=0.0, right_n=0.0, left=0.0, right=0.0, gate=0.0, rule_left=0.0,
                     rule_right=0.0, learned_left=0.0, learned_right=0.0) for _ in references]


class EqualThrust:
    """Preserve the model's mean propulsion while removing its differential command."""

    def __init__(self, controller):
        self.controller = controller

    def course_commands(self, *args):
        controls = self.controller.course_commands(*args)
        for row in controls:
            row["left_n"] = row["right_n"] = (row["left_n"] + row["right_n"]) / 2
            row["left"] = row["right"] = (row["left"] + row["right"]) / 2
        return controls


def brief(result):
    controls = [c for frame in result["frames"] for c in frame.get("control_for_next_interval", ())]
    initial = result["frames"][0]["vessel_motion"]
    yaw_excursion = max(abs(math.remainder(motion["heading_rad"] - initial[v]["heading_rad"], math.tau))
                        for frame in result["frames"] for v, motion in frame["vessel_motion"].items())
    return {
        "outcome": result["outcome"], "completed_tasks": result["completed_tasks"],
        "total_tasks": result["total_tasks"], "elapsed_s": result["elapsed_s"],
        "makespan_s": result["batch_makespan_s"],
        "max_heading_excursion_deg": math.degrees(yaw_excursion),
        "nonzero_differential_steps": sum(abs(c.get("left_n", 0) - c.get("right_n", 0)) > 1e-6
                                          for c in controls),
        "gate_range": [min(c["gate"] for c in controls), max(c["gate"] for c in controls)]
        if controls else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", type=Path, required=True)
    parser.add_argument("--allocator", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=("speed", "course"), default="speed")
    args = parser.parse_args()
    torch.set_num_threads(1)
    case = "closed_loop_passage" if args.profile == "speed" else "course_passage"
    template = json.loads((ROOT / "examples" / (case + ".json")).read_text(encoding="utf-8"))
    policy = PublishedAllocator(args.allocator)
    if args.profile == "speed":
        controller = SurveyController(args.controller)
    else:
        from .course_control import CourseController
        controller = CourseController(args.controller)
    normal = run(template, policy=policy, controller=controller)
    coast = run(template, policy=policy, controller=Coasting())
    overlap = deepcopy(template)
    overlap["vessels"][1]["xy0"] = list(overlap["vessels"][0]["xy0"])
    invalid = run(overlap, policy=policy, controller=controller)
    expired = deepcopy(template)
    expired["duration_s"] = 2.0
    deadline = run(expired, policy=policy, controller=controller)
    report = {
        "case": template["name"], "trained_feedback": brief(normal), "zero_propulsion": brief(coast),
        "initial_separation_violation": brief(invalid), "two_second_deadline": brief(deadline),
    }
    if args.profile == "course":
        yaw_removed = run(template, policy=policy, controller=EqualThrust(controller))
        report["equalized_thrust"] = brief(yaw_removed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
                           + "\n", encoding="utf-8")
    print(json.dumps({key: row["outcome"] for key, row in report.items() if isinstance(row, dict)}))


if __name__ == "__main__":
    main()
