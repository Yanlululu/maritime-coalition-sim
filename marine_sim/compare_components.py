"""Compare frozen allocation and control components on the standard survey records."""

import argparse
import json
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile

import torch

from .allocation import PublishedAllocator
from .control import FORCE_LIMIT_N, ROOT, SurveyController
from .course_control import CourseController
from .engine import run


CASES = {
    "speed": ("closed_loop_passage", "closed_loop_fleet", "closed_loop_staffing"),
    "course": ("course_passage", "course_fleet"),
}


class RuleOnly:
    """Apply the original rule returned by the very same feedback calculation."""

    def __init__(self, adapted):
        self.adapted = adapted

    def commands(self, *args):
        rows = self.adapted.commands(*args)
        for row in rows:
            row["gate"] = 0.0
            row["command"] = row["rule"]
            row["force_n"] = row["rule"] * FORCE_LIMIT_N
        return rows

    def course_commands(self, *args):
        rows = self.adapted.course_commands(*args)
        for row in rows:
            row["gate"] = 0.0
            row["left"] = row["rule_left"]
            row["right"] = row["rule_right"]
            row["left_n"] = row["left"] * FORCE_LIMIT_N
            row["right_n"] = row["right"] * FORCE_LIMIT_N
        return rows


class PairedDecisions:
    """At each non-forced choice, ask the alternative allocator about the identical state."""

    def __init__(self, active, alternate):
        self.active = active
        self.alternate = alternate
        self.backend = active.backend
        self.counterfactual = []

    def choose(self, agent_id, agents, tasks, allowed, coordinate_scale):
        arguments = (agent_id, agents, tasks, allowed, coordinate_scale)
        chosen, probabilities = self.active.choose(*arguments)
        if len(allowed) > 1:
            other, _ = self.alternate.choose(*arguments)
            self.counterfactual.append({
                "vessel": agent_id, "chosen": chosen, "alternate_choice": other,
                "eligible": list(allowed),
            })
        return chosen, probabilities


def evaluate_cell(raw, active, alternate, controller):
    decisions = PairedDecisions(active, alternate)
    result = run(raw, policy=decisions, controller=controller, record=True)
    events = [e for e in result["events"] if e["kind"] == "assigned"]
    options = [e for e in events if len(e["probabilities"]) > 1]
    for event, replay in zip(options, decisions.counterfactual, strict=True):
        if (event["vessel"], event["task"]) != (replay["vessel"], replay["chosen"]):
            raise RuntimeError("Decision audit does not match executed assignment.")
        replay["time_s"] = event["time_s"]
    different = sum(row["chosen"] != row["alternate_choice"] for row in decisions.counterfactual)
    return {
        "outcome": result["outcome"], "completed_tasks": result["completed_tasks"],
        "total_tasks": result["total_tasks"], "elapsed_s": result["elapsed_s"],
        "batch_makespan_s": result["batch_makespan_s"],
        "assignments": [{key: e[key] for key in ("time_s", "vessel", "task")} for e in events],
        "nonforced_decisions": len(options), "alternate_disagreements": different,
        "alternate_disagreement_rate": different / len(options) if options else None,
        "same_state_comparisons": decisions.counterfactual,
    }


def contrast(before, after):
    first, last = before["batch_makespan_s"], after["batch_makespan_s"]
    return {
        "safe_completion_change": int(after["outcome"] == "completed") - int(before["outcome"] == "completed"),
        "confirmed_task_change": after["completed_tasks"] - before["completed_tasks"],
        "makespan_change_s": round(last - first, 10) if first is not None and last is not None else None,
    }


def summarize(cells):
    successful = [cell["batch_makespan_s"] for cell in cells if cell["outcome"] == "completed"]
    choices = sum(cell["nonforced_decisions"] for cell in cells)
    differing = sum(cell["alternate_disagreements"] for cell in cells)
    return {
        "standard_cases": len(cells), "safe_completions": len(successful),
        "completed_tasks": sum(cell["completed_tasks"] for cell in cells),
        "total_tasks": sum(cell["total_tasks"] for cell in cells),
        "mean_successful_makespan_s": fmean(successful) if successful else None,
        "nonforced_decisions": choices, "alternate_disagreements": differing,
        "alternate_disagreement_rate": differing / choices if choices else None,
    }


def compare(profile, controller_path, allocator_path):
    torch.set_num_threads(1)
    adapted = (SurveyController if profile == "speed" else CourseController)(controller_path)
    controllers = {"gated": adapted, "rule_only": RuleOnly(adapted)}
    allocators = {"published": PublishedAllocator(), "survey": PublishedAllocator(allocator_path)}
    cases = []
    for name in CASES[profile]:
        path = ROOT / "examples" / f"{name}.json"
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        results = {}
        for allocator_name, allocator in allocators.items():
            other = allocators["survey" if allocator_name == "published" else "published"]
            results[allocator_name] = {
                key: evaluate_cell(raw, allocator, other, controller)
                for key, controller in controllers.items()
            }
        cases.append({
            "case": name, "scenario": raw["name"], "source": path.relative_to(ROOT).as_posix(),
            "cells": results,
            "survey_minus_published_by_controller": {
                c: contrast(results["published"][c], results["survey"][c]) for c in controllers
            },
            "gated_minus_rule_by_allocator": {
                a: contrast(results[a]["rule_only"], results[a]["gated"]) for a in allocators
            },
        })
    summary = {
        a: {c: summarize([case["cells"][a][c] for case in cases]) for c in controllers}
        for a in allocators
    }
    return {
        "profile": profile, "controller_checkpoint": str(controller_path),
        "allocator_checkpoint": str(allocator_path),
        "scope": "Descriptive comparisons on the existing fixed survey scenarios.",
        "protocol": {
            "design": "Identical scenario input and completion criteria across four independently replayed cells.",
            "rule_only": "Original normalized feedback rule applied with gate 0 and the standard force scale.",
            "allocator": "Deterministic greedy choice with the published or profile-specific survey weights.",
            "paired_decisions": "At non-forced decisions, the inactive allocator scores the same observations and admissible tasks. Its choice is recorded only.",
            "rates": "Disagreements divided by the active rollout's non-forced decisions; null if no choice.",
            "time_contrasts": "Signed changes in seconds computed only when both runs complete safely.",
        },
        "cases": cases, "summary": summary,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, choices=CASES)
    parser.add_argument("--controller", required=True, type=Path)
    parser.add_argument("--allocator", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    inputs = [args.controller, args.allocator, *(ROOT / "examples" / f"{name}.json"
                                                  for name in CASES[args.profile])]
    if args.output.suffix.lower() != ".json" or any(args.output.resolve() == p.resolve() for p in inputs):
        parser.error("Use a separate .json destination for the comparison.")
    report = compare(args.profile, args.controller, args.allocator)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
                             + "\n", encoding="utf-8")
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)
    print(json.dumps({"output": str(args.output), "summary": report["summary"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
