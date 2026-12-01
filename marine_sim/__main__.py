import argparse
import json
from pathlib import Path

from .engine import run


def main():
    parser = argparse.ArgumentParser(description="Evaluate an offline maritime task scenario.")
    parser.add_argument("scenario", type=Path, help="Scenario JSON")
    parser.add_argument("--output", type=Path, help="Write the complete event and sample record")
    args = parser.parse_args()
    scenario = json.loads(args.scenario.read_text(encoding="utf-8-sig"))
    result = run(scenario)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
                               + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("scenario", "motion_backend", "allocation_backend",
                                              "outcome", "completed_tasks", "total_tasks",
                                              "elapsed_s", "batch_makespan_s")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
