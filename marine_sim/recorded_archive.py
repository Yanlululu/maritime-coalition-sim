"""Summarize observed durations and handoffs in saved survey logs, entirely offline."""

import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from .research_records import audit_episode


ROOT = Path(__file__).resolve().parents[1]
FORMAT = "marine_sim.recorded_coverage.v1"
SUMMARY_ONLY_FILES = (
    "results/closed_loop/mechanism_checks.json",
    "results/closed_loop/course_mechanism_checks.json",
    "results/development/pilot_end_to_end.json",
)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _terminal_manifest_rows(root):
    """These source files describe end states. They contain no recoverable position series."""
    entries = []
    for relative in SUMMARY_ONLY_FILES:
        data = _read(root / relative)
        if isinstance(data, list):
            rows = [(f"/{i}", row["scenario"], row) for i, row in enumerate(data)]
        else:
            rows = [(f"/{key}", data["case"], row) for key, row in data.items()
                    if isinstance(row, dict) and "outcome" in row]
        for pointer, scenario, row in rows:
            entries.append({
                "source": relative + "#" + pointer, "scenario": scenario,
                **{key: row[key] for key in ("outcome", "completed_tasks", "total_tasks", "elapsed_s")},
                "reported_hold_interruptions": row.get("hold_interruptions"),
            })
    return entries


def analyze_archive(root=ROOT):
    scenes = {}
    for path in sorted((root / "examples").glob("*.json")):
        scene = _read(path)
        scenes.setdefault(scene["name"], []).append((path, scene))

    recordings = []
    for path in sorted((root / "results").rglob("*.json")):
        recording = _read(path)
        if not isinstance(recording, dict) or not {"scenario", "frames", "events", "tasks"} <= recording.keys():
            continue
        source = path.relative_to(root).as_posix()
        if "mission_input" in recording:
            scene, origin = recording["mission_input"], source + "#/mission_input"
        else:
            matches = scenes.get(recording["scenario"], ())
            if len(matches) != 1:
                raise ValueError(f"{source}: expected a unique scene matching {recording['scenario']!r}")
            scene_path, scene = matches[0]
            origin = scene_path.relative_to(root).as_posix()
        try:
            checked = audit_episode(scene, recording)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{source}: {error}") from error
        job_keys = ("job_id", "outcome", "terminal_reason", "start_s", "first_valid_s", "confirmed_s",
                    "formation_at_start", "first_valid_delay_s", "valid_spans", "observed_recoveries",
                    "last_observed_s")
        transfer_keys = ("vessel_id", "from_job", "to_job", "release_s", "assignment_s", "wait_s")
        recordings.append({
            "source": source, "scene_source": origin, "scenario": recording["scenario"],
            "motion_backend": recording["motion_backend"], "sample_period_s": scene["dt_s"],
            "frames": len(recording["frames"]), "observations": checked["checks"]["geometric_observations"],
            "batch_outcome": recording["outcome"], "end_s": recording["elapsed_s"],
            "jobs": [{k: job[k] for k in job_keys} for job in checked["jobs"]],
            "handoffs": [{k: handoff[k] for k in transfer_keys} for handoff in checked["handoffs"]],
        })
    if not recordings:
        raise ValueError("No saved survey episodes with positions and assignment records were found.")
    jobs = [job for run in recordings for job in run["jobs"]]
    summaries = _terminal_manifest_rows(root)
    return {
        "format": FORMAT,
        "scope": "Descriptive analysis of saved numerical surveys. Some recordings share a scenario design.",
        "timing": ("Span endpoints are observed valid samples. An interruption is timestamped at the "
                   "first invalid sample; recovery is timestamped at the next valid sample. "
                   "Sub-sample behavior is unobserved. Complete logs must have an uninterrupted time grid."),
        "totals_from_full_records": {
            "recordings": len(recordings), "jobs": len(jobs),
            "frames": sum(run["frames"] for run in recordings),
            "observations": sum(run["observations"] for run in recordings),
            "formation_status_counts": dict(Counter(job["formation_at_start"] for job in jobs)),
            "interruptions": sum(span["first_invalid_s"] is not None for job in jobs for span in job["valid_spans"]),
            "recoveries": sum(job["observed_recoveries"] for job in jobs),
            "handoffs": sum(len(run["handoffs"]) for run in recordings),
        },
        "recordings": recordings,
        "terminal_manifests": {
            "note": ("These source entries contain end states only. A summary may describe a run that "
                     "also has a full recording. No additional duration or recovery is inferred here."),
            "entries": len(summaries), "failure_entries": sum(s["outcome"] != "completed" for s in summaries),
            "rows": summaries,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "recorded_coverage.json")
    output = parser.parse_args().output.resolve()
    if output.exists():
        old = _read(output)
        if not isinstance(old, dict) or old.get("format") != FORMAT:
            parser.error("Use a new output file or an existing recorded-coverage report.")
    report = analyze_archive()
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as handle:
        pending = Path(handle.name)
    try:
        pending.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)
    print(json.dumps(report["totals_from_full_records"], ensure_ascii=False))


if __name__ == "__main__":
    main()
