"""Recompute confirmation geometry and verify dispatch continuity from saved traces."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def check(condition, message):
    if not condition:
        raise ValueError(message)


def edge_cases():
    """Analytic monitor fixtures, excluded from all empirical episode counts."""
    from marine.world import World
    world = World(3, 1, 731, agility=0.)
    angles = np.radians([0, 120, 240])
    ring = 13.0 * np.column_stack((np.cos(angles), np.sin(angles)))
    step = .05
    world._update_hold(0, ring, ring, step)
    check(abs(world.hold[0] - step) < 1e-12, "equal-angle ring did not accrue physical time")
    sector = np.radians([0, 30, 60])
    clustered = 13.0 * np.column_stack((np.cos(sector), np.sin(sector)))
    world._update_hold(0, clustered, clustered, step)
    check(world.hold[0] == 0 and abs(world.gaps[0] - np.radians(300)) < 1e-12, "missing wraparound gap")

    # Both ends are in the annulus. The middle of the chord dips below r_min.
    start, end = ring.copy(), ring.copy()
    x, y = 10.02 * np.cos(np.radians(5)), 10.02 * np.sin(np.radians(5))
    start[0], end[0] = [x, -y], [x, y]
    world.hold[0] = 2.0
    world._update_hold(0, start, end, step)
    suffix = step * (y - np.sqrt(world.r_min**2 - x**2)) / (2 * y)
    check(abs(world.hold[0] - suffix) < 1e-9, "interior loss of coverage did not reset the hold")

    # Inter-coalition collision between two positions which are safe at both ends.
    pair = World(6, 2, 732)
    pair.set_assignments(np.array([0, 0, 0, 1, 1, 1]))
    old = np.array([[0., 0.], [0., 30.], [0., 60.], [20., 0.], [20., 30.], [20., 60.]])
    pair.state[:, :2] = old
    pair.state[[0, 3], :2] = old[[3, 0]]
    pair.target_pos[:] = [[100, 100], [100, 150]]
    collision = pair._safety_distances(old, pair.target_pos.copy())
    check(collision and pair.min_usv_distance == 0., "global cross-coalition crossing was missed")
    return {"wraparound_gap_deg": 300, "hold_after_interior_break_s": float(world.hold[0]),
            "analytic_suffix_s": float(suffix), "cross_coalition_swept_collision": bool(collision)}


def audit(directory):
    counts = dict(episodes=0, recorded_policy_steps=0, physics_substeps=0, scheduling_events=0,
                  rings_verified_at_confirmation=0, episodes_with_parallel_coalitions=0,
                  immediate_reassignments=0, reinforcement_events=0, max_pose_change_during_dispatch=0.,
                  paired_common_clock_frames=0, max_paired_target_path_divergence_m=0.)
    first_path = {}
    with (directory / "episodes.csv").open(encoding="utf-8", newline="") as file:
        episodes = list(csv.DictReader(file))
    for row in episodes:
        label = f"{row['n_usv']}/{row['n_targets']} {row['method']} {row['seed']}"
        with np.load(directory / row["track"], allow_pickle=False) as track:
            times, buoys = track["time"], track["target_pos"]
            if row["level"] == "batch":
                pair_key = (row["n_usv"], row["n_targets"], row["seed"])
                if pair_key in first_path:
                    with np.load(directory / first_path.pop(pair_key), allow_pickle=False) as other:
                        common, here, there = np.intersect1d(times.round(8), other["time"].round(8), return_indices=True)
                        discrepancy = np.linalg.norm(buoys[here] - other["target_pos"][there], axis=2).max()
                        check(np.array_equal(buoys[0], other["target_pos"][0]), label + " initial targets differ")
                        counts["paired_common_clock_frames"] += len(common)
                        counts["max_paired_target_path_divergence_m"] = max(float(discrepancy), counts["max_paired_target_path_divergence_m"])
                else:
                    first_path[pair_key] = row["track"]
            positions, assigned = track["state"], track["assignments"]
            check(np.all(np.isfinite(positions)) and np.all(np.diff(times) > 0), label + " invalid trajectory")
            check(len(times) == int(row["policy_steps"]) + 1, label + " missing policy frames")
            check(abs(float(times[-1]) - float(row["elapsed_s"])) < 1e-6, label + " clock mismatch")
            rad_min, rad_max = float(track["r_min"]), float(track["r_max"])
            gap_limit, duration = float(track["phi_gap_max"]), float(track["T_hold"])
            num_targets = buoys.shape[1]
            memberships = (assigned[:, :, None] == np.arange(num_targets)).sum(axis=1)
            check(((memberships == 0) | ((memberships >= 3) & (memberships <= 6))).all(), label + " invalid coalition")
            counts["episodes_with_parallel_coalitions"] += int(((memberships > 0).sum(axis=1) >= 2).any())
            minimum = min(float(row["min_usv_distance_m"]), float(row["min_buoy_distance_m"]))
            check((minimum <= float(track["r_safe"]) + 1e-10) == (row["reason"] == "collision"), label + " collision accounting")
            seen = set()
            with (directory / row["events"]).open(encoding="utf-8") as file:
                for line in file:
                    event = json.loads(line)
                    before, after = np.asarray(event["state_before"]), np.asarray(event["state_after"])
                    delta = float(np.abs(before - after).max())
                    counts["max_pose_change_during_dispatch"] = max(counts["max_pose_change_during_dispatch"], delta)
                    check(delta == 0., label + " pose/velocity changed during allocation")
                    counts["scheduling_events"] += 1
                    frame = int(np.abs(times - event["time"]).argmin())
                    check(abs(times[frame] - event["time"]) < 1e-7 and np.array_equal(positions[frame], after), label + " event/frame mismatch")
                    previous, first, last = (np.asarray(event[key]) for key in
                                              ("assignments_previous_step", "assignments_before", "assignments_after"))
                    check(np.array_equal(last, assigned[frame]), label + " event membership mismatch")
                    n0 = (first[:, None] == np.arange(num_targets)).sum(axis=0)
                    n1 = (last[:, None] == np.arange(num_targets)).sum(axis=0)
                    counts["reinforcement_events"] += int(((n0 >= 3) & (n1 > n0)).any())
                    for target in event["newly_confirmed"]:
                        check(target not in seen, label + " duplicate confirmation")
                        seen.add(target)
                        rel = after[previous == target, :2] - buoys[frame, target]
                        r = np.linalg.norm(rel, axis=1)
                        effective = rel[(r >= rad_min - 1e-8) & (r <= rad_max + 1e-8)]
                        check(len(effective) >= 3, label + " fewer than three effective members")
                        angles = np.sort(np.arctan2(effective[:, 1], effective[:, 0]))
                        gap = np.diff(np.r_[angles, angles[0] + 2 * np.pi]).max()
                        check(gap <= gap_limit + 1e-7, label + " invalid confirmation gap")
                        check(abs(track["hold"][frame, target] - duration) < 1e-8, label + " insufficient hold")
                        check(abs(track["completion_times"][target] - event["time"]) < 1e-7, label + " confirmation clock mismatch")
                        counts["rings_verified_at_confirmation"] += 1
                        counts["immediate_reassignments"] += int(((previous == target) & (last >= 0) & (last != target)).sum())
            check(len(seen) == int(row["confirmed"]), label + " confirmations mismatch")
            check((len(seen) == num_targets) == (row["reason"] == "success"), label + " terminal count mismatch")
            if row["reason"] == "success":
                check(abs(max(track["completion_times"]) - float(row["makespan_s"])) < 1e-7, label + " makespan mismatch")
            else:
                check(row["makespan_s"] == "", label + " failure entered as a completed mission")
        counts["episodes"] += 1
        counts["recorded_policy_steps"] += int(row["policy_steps"])
        counts["physics_substeps"] += int(row["physics_substeps"])
    with (directory / "summary.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            subset = [e for e in episodes if all(e[key] == row[key] for key in ("level", "method", "n_usv", "n_targets"))]
            complete = [float(e["makespan_s"]) for e in subset if e["reason"] == "success"]
            check(len(subset) == int(row["episodes"]) and len(complete) == int(row["successes"]), "summary count mismatch")
            check(abs(float(row["safe_completion_rate"]) - len(complete) / len(subset)) < 1e-9, "summary completion rate mismatch")
            check(abs(float(row["collision_rate"]) - sum(e["reason"] == "collision" for e in subset) / len(subset)) < 1e-9, "summary collision rate mismatch")
            if complete:
                check(abs(float(row["success_mean_makespan_s"]) - np.mean(complete)) < 1e-7, "summary mean mismatch")
            else:
                check(row["success_mean_makespan_s"] == "", "missing success mean must be blank")
    check(not first_path, "incomplete baseline pair")
    counts["monitor_fixtures"] = edge_cases()
    (directory / "audit.json").write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(audit(parser.parse_args().directory), indent=2))
