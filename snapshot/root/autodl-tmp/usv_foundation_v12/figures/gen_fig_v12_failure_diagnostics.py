#!/usr/bin/env python3
"""Plot four predeclared v1.2 development failures from recorded physical frames.

No simulator, controller or scheduler is imported or executed. This script reads
only the four named diagnostic episodes and their frozen development scenes.
All observed samples are plotted without smoothing, interpolation or decimation.
Straight line segments connect stored control frames; substep trajectories are
not available. Per-target gaps/holds are logged World values, including its
2*pi gap convention when coverage cannot be formed.

Example from the project root::

    python figures/gen_fig_v12_failure_diagnostics.py \
        --input-dir results/v12/dev/multi_interface_attempt002 \
        --scene-dir data/benchmarks_v12/dev

Outputs: four vector PDFs (embedded TrueType fonts), four 300-dpi PNGs and a
provenance JSON containing input/output SHA-256 identities and exact evidence.
These are diagnostic illustrations, not formal evaluation or ranking evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.ticker import MaxNLocator
import numpy as np


# Okabe-Ito palette, with additional line styles so color is not the sole cue.
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
STYLES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1)), (0, (3, 1, 1, 1, 1, 1))]
CHECKPOINT_SHA256 = "cc52005844c7aa0d5c22d092940d461da9fa9730cac68098cb608d6acfd94d12"
IDENTITY = "attempt001 early fusion41@30k | uncalibrated | dev | not formal eval"
CASES = [
    dict(name="01_fixed_crossing", group="9_4", method="Fixed3Parallel", seed=29150000,
         kind="crossing", targets=[0, 3], vessels=[4, 5],
         title="Cross-coalition collision"),
    dict(name="02_alns_idle_target", group="9_4", method="GenericALNS", seed=29150000,
         kind="idle_target", targets=[0], vessels=[8],
         title="Idle vessel meets an unstarted target"),
    dict(name="03_fixed_high_gap", group="9_4", method="Fixed3Parallel", seed=29150001,
         kind="high_gap", targets=[2], vessels=[5, 7, 8],
         title="In-ring pursuit with an angular coverage gap"),
    dict(name="04_alns_late_dispatch", group="6_3", method="GenericALNS", seed=29140003,
         kind="late_dispatch", targets=[1], vessels=[0, 1, 2, 3, 4, 5],
         title="Late dispatch followed by increasing pursuit range"),
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def child(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Input path escapes declared root: {relative}")
    return path


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.titlesize": 10, "axes.labelsize": 9, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.16, "grid.linewidth": 0.5,
        "legend.fontsize": 8, "legend.framealpha": 0.93,
        "lines.linewidth": 1.35, "lines.markersize": 4,
        "figure.dpi": 100, "savefig.dpi": 300,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "path.simplify": False, "agg.path.chunksize": 0,
        "axes.formatter.useoffset": False,
    })


def event_text(event: dict) -> str:
    kind, tid, at = event["kind"], event["target_id"], event["time"]
    if kind == "task_started":
        return f"dispatch j{tid}: {at:.3f} s (m={len(event['members'])})"
    return f"reinforce j{tid}: {at:.3f} s (+{len(event['members'])})"


def timing_lines(ax, time, events, targets, deadlines, *, label=False):
    # Endpoint events are explicitly listed in the event ledger below each figure.
    for event in events:
        if event["kind"] not in ("task_started", "task_reinforced"):
            continue
        at = event["time"]
        if at > 1e-8:
            reinforce = event["kind"] == "task_reinforced"
            ax.axvline(at, color="#CC79A7" if reinforce else "0.48",
                       linestyle=":" if reinforce else "--", lw=0.8, alpha=0.8)
            if label:
                code = "R" if reinforce else "D"
                ax.text(at, 0.04, f"{code}{event['target_id']}", fontsize=7,
                        transform=ax.get_xaxis_transform(), ha="right", va="bottom",
                        rotation=90, bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))
    for tid in targets:
        deadline = deadlines[tid]
        if deadline <= time[-1] + 1e-7:
            ax.axvline(deadline, color="#D55E00", linestyle="-.", lw=1)
    ax.set_xlim(0, time[-1] * 1.015)
    ax.set_xlabel("Physical time (s)")
    ax.xaxis.set_major_locator(MaxNLocator(6))


def path_line(ax, points, color, style, label, *, lw=1.2):
    ax.plot(points[:, 0], points[:, 1], color=color, ls=style, lw=lw, label=label)
    ax.scatter(*points[0], s=25, facecolors="white", edgecolors=color, zorder=5)
    ax.scatter(*points[-1], s=34, marker="x", c=color, zorder=6)


def build_figure(case, record, scene, events, z):
    time = z["time"]
    pos, target = z["state"][:, :, :2], z["target_pos"]
    tids, uids, kind = case["targets"], case["vessels"], case["kind"]
    deadlines = [float(s["deadline"]) for s in scene["targets"]]
    selected_events = [e for e in events if e["kind"] in ("task_started", "task_reinforced")
                       and (e["target_id"] in tids or kind in ("idle_target", "late_dispatch"))]
    safe = float(z["r_safe"])
    hold_required, gap_limit = float(z["T_hold"]), np.degrees(float(z["phi_gap_max"]))
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.5))
    fig.subplots_adjust(left=0.08, right=0.975, top=0.827, bottom=0.235,
                        wspace=0.24, hspace=0.52)
    ax_xy, ax_dist, ax_gap, ax_hold = axes.ravel()
    n, m = case["group"].split("_")
    fig.text(0.5, 0.968, f"{case['title']} | {case['method']} | {n} USVs / {m} targets",
             ha="center", va="top", fontsize=13, weight="bold")
    fig.text(0.5, 0.936,
             f"{record['scene_id']}  |  {record['reason']} at {time[-1]:.3f} s  |  "
             f"confirmed {record['confirmed_count']}/{record['n_targets']}",
             ha="center", va="top", fontsize=10)
    fig.text(0.5, 0.904, IDENTITY, ha="center", va="top", fontsize=10, color="#8E3B13")

    # Panel a: true earth-frame coordinates; no coordinate warping or smoothing.
    for index, uid in enumerate(uids):
        suffix = f" -> j{int(z['assignments'][-1, uid])}" if kind == "crossing" else ""
        path_line(ax_xy, pos[:, uid], COLORS[index], STYLES[index], f"USV {uid}{suffix}")
    if kind != "crossing":
        for tid in tids:
            path_line(ax_xy, target[:, tid], "#222222", (0, (6, 2)), f"target j{tid}", lw=1.6)
    else:
        final_pair = pos[-1, uids]
        ax_xy.plot(final_pair[:, 0], final_pair[:, 1], c="0.3", ls=":", lw=1)
        ax_xy.add_patch(Circle(final_pair[0], safe, fill=False, color="0.5", ls=":", lw=0.9))
    if kind == "idle_target":
        ax_xy.add_patch(Circle(target[-1, tids[0]], safe, fill=False, color="0.5", ls=":", lw=0.9))
    if kind == "late_dispatch":
        dispatch = next(e for e in selected_events if e["kind"] == "task_started" and e["target_id"] == 1)
        k = int(np.argmin(np.abs(time - dispatch["time"])))
        ax_xy.scatter(pos[k, uids, 0], pos[k, uids, 1], marker="s", s=27,
                      facecolors="white", edgecolors="0.3", zorder=6)
        ax_xy.scatter(*target[k, 1], marker="s", s=29, facecolors="white", edgecolors="black", zorder=6)
    ax_xy.set_title("(a) Recorded trajectories (circle=start, x=terminal)", loc="left")
    ax_xy.set(xlabel="Earth-frame x (m)", ylabel="Earth-frame y (m)")
    ax_xy.set_aspect("equal", adjustable="datalim")
    ax_xy.xaxis.set_major_locator(MaxNLocator(6))
    ax_xy.yaxis.set_major_locator(MaxNLocator(5))
    ax_xy.margins(0.09)
    ax_xy.legend(loc="best", ncol=2 if len(uids) > 2 else 1, fontsize=7.5)
    if kind == "late_dispatch":
        # This inset repeats the same unsmoothed earth-frame samples at a closer
        # scale; the full target trajectory remains visible in the main panel.
        inset = ax_xy.inset_axes([0.035, 0.10, 0.30, 0.60])
        for index, uid in enumerate(uids):
            path_line(inset, pos[:, uid], COLORS[index], STYLES[index], None, lw=0.85)
        inset.set_aspect("equal", adjustable="box")
        inset.set_title("USV path detail", fontsize=7, pad=2)
        inset.set_xlabel("x (m)", fontsize=7, labelpad=1)
        inset.set_ylabel("y (m)", fontsize=7, labelpad=1)
        inset.tick_params(labelsize=6)
        inset.xaxis.set_major_locator(MaxNLocator(3))
        inset.yaxis.set_major_locator(MaxNLocator(3))

    evidence = {"scene_id": record["scene_id"], "method": record["method"],
                "reason": record["reason"], "terminal_time_s": float(time[-1]),
                "frames": len(time), "constraint_violations": record["constraint_violations"],
                "deadlines_s": {str(j): deadlines[j] for j in tids},
                "task_events": selected_events, "selected_target_ids": tids,
                "selected_vessel_ids": uids}
    if kind == "crossing":
        distance = np.linalg.norm(pos[:, uids[0]] - pos[:, uids[1]], axis=1)
        ax_dist.plot(time, distance, color=COLORS[0], label="USV 4 to USV 5")
        ax_dist.axhline(safe, c="#D55E00", ls="--", label=f"collision threshold {safe:g} m")
        evidence["terminal_separation_m"] = float(distance[-1])
        finding = (f"Endpoint separation = {distance[-1]:.6f} m (< {safe:g} m); "
                   "USVs 4 and 5 were APPROACHING different targets j0 and j3. "
                   "Only the selected collision pair is shown in panel (a).")
    elif kind == "idle_target":
        distance = np.linalg.norm(pos[:, 8] - target[:, 0], axis=1)
        ax_dist.plot(time, distance, color=COLORS[0], label="idle USV 8 to target j0")
        ax_dist.axhline(safe, c="#D55E00", ls="--", label=f"collision threshold {safe:g} m")
        evidence["terminal_separation_m"] = float(distance[-1])
        evidence["usv8_idle_at_every_frame"] = bool(np.all(z["assignments"][:, 8] == -1))
        finding = (f"USV 8 remains IDLE; target j0 is never dispatched. Endpoint separation = "
                   f"{distance[-1]:.6f} m. No active j0 coalition: its logged gap is the "
                   "360-degree unavailable-coverage convention, and hold stays zero.")
    else:
        tid = tids[0]
        distances = np.linalg.norm(pos[:, uids] - target[:, tid, None], axis=2)
        for i, uid in enumerate(uids):
            ax_dist.plot(time, distances[:, i], color=COLORS[i], ls=STYLES[i], label=f"USV {uid}")
        ax_dist.axhspan(float(z["r_min"]), float(z["r_max"]), color="#009E73", alpha=0.12,
                       label=f"monitoring ring {float(z['r_min']):g}-{float(z['r_max']):g} m")
        evidence["terminal_ranges_m"] = distances[-1].tolist()
        if kind == "high_gap":
            evidence["max_hold_s"] = float(np.max(z["hold"][:, tid]))
            active = z["valid_counts"][:, tid] >= 3
            evidence["minimum_gap_when_three_valid_degrees"] = float(np.min(np.degrees(z["gaps"][active, tid])))
            finding = (f"Target j2 has 3 valid in-ring vessels in {int(active.sum())}/{len(time)} recorded frames; "
                       f"its smallest gap in those frames is {evidence['minimum_gap_when_three_valid_degrees']:.2f} degrees "
                       f"(limit {gap_limit:g}). Continuous hold never rises above {evidence['max_hold_s']:g} s.")
        else:
            at = next(e["time"] for e in selected_events if e["kind"] == "task_started" and e["target_id"] == tid)
            k = int(np.argmin(np.abs(time - at)))
            evidence.update(dispatch_time_s=at, dispatch_max_range_m=float(distances[k].max()),
                            terminal_max_range_m=float(distances[-1].max()),
                            maximum_valid_count=int(np.max(z["valid_counts"][:, tid])))
            finding = (f"High target j1 is dispatched at {at:.3f} s with {deadlines[tid]-at:.3f} s left; "
                       f"maximum crew range grows from {distances[k].max():.2f} to {distances[-1].max():.2f} m. "
                       "No j1 in-ring member is recorded; squares in (a) mark its dispatch frame.")
    ax_dist.set_title("(b) Physical separation / pursuit range", loc="left")
    ax_dist.set_ylabel("Distance (m)")
    ax_dist.set_ylim(bottom=0)
    ax_dist.legend(loc="lower left" if kind in ("crossing", "idle_target") else "best",
                   ncol=1 if kind in ("crossing", "idle_target") else (3 if len(uids) > 3 else 2),
                   fontsize=7.5)
    if kind in ("crossing", "idle_target"):
        ax_dist.scatter(time[-1], distance[-1], s=24, c="#D55E00", zorder=5)
        ax_dist.text(0.97, 0.95, f"terminal {distance[-1]:.6f} m", transform=ax_dist.transAxes,
                     ha="right", va="top", fontsize=8)

    for index, tid in enumerate(tids):
        ax_gap.plot(time, np.degrees(z["gaps"][:, tid]), color=COLORS[index], ls=STYLES[index],
                    label=f"target j{tid}")
        ax_hold.plot(time, z["hold"][:, tid], color=COLORS[index], ls=STYLES[index], label=f"target j{tid}")
    ax_gap.axhline(gap_limit, c="#222222", ls=":", label=f"coverage limit {gap_limit:g} deg")
    ax_gap.set_title("(c) Logged largest angular gap", loc="left")
    ax_gap.set_ylabel("Maximum gap (degrees)")
    ax_gap.set_ylim(0, 390)
    ax_gap.set_yticks([0, 90, 180, 270, 360])
    ax_gap.legend(loc="lower right", fontsize=7.5)
    ax_hold.axhline(hold_required, c="#222222", ls=":", label=f"required hold {hold_required:g} s")
    ax_hold.set_title("(d) Actual continuous valid hold", loc="left")
    ax_hold.set_ylabel("Continuous hold (s)")
    ax_hold.set_ylim(-0.4, hold_required * 1.16)
    ax_hold.legend(loc="upper left", fontsize=7.5)
    for ax in (ax_dist, ax_gap, ax_hold):
        timing_lines(ax, time, selected_events, tids, deadlines, label=ax is ax_dist)

    ledger = "; ".join(event_text(e) for e in selected_events)
    if not any(e["kind"] == "task_reinforced" for e in selected_events):
        ledger += "; no reinforcement"
    ledger += ". " + "; ".join(f"j{j} deadline {deadlines[j]:.3f} s" for j in tids)
    if all(deadlines[j] > time[-1] + 1e-7 for j in tids):
        ledger += " (beyond observed interval)"
    if kind == "idle_target":
        ledger += "; j0 never dispatched"
    fig.text(0.08, 0.177, "Event ledger: " + textwrap.fill(ledger, width=150),
             ha="left", va="top", fontsize=8, linespacing=1.5)
    fig.text(0.08, 0.121, textwrap.fill(finding, width=150), ha="left", va="top",
             fontsize=8.5, linespacing=1.5)
    fig.text(0.08, 0.055,
             "All stored control frames; no smoothing or resampling. Lines connect recorded samples; substep paths are not inferred.\n"
             f"Checkpoint SHA-256: {CHECKPOINT_SHA256[:20]}... | 30,000 RL world steps | 13,001 SAC updates | D=dispatch, R=reinforce.",
             ha="left", va="top", fontsize=7.5, color="0.35", linespacing=1.5)
    return fig, evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--scene-dir", type=Path, required=True, help="Frozen benchmarks_v12/dev directory only")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    root, dev = args.input_dir.resolve(), args.scene_dir.resolve()
    out = args.out.resolve() if args.out else root / "diagnostic_figures"
    manifest_path = dev / "manifest.json"
    manifest = load_json(manifest_path)
    if manifest.get("split") != "dev":
        raise ValueError("This script is restricted to the frozen development split.")
    protocol_path = root / "diagnostic_protocol.json"
    protocol = load_json(protocol_path)
    if protocol.get("split") != "dev" or protocol.get("main_acceptance_eligible") is not False:
        raise ValueError("Expected a non-acceptance development diagnostic protocol.")
    lookup = {s["id"]: s for group in manifest["groups"] for s in group["scenes"]}
    out.mkdir(parents=True, exist_ok=True)
    configure_style()
    receipt = dict(schema="usv-v12-diagnostic-figures-v1", identity=IDENTITY,
                   formal_evaluation=False, simulation_executed=False,
                   smoothing=False, downsampling=False, pdf_fonttype=42, png_dpi=300,
                   matplotlib_version=matplotlib.__version__, numpy_version=np.__version__,
                   script_sha256=sha256(Path(__file__)), checkpoint_sha256=CHECKPOINT_SHA256,
                   dev_manifest_sha256=sha256(manifest_path),
                   diagnostic_protocol_sha256=sha256(protocol_path), figures=[])
    for case in CASES:
        episode_path = root / "episodes" / case["group"] / case["method"] / "seed-41" / f"dev-{case['group']}-{case['seed']}.json"
        record = load_json(episode_path)
        if record.get("checkpoint_sha256") != CHECKPOINT_SHA256:
            raise ValueError("The selected episode does not use the declared early diagnostic checkpoint.")
        entry = lookup[record["scene_id"]]
        scene_path = child(dev, entry["path"])
        scene = load_json(scene_path)
        if scene.get("split") != "dev" or sha256(scene_path) != record["scene_sha256"]:
            raise ValueError("Frozen dev scene identity mismatch.")
        trajectory_path, events_path = child(root, record["trajectory"]), child(root, record["events"])
        with np.load(trajectory_path, allow_pickle=False) as source:
            z = {key: source[key] for key in source.files}
        if not np.all(np.diff(z["time"]) > 0):
            raise ValueError("Physical time must be strictly increasing.")
        events = [json.loads(line) for line in events_path.read_text().splitlines() if line.strip()]
        fig, evidence = build_figure(case, record, scene, events, z)
        base = out / f"fig_v12_{case['name']}_{case['seed']}"
        outputs = []
        for extension in ("pdf", "png"):
            path = base.with_suffix(f".{extension}")
            metadata = {"Title": f"{case['title']} | {IDENTITY}", "Author": "USV foundation diagnostic plotting script"}
            fig.savefig(path, dpi=300, metadata=metadata)
            outputs.append(dict(path=str(path), sha256=sha256(path), bytes=path.stat().st_size))
        plt.close(fig)
        evidence.update(inputs=[dict(path=str(p), sha256=sha256(p)) for p in (episode_path, trajectory_path, events_path, scene_path)],
                        outputs=outputs)
        receipt["figures"].append(evidence)
        print(json.dumps({"case": case["name"], "frames": evidence["frames"], "outputs": outputs}), flush=True)
    (out / "diagnostic_figure_provenance.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
