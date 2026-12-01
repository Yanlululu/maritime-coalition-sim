"""Plot the positions, task events and optional course observations in one run record."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np


TEAL = "#19716f"
ORANGE = "#af5b19"
INK = "#273849"
PALE = "#d0d9e0"
PURPLE = "#724a85"
RED = "#a03143"


def _legend(ax, handles, columns):
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.20),
              ncol=columns, frameon=False, borderaxespad=0, columnspacing=1.0,
              handlelength=1.7, handletextpad=0.5, labelspacing=0.4)


def _site_labels(ax, sites):
    if not sites:
        return
    points = np.asarray([xy for _, xy in sites])
    center = points.mean(axis=0)
    occupied = {}
    for i, (label, xy) in enumerate(sites):
        dx, dy = xy - center
        if np.hypot(dx, dy) < 1e-9:
            angle = np.pi / 4 + i * 2 * np.pi / len(sites)
            dx, dy = np.cos(angle), np.sin(angle)
        above = 1 if dy >= 0 else -1
        if abs(dx) >= 0.6 * abs(dy):
            side = 1 if dx > 0 else -1
            xoff, yoff = side * 14, above * 8
            align = "left" if side > 0 else "right"
        else:
            xoff, yoff, align = 0, above * 15, "center"
        # Stagger close labels extending into the same outer quadrant.
        start = ax.transData.transform(xy) * (72 / ax.figure.dpi)
        lane = occupied.setdefault((align, above), [])
        while any(abs(start[0] + xoff - x) < 80 and abs(start[1] + yoff - y) < 12
                  for x, y in lane):
            yoff += above * 12
        lane.append((start[0] + xoff, start[1] + yoff))
        ax.annotate(label, xy, xytext=(xoff, yoff), textcoords="offset points",
                    ha=align, va="bottom" if above > 0 else "top", size=8, color=ORANGE,
                    arrowprops={"arrowstyle": "-", "color": ORANGE, "lw": 0.7,
                                "shrinkA": 1.5, "shrinkB": 4}, zorder=5)


def _tracks(ax, frames, labels, vessel, changes, tr):
    sites = []
    for field, color, style in (("vessel_xy", TEAL, "-"), ("site_xy", ORANGE, "--")):
        names = dict.fromkeys(name for frame in frames for name in frame[field])
        for name in names:
            points = np.asarray([frame[field].get(name, (np.nan, np.nan)) for frame in frames],
                                dtype=float)
            valid = np.flatnonzero(np.isfinite(points).all(axis=1))
            if not valid.size:
                continue
            first, last = points[valid[[0, -1]]]
            width = 2.8 if field == "vessel_xy" and name == vessel and changes else 1.7
            ax.plot(*points.T, color=color, linestyle=style, lw=width, zorder=2)
            ax.plot(*first, "o", mec=color, mfc="white", ms=6.8, mew=1.35, zorder=3)
            ax.plot(*last, "s", mec="white", mfc=color, ms=5.3, mew=0.6, zorder=4)
            if field == "site_xy":
                sites.append((labels.get(name, str(name)), first))
            else:
                ax.annotate(str(name), first, xytext=(4, 6), textcoords="offset points",
                            ha="left", color=color, size=8)
    for _, _, xy in changes:
        if xy is not None:
            ax.plot(*xy, marker="P", color=PURPLE, mec="white", mew=0.7, ms=9, zorder=5)
    ax.set(title=tr("艇与虚拟采样点航迹", "Vessel and virtual sampling-site tracks"),
           xlabel=tr("X 位置（米）", "X position (m)"), ylabel=tr("Y 位置（米）", "Y position (m)"))
    ax.set_aspect("equal", adjustable="box")
    ax.margins(0.18)
    _site_labels(ax, sites)
    handles = [
        Line2D([], [], color=TEAL, lw=1.8, label=tr("艇", "Vessel")),
        Line2D([], [], color=ORANGE, ls="--", lw=1.8, label=tr("虚拟采样点", "Virtual sampling site")),
        Line2D([], [], color=INK, ls="none", marker="o", mfc="white", label=tr("起始位置", "First position")),
        Line2D([], [], color=INK, ls="none", marker="s", ms=5, label=tr("结束位置", "Last position")),
    ]
    if any(xy is not None for _, _, xy in changes):
        handles.append(Line2D([], [], ls="none", marker="P", color=PURPLE,
                              label=tr(f"{vessel} 换班位置", f"{vessel} task change")))
    _legend(ax, handles, 2)


def _timeline(ax, tasks, events, times, labels, tr):
    shown = set()
    has_publication_events = any(e.get("kind") == "task_available" for e in events)
    for row, task in enumerate(tasks):
        task_id = task["id"]
        entries = [e for e in events if e.get("task") == task_id]
        by_kind = {e["kind"]: e["time_s"] for e in entries}
        start = task.get("start_s")
        end = task.get("finish_s")
        if end is None:
            end = by_kind.get("completed_and_released")
        expired = by_kind.get("task_deadline", task.get("expired_s"))
        observed_end = min(value for value in (end, expired, times[-1]) if value is not None)
        released = by_kind.get("task_available")
        if released is None and not has_publication_events:
            released = task.get("release_s")
        if released is not None and times[0] <= released <= times[-1]:
            waiting_until = observed_end if start is None else min(start, observed_end)
            if waiting_until > released:
                ax.plot([released, waiting_until], [row, row], color=INK, ls=":", lw=1.2, zorder=1)
                shown.add("waiting")
            ax.plot(released, row, "o", mec=INK, mfc="white", ms=6.6, zorder=3)
            shown.add("release")
        if start is not None:
            ax.plot([start, observed_end], [row, row], color=PALE, lw=7,
                    solid_capstyle="butt", zorder=1)
            shown.add("executing")
        holding = None
        interruptions = []
        for event in entries:
            t, kind = event["time_s"], event["kind"]
            if t > observed_end:
                continue
            if kind == "hold_started":
                holding = t
                shown.add("holding")
            elif kind == "hold_interrupted":
                if holding is not None:
                    ax.hlines(row, holding, t, color=TEAL, lw=3, zorder=2)
                holding = None
                interruptions.append(t)
        if holding is not None:
            ax.hlines(row, holding, observed_end, color=TEAL, lw=3, zorder=2)
        if interruptions:
            ax.scatter(interruptions, [row] * len(interruptions), marker="x", color=ORANGE, s=31,
                       linewidths=1.3, zorder=4)
            shown.add("interrupted")
        if end is not None:
            ax.plot(end, row, "D", ms=5.6, mfc=TEAL, mec="white", mew=0.5, zorder=5)
            ax.annotate(f"{end:g} s", (end, row), xytext=(-2, 7), textcoords="offset points",
                        ha="right", size=8, color=INK)
            shown.add("completed")
        if expired is not None:
            ax.plot(expired, row, marker="X", ms=8, mfc=RED, mec="white", mew=0.6, zorder=5)
            ax.annotate(f"{expired:g} s", (expired, row), xytext=(-2, 7), textcoords="offset points",
                        ha="right", size=8, color=RED)
            shown.add("expired")
    ax.set(title=tr("采样任务执行记录", "Sampling-task timeline"), xlabel=tr("时间（秒）", "Time (s)"))
    ax.set_yticks(range(len(tasks)), labels=[labels[x["id"]] for x in tasks])
    ax.set_ylim(max(len(tasks) - 0.45, 0.55), -0.55)
    span = max(times[-1] - times[0], 0.5)
    ax.set_xlim(times[0] - 0.025 * span, times[-1] + 0.045 * span)
    handles = {
        "release": Line2D([], [], marker="o", mec=INK, mfc="white", ls="none", label=tr("已发布", "Released")),
        "waiting": Line2D([], [], color=INK, ls=":", label=tr("等待组队", "Awaiting team")),
        "executing": Line2D([], [], color=PALE, lw=5, label=tr("执行中", "Executing")),
        "holding": Line2D([], [], color=TEAL, lw=3, label=tr("连续有效", "Valid hold")),
        "interrupted": Line2D([], [], marker="x", color=ORANGE, ls="none", label=tr("保持中断", "Interrupted")),
        "completed": Line2D([], [], marker="D", ms=5, color=TEAL, ls="none", label=tr("确认完成", "Confirmed")),
        "expired": Line2D([], [], marker="X", color=RED, ls="none", label=tr("任务超期", "Task expired")),
    }
    if shown:
        _legend(ax, [handle for kind, handle in handles.items() if kind in shown], 3)


def _assignments(frames, events):
    """Read real changes of task per vessel, retaining the position at handover."""
    locations = {f["time_s"]: f["vessel_xy"] for f in frames}
    records = {}
    for e in events:
        if e.get("kind") == "assigned" and e.get("task") is not None:
            t, name = e["time_s"], e["vessel"]
            xy = e.get("vessel_xy", locations.get(t, {}).get(name))
            records.setdefault(name, {})[t] = (e["task"], xy)
    # Older traces may only identify the active task in control records.
    for f in frames:
        for control in f.get("control_for_next_interval", []):
            name, task = control["vessel_id"], control.get("task_id")
            if task is not None:
                records.setdefault(name, {}).setdefault(f["time_s"], (task, f["vessel_xy"].get(name)))
    assignments = {}
    for name, entries in records.items():
        history = []
        for t, (task, xy) in sorted(entries.items()):
            if not history or task != history[-1][1]:
                history.append((t, task, xy))
        assignments[name] = history
    return assignments


def _heading_data(frames, assignments):
    samples = {}
    for i, frame in enumerate(frames):
        for control in frame.get("control_for_next_interval", []):
            if "reference_heading_rad" in control and "measured_heading_rad" in control:
                name = control["vessel_id"]
                samples.setdefault(name, {})[i] = (control["measured_heading_rad"],
                                                    control["reference_heading_rad"])
    if not samples:
        return None
    # Prefer an actual task change, then the most complete reference observations.
    name = min(samples, key=lambda v: (-max(0, len(assignments.get(v, [])) - 1),
                                       -len(samples[v]), v))
    measured = []
    reference = []
    for i, frame in enumerate(frames):
        here, desired = samples[name].get(i, (np.nan, np.nan))
        state = frame.get("vessel_motion", {}).get(name, {})
        measured.append(state.get("heading_rad", here))
        reference.append(desired)
    return name, measured, reference


def _angle_trace(times, radians, switches=()):
    # Break at angular wrap discontinuities and preserve missing intervals as gaps.
    degrees = (np.rad2deg(radians) + 180) % 360 - 180
    wraps = np.flatnonzero(np.abs(np.diff(degrees)) > 180) + 1
    boundaries = np.searchsorted(times, switches)
    breaks = np.union1d(wraps, boundaries).astype(int)
    return np.insert(times, breaks, np.nan), np.insert(degrees, breaks, np.nan)


def plot_run(result, destination):
    frames, tasks = result.get("frames"), result.get("tasks")
    if not isinstance(frames, list) or not frames or not isinstance(tasks, list) or not tasks:
        raise ValueError("Expected a single recorded run with nonempty frames and tasks.")
    times = np.array([frame["time_s"] for frame in frames], dtype=float)
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Recorded frame times must be finite and strictly increasing.")
    events = result.get("events", [])
    assignments = _assignments(frames, events)
    heading = _heading_data(frames, assignments)
    representative = heading[0] if heading else min(
        assignments, key=lambda name: (-len(assignments[name]), name), default=None)
    changes = assignments.get(representative, [])[1:]
    available = {font.name for font in font_manager.fontManager.ttflist}
    family = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
                               "PingFang SC", "SimHei") if f in available), None)

    def tr(chinese, english):
        return chinese if family else english

    labels = {}
    for task in tasks:
        task_id = task["id"]
        label = str(task.get("label") or task_id)
        labels[task_id] = tr(label, label if label.isascii() else str(task_id))
    settings = {"font.family": family or "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold",
                "axes.titlelocation": "left", "axes.titlepad": 8, "axes.labelcolor": INK,
                "text.color": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": PALE,
                "axes.spines.top": False, "axes.spines.right": False, "legend.fontsize": 8.5,
                "axes.unicode_minus": False, "savefig.facecolor": "white"}
    with plt.rc_context(settings):
        figure = plt.figure(figsize=(11.8, 7.0 if heading else 4.9), layout="constrained")
        try:
            grid = figure.add_gridspec(2 if heading else 1, 2, width_ratios=(1, 1.08))
            map_ax = figure.add_subplot(grid[:, 0])
            schedule_ax = figure.add_subplot(grid[0, 1])
            _tracks(map_ax, frames, labels, representative, changes, tr)
            _timeline(schedule_ax, tasks, events, times, labels, tr)
            axes = [map_ax, schedule_ax]
            if heading:
                name, measured, reference = heading
                heading_ax = figure.add_subplot(grid[1, 1], sharex=schedule_ax)
                line, = heading_ax.plot(*_angle_trace(times, measured), color=TEAL, lw=1.8,
                                        label=tr("实测航向", "Measured"))
                switch_times = [t for t, _, _ in changes]
                ref, = heading_ax.plot(*_angle_trace(times, reference, switch_times),
                                       color=ORANGE, ls="--", lw=1.5,
                                       label=tr("预定航向", "Reference"))
                heading_ax.set(title=tr(f"{name} 的航向", f"Heading of {name}"),
                               xlabel=tr("时间（秒）", "Time (s)"),
                               ylabel=tr("航向（度）", "Heading (deg)"))
                heading_ax.yaxis.set_major_locator(MaxNLocator(5))
                handles = [line, ref]
                if changes:
                    last_label = -np.inf
                    for t, task, _ in changes:
                        heading_ax.axvline(t, ls=":", lw=1.1, color=PURPLE, zorder=1)
                        if t - last_label >= max(times[-1] - times[0], 0.5) * 0.23:
                            heading_ax.annotate(labels.get(task, str(task)), (t, 0.97),
                                                xycoords=heading_ax.get_xaxis_transform(),
                                                xytext=(3, 0), textcoords="offset points",
                                                ha="left", va="top", color=PURPLE, size=7.8,
                                                bbox={"fc": "white", "ec": "none", "alpha": 0.85, "pad": 1})
                            last_label = t
                    handles.append(Line2D([], [], color=PURPLE, ls=":", label=tr("换班", "Task change")))
                _legend(heading_ax, handles, len(handles))
                axes.append(heading_ax)
            for axis in axes:
                axis.set_axisbelow(True)
                axis.grid(axis="x" if axis is schedule_ax else "both", color="#e5ebef", lw=0.7)
                axis.tick_params(length=3, width=0.6, labelsize=9)
                axis.xaxis.set_major_locator(MaxNLocator(6))
            nv = len({name for f in frames for name in f["vessel_xy"]})
            finished = sum(task.get("finish_s") is not None for task in tasks)
            outcomes = {"deadline": tr("超时", "timed out"),
                        "task_deadline": tr("有任务超期", "task deadline reached"),
                        "clearance_violation": tr("安全间距违规", "clearance violation")}
            title = tr(f"海上巡测记录   ·   {nv} 艘艇   ·   {finished}/{len(tasks)} 项确认   ·   {times[-1]:g} 秒",
                       f"Marine survey   |   {nv} vessels   |   {finished}/{len(tasks)} tasks confirmed   |   {times[-1]:g} s")
            if result.get("outcome") in outcomes:
                title += "   ·   " + outcomes[result["outcome"]]
            figure.suptitle(title, ha="left", x=0.015, weight="bold", fontsize=14)
            destination = Path(destination)
            destination.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(destination, format="png", dpi=170, bbox_inches="tight", pad_inches=0.12)
        finally:
            plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="One recorded simulation run in JSON format")
    parser.add_argument("output", type=Path, help="Destination PNG")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png" or args.output.resolve() == args.input.resolve():
        parser.error("Select a separate .png destination.")
    result = json.loads(args.input.read_text(encoding="utf-8-sig"))
    plot_run(result, args.output)


if __name__ == "__main__":
    main()
