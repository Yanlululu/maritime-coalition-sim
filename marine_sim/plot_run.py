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


def _legend(ax, handles, columns):
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.20),
              ncol=columns, frameon=False, borderaxespad=0, columnspacing=1.0,
              handlelength=1.7, handletextpad=0.5, labelspacing=0.4)


def _tracks(ax, frames, tr):
    for field, color, style in (("vessel_xy", TEAL, "-"), ("site_xy", ORANGE, "--")):
        names = dict.fromkeys(name for frame in frames for name in frame[field])
        for index, name in enumerate(names):
            points = np.asarray([frame[field].get(name, (np.nan, np.nan)) for frame in frames],
                                dtype=float)
            valid = np.flatnonzero(np.isfinite(points).all(axis=1))
            if not valid.size:
                continue
            first, last = points[valid[[0, -1]]]
            ax.plot(*points.T, color=color, linestyle=style, lw=1.7, zorder=2)
            ax.plot(*first, "o", mec=color, mfc="white", ms=6.8, mew=1.35, zorder=3)
            ax.plot(*last, "s", mec="white", mfc=color, ms=5.3, mew=0.6, zorder=4)
            # Site endpoints may coincide. Stagger their labels around the start markers.
            if field == "site_xy":
                offset = (6, 6 + 3 * (index // 2)) if index % 2 == 0 else (-6, -11 - 3 * (index // 2))
            else:
                offset = (4, 6)
            ax.annotate(str(name), first, xytext=offset, textcoords="offset points",
                        ha="left" if offset[0] > 0 else "right", color=color, size=8)
    ax.set(title=tr("艇与虚拟采样点航迹", "Vessel and virtual sampling-site tracks"),
           xlabel=tr("X 位置（米）", "X position (m)"), ylabel=tr("Y 位置（米）", "Y position (m)"))
    ax.set_aspect("equal", adjustable="box")
    ax.margins(0.18)
    _legend(ax, [
        Line2D([], [], color=TEAL, lw=1.8, label=tr("艇", "Vessel")),
        Line2D([], [], color=ORANGE, ls="--", lw=1.8, label=tr("虚拟采样点", "Virtual sampling site")),
        Line2D([], [], color=INK, ls="none", marker="o", mfc="white", label=tr("起始位置", "First position")),
        Line2D([], [], color=INK, ls="none", marker="s", ms=5, label=tr("结束位置", "Last position")),
    ], 2)


def _timeline(ax, tasks, events, times, tr):
    rank = {task["id"]: i for i, task in enumerate(tasks)}
    for row, task in enumerate(tasks):
        task_id = task["id"]
        start, end = task["start_s"], task["finish_s"]
        observed_end = end if end is not None else times[-1]
        if start is not None:
            ax.plot([start, observed_end], [row, row], color=PALE, lw=7,
                    solid_capstyle="butt", zorder=1)
        first_hold = None
        holding = None
        interruptions = []
        for event in events:
            if event.get("task") != task_id:
                continue
            t, kind = event["time_s"], event["kind"]
            if kind == "hold_started":
                if first_hold is None:
                    first_hold = t
                holding = t
            elif kind == "hold_interrupted":
                if holding is not None:
                    ax.hlines(row, holding, t, color=TEAL, lw=3, zorder=2)
                holding = None
                interruptions.append(t)
        if holding is not None:
            ax.hlines(row, holding, observed_end, color=TEAL, lw=3, zorder=2)
        if first_hold is not None:
            ax.plot(first_hold, row, "^", ms=6, mfc="white", mec=TEAL, zorder=3)
        if interruptions:
            ax.scatter(interruptions, [row] * len(interruptions), marker="x", color=ORANGE, s=31,
                       linewidths=1.3, zorder=4)
        if end is not None:
            ax.plot(end, row, "D", ms=5.6, mfc=TEAL, mec="white", mew=0.5, zorder=5)
            ax.annotate(f"{end:g} s", (end, row), xytext=(-2, 7), textcoords="offset points",
                        ha="right", size=8, color=INK)
    ax.set(title=tr("采样任务执行记录", "Sampling-task timeline"), xlabel=tr("时间（秒）", "Time (s)"))
    ax.set_yticks(list(rank.values()), labels=[str(x) for x in rank])
    ax.set_ylim(max(len(tasks) - 0.45, 0.55), -0.55)
    span = max(times[-1] - times[0], 0.5)
    ax.set_xlim(times[0] - 0.025 * span, times[-1] + 0.045 * span)
    _legend(ax, [
        Line2D([], [], color=PALE, lw=5, label=tr("执行中", "Executing")),
        Line2D([], [], color=TEAL, lw=3, label=tr("连续有效", "Valid hold")),
        Line2D([], [], marker="^", mec=TEAL, mfc="white", ls="none", label=tr("首次有效", "First valid")),
        Line2D([], [], marker="x", color=ORANGE, ls="none", label=tr("保持中断", "Interrupted")),
        Line2D([], [], marker="D", ms=5, color=TEAL, ls="none", label=tr("确认完成", "Confirmed")),
    ], 3)


def _heading_data(frames):
    samples = {}
    for i, frame in enumerate(frames):
        for control in frame.get("control_for_next_interval", []):
            if "reference_heading_rad" in control and "measured_heading_rad" in control:
                name = control["vessel_id"]
                samples.setdefault(name, {})[i] = (control["measured_heading_rad"],
                                                    control["reference_heading_rad"])
    if not samples:
        return None
    # Pick the vessel with the most actual reference observations. Ties use its ID.
    name = min(samples, key=lambda v: (-len(samples[v]), v))
    measured = []
    reference = []
    for i, frame in enumerate(frames):
        here, desired = samples[name].get(i, (np.nan, np.nan))
        state = frame.get("vessel_motion", {}).get(name, {})
        measured.append(state.get("heading_rad", here))
        reference.append(desired)
    return name, measured, reference


def _angle_trace(times, radians):
    # Break at angular wrap discontinuities and preserve missing intervals as gaps.
    degrees = (np.rad2deg(radians) + 180) % 360 - 180
    breaks = np.flatnonzero(np.abs(np.diff(degrees)) > 180) + 1
    return np.insert(times, breaks, np.nan), np.insert(degrees, breaks, np.nan)


def plot_run(result, destination):
    frames, tasks = result.get("frames"), result.get("tasks")
    if not isinstance(frames, list) or not frames or not isinstance(tasks, list) or not tasks:
        raise ValueError("Expected a single recorded run with nonempty frames and tasks.")
    times = np.array([frame["time_s"] for frame in frames], dtype=float)
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Recorded frame times must be finite and strictly increasing.")
    heading = _heading_data(frames)
    available = {font.name for font in font_manager.fontManager.ttflist}
    family = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
                               "PingFang SC", "SimHei") if f in available), None)

    def tr(chinese, english):
        return chinese if family else english

    settings = {"font.family": family or "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold",
                "axes.titlelocation": "left", "axes.titlepad": 8, "axes.labelcolor": INK,
                "text.color": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": PALE,
                "axes.spines.top": False, "axes.spines.right": False, "legend.fontsize": 8.5,
                "axes.unicode_minus": False, "savefig.facecolor": "white"}
    with plt.rc_context(settings):
        figure = plt.figure(figsize=(11, 6.9 if heading else 4.9), layout="constrained")
        try:
            grid = figure.add_gridspec(2 if heading else 1, 2, width_ratios=(1, 1.08))
            map_ax = figure.add_subplot(grid[:, 0])
            schedule_ax = figure.add_subplot(grid[0, 1])
            _tracks(map_ax, frames, tr)
            _timeline(schedule_ax, tasks, result.get("events", []), times, tr)
            axes = [map_ax, schedule_ax]
            if heading:
                name, measured, reference = heading
                heading_ax = figure.add_subplot(grid[1, 1], sharex=schedule_ax)
                line, = heading_ax.plot(*_angle_trace(times, measured), color=TEAL, lw=1.8,
                                        label=tr("实测航向", "Measured"))
                ref, = heading_ax.plot(*_angle_trace(times, reference), color=ORANGE, ls="--", lw=1.5,
                                       label=tr("预定航向", "Reference"))
                heading_ax.set(title=tr(f"{name} 的航向", f"Heading of {name}"),
                               xlabel=tr("时间（秒）", "Time (s)"),
                               ylabel=tr("航向（度）", "Heading (deg)"))
                heading_ax.yaxis.set_major_locator(MaxNLocator(5))
                _legend(heading_ax, [line, ref], 2)
                axes.append(heading_ax)
            for axis in axes:
                axis.set_axisbelow(True)
                axis.grid(axis="x" if axis is schedule_ax else "both", color="#e5ebef", lw=0.7)
                axis.tick_params(length=3, width=0.6, labelsize=9)
                axis.xaxis.set_major_locator(MaxNLocator(6))
            nv = len({name for f in frames for name in f["vessel_xy"]})
            finished = sum(task["finish_s"] is not None for task in tasks)
            outcomes = {"deadline": tr("超时", "timed out"),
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
