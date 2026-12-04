"""Plot the first preselected evaluation seed, including unsuccessful episodes."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch
import numpy as np


COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#6F55A0", "#B68C00",
          "#0098B8", "#8F4D30", "#626F2D", "#404D77", "#BF4968", "#437A65"]
INK = "#263840"


def _tracks(ax, row, out):
    with np.load(out / row["track"], allow_pickle=False) as log:
        boats = log["state"][:, :, :2]
        buoys, times = log["target_pos"], log["time"]
        for i in range(boats.shape[1]):
            north, east = boats[:, i, :].T
            color = COLORS[i % len(COLORS)]
            ax.plot(east, north, color=color, lw=1.5, zorder=3)
            ax.scatter(east[0], north[0], edgecolor=color, facecolor="white", s=19, lw=1.1, zorder=4)
            ax.scatter(east[-1], north[-1], color=color, s=17, zorder=5)
        for j in range(buoys.shape[1]):
            north, east = buoys[:, j, :].T
            ax.plot(east, north, color=INK, linestyle=":", linewidth=2, zorder=4)
            ax.scatter(east[-1], north[-1], marker="x", c=INK, s=36, lw=1.3, zorder=5)
            if buoys.shape[1] == 1:
                for radius in (float(log["r_min"]), float(log["r_max"])):
                    ax.add_patch(Circle((east[-1], north[-1]), radius, fill=False,
                                        edgecolor="#82959A", linestyle="--", linewidth=.8))
            else:
                ax.annotate(str(j + 1), (east[-1], north[-1]), xytext=(4, 3),
                            textcoords="offset points", fontsize=8, color=INK)
    status = {"success": "complete", "collision": "collision", "timeout": "timeout"}
    method = {"attention": "Attention", "nearest": "Nearest", "shared_SAC": "Shared SAC"}[row["method"]]
    ax.set_title(f"{row['n_usv']} USVs  ·  {method}", loc="left", color=INK, fontsize=12, weight="bold", pad=7)
    ax.text(.985, .982, f"{status[row['reason']]}  /  {times[-1]:.2f} s", transform=ax.transAxes,
            ha="right", va="top", fontsize=8.3, color="#475D66",
            bbox={"facecolor":"white", "edgecolor":"none", "alpha":.9, "pad":2})
    ax.set(xlabel="East (m)", ylabel="North (m)", aspect="equal")
    ax.margins(.15)
    ax.grid(color="#DDE5E6", linewidth=.5, zorder=0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#85959A")
    ax.tick_params(labelsize=8, color="#85959A")


def plot_examples(out, episodes):
    out = Path(out)
    first_seed = min(row["seed"] for row in episodes)
    example = [row for row in episodes if row["seed"] == first_seed]
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    for level, title, filename in [("single", "Single-target APF ring observation", "single_tracks"),
                                   ("batch", "Multi-target APF observation under paired schedules", "batch_tracks")]:
        rows = [row for row in example if row["level"] == level]
        if not rows:
            continue
        ncols = min(len(rows), 2)
        nrows = (len(rows) + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, squeeze=False,
                                 figsize=(5.1 * ncols, 3.8 * nrows + .76), layout="constrained")
        for ax, row in zip(axes.flat, rows):
            _tracks(ax, row, out)
        for ax in list(axes.flat)[len(rows):]:
            ax.set_visible(False)
        fig.suptitle(f"{title}  |  Seed {first_seed}", fontsize=15, color=INK, weight="bold")
        handles = [Line2D([], [], color="#526B75", marker="o", markerfacecolor="white", ls="none", label="USV start"),
                   Line2D([], [], color="#526B75", marker="o", ls="none", label="USV stop"),
                   Line2D([], [], color=INK, ls=":", marker="x", label="APF target path and final position")]
        if level == "single":
            handles.append(Line2D([], [], color="#82959A", ls="--", label="Final observation annulus"))
        fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=9)
        fig.savefig(figures / f"{filename}.png", dpi=180, facecolor="white")
        fig.savefig(figures / f"{filename}.pdf", facecolor="white")
        plt.close(fig)
    successes = [e for e in episodes if e["level"] == "batch" and e["reason"] == "success"]
    if successes:
        selected = min(successes, key=lambda e: (e["method"] != "attention", int(e["seed"]), int(e["n_usv"])))
        plot_handoff(out, selected)


def plot_handoff(out, row):
    """Illustrative completed mission. Selection by success is explicit in the title."""
    with np.load(out / row["track"], allow_pickle=False) as trace:
        t, assignments = trace["time"], trace["assignments"]
        completed = trace["completion_times"]
        start_positions = trace["state"][0, :, :2]
    colors = ["#0072B2", "#D55E00", "#009E73", "#8D68A4", "#BB9400"]
    fig, (map_ax, timeline) = plt.subplots(1, 2, figsize=(11.3, 4.7), layout="constrained")
    _tracks(map_ax, row, out)
    for i, (north, east) in enumerate(start_positions):
        map_ax.annotate(f"U{i + 1}", (east, north), xytext=(3, 3), textcoords="offset points",
                        color=COLORS[i % len(COLORS)], fontsize=7.5)
    for boat, history in enumerate(assignments[:-1].T):
        boundaries = np.r_[0, np.flatnonzero(np.diff(history)) + 1, len(history)]
        for a, b in zip(boundaries[:-1], boundaries[1:]):
            target = int(history[a])
            color = colors[target % len(colors)] if target >= 0 else "#DFE5E7"
            timeline.broken_barh([(t[a], t[b] - t[a])], (boat + .7, .59), facecolor=color)
    for target, when in enumerate(completed):
        timeline.axvline(when, lw=1.0, color=colors[target % len(colors)], linestyle="--")
    timeline.set(xlabel="Simulation time (s)", ylabel="USV", xlim=(0, t[-1] * 1.025),
                 ylim=(assignments.shape[1] + .65, .35), yticks=np.arange(1, assignments.shape[1] + 1))
    timeline.set_title("Coalition membership", loc="left", fontsize=12, weight="bold", color=INK)
    timeline.grid(axis="x", color="#DFE5E7", lw=.6)
    timeline.set_axisbelow(True)
    for spine in ("top", "right"):
        timeline.spines[spine].set_visible(False)
    handles = [Patch(facecolor=colors[i % len(colors)], label=f"Target {i + 1}") for i in range(len(completed))]
    handles += [Patch(facecolor="#DFE5E7", label="Waiting"),
                Line2D([], [], color=INK, ls="--", label="Confirmation")]
    fig.legend(handles=handles, loc="outside lower center", ncol=min(6, len(handles)), frameon=False, fontsize=9)
    fig.suptitle(f"Completed mission example  |  {row['method']}  |  Seed {row['seed']}", fontsize=14, color=INK, weight="bold")
    fig.savefig(out / "figures/handoff.png", dpi=180, facecolor="white")
    fig.savefig(out / "figures/handoff.pdf", facecolor="white")
    plt.close(fig)
