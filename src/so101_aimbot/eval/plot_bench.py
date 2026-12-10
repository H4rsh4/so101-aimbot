"""Figures for one Gridshot pipeline benchmark run."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

Row = dict[str, Any]

# Exclusive phases of one target's cycle; they sum to the time per target.
PHASES: list[tuple[str, str, str]] = [
    ("wait_ms", "Waiting for fresh frame", "#8A9BC4"),
    ("plan_ms", "Planning + IK", "#A66CC1"),
    ("motion_ms", "Arm moving", "#E8A838"),
    ("settle_ms", "Arm settling", "#D9663B"),
    ("click_ms", "Clicking", "#2E9E6A"),
    ("other_ms", "Other", "#C9D1DE"),
]
CORRECTION_COLORS = {0: "#2E9E6A", 1: "#E8A838", 2: "#D9663B"}
ABORT_COLOR = "#C0392B"
INK = "#1E293B"
MUTED = "#64748B"


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
            "axes.titlesize": 12,
            "axes.titleweight": "600",
            "axes.titlelocation": "left",
            "axes.labelsize": 10,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "figure.facecolor": "#F6F8FC",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#B8C4D9",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#E3E8F0",
            "legend.frameon": False,
        }
    )


def _save(fig: plt.Figure, path: Path) -> Path:
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def _hits(targets: list[Row]) -> list[Row]:
    return [t for t in targets if t["outcome"] == "hit"]


def _empty(ax: plt.Axes, message: str = "No data") -> None:
    ax.text(0.5, 0.5, message, ha="center", va="center", color=MUTED, transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])


# --------------------------------------------------------------------- panels


def draw_kpi(ax: plt.Axes, value: str, label: str, caption: str) -> None:
    ax.axis("off")
    ax.add_patch(
        FancyBboxPatch(
            (0.03, 0.06), 0.94, 0.88,
            boxstyle="round,pad=0.0,rounding_size=0.08",
            transform=ax.transAxes, facecolor="#FFFFFF", edgecolor="#D5DCE8", linewidth=1.0,
        )
    )
    ax.text(0.5, 0.74, label, ha="center", va="center", fontsize=10, color=MUTED,
            transform=ax.transAxes)
    ax.text(0.5, 0.45, value, ha="center", va="center", fontsize=22, fontweight="bold",
            color=INK, transform=ax.transAxes)
    ax.text(0.5, 0.18, caption, ha="center", va="center", fontsize=8.5, color=MUTED,
            transform=ax.transAxes)


def draw_budget_bar(ax: plt.Axes, summary: dict[str, Any]) -> None:
    """One horizontal bar: average time per target split into phases."""
    budget = summary["time_budget_ms"]
    total = sum(budget.values())
    if total <= 0:
        _empty(ax)
        return
    left = 0.0
    for key, label, color in PHASES:
        ms = budget.get(key, 0.0)
        ax.barh(0.45, ms, left=left, color=color, edgecolor="white", linewidth=1.5, height=0.5,
                label=f"{label}  {ms:.0f} ms ({100 * ms / total:.0f}%)")
        if ms / total > 0.07:
            ax.text(left + ms / 2, 0.45, f"{ms:.0f}", ha="center", va="center",
                    color="white", fontsize=10, fontweight="bold")
        left += ms
    ax.set_xlim(0, total * 1.02)
    ax.set_ylim(-1.0, 0.8)
    ax.set_yticks([])
    ax.set_xlabel("Milliseconds per target")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Where the time goes: {total:.0f} ms per target")
    ax.legend(loc="lower center", ncol=2, fontsize=9)


def draw_cumulative_hits(ax: plt.Axes, targets: list[Row], duration_s: float) -> None:
    hits = _hits(targets)
    if not hits:
        _empty(ax)
        return
    t = [0.0] + [float(h["t_s"]) for h in hits] + [duration_s]
    n = list(range(len(hits) + 1)) + [len(hits)]
    rate = len(hits) / max(duration_s, 1e-9)
    ax.step(t, n, where="post", color="#5C7AEA", linewidth=2.0, label="Targets hit")
    ax.plot([0, duration_s], [0, rate * duration_s], "--", color=MUTED, linewidth=1.0,
            label=f"Average {rate:.2f} hits/s")
    for a in (x for x in targets if x["outcome"] == "aborted"):
        ax.axvline(float(a["t_s"]), color=ABORT_COLOR, alpha=0.35, linewidth=1.0)
    ax.set_xlim(0, duration_s)
    ax.set_ylim(0, max(n) * 1.08 + 1)
    ax.set_xlabel("Time into run (s)")
    ax.set_ylabel("Targets hit")
    ax.set_title("Hits over the run")
    ax.legend(loc="upper left", fontsize=9)


def draw_time_vs_distance(ax: plt.Axes, targets: list[Row]) -> None:
    """Fitts-style plot: how target distance drives time per target."""
    hits = [h for h in _hits(targets) if float(h["first_move_px"]) > 0]
    if not hits:
        _empty(ax)
        return
    x = np.array([float(h["first_move_px"]) for h in hits])
    y = np.array([float(h["cycle_ms"]) for h in hits])
    corr = [min(int(h["corrections"]), 2) for h in hits]
    for c, color in CORRECTION_COLORS.items():
        mask = np.array([k == c for k in corr])
        if mask.any():
            label = "No correction" if c == 0 else f"{c} correction{'s' if c > 1 else ''}"
            ax.scatter(x[mask], y[mask], s=36, color=color, edgecolor="white",
                       linewidth=0.6, label=label, zorder=3)
    if len(x) >= 3 and np.ptp(x) > 0:
        slope, intercept = np.polyfit(x, y, 1)
        xs = np.linspace(0, x.max() * 1.05, 50)
        ax.plot(xs, intercept + slope * xs, color=MUTED, linewidth=1.2, linestyle="--",
                label=f"Fit: {intercept:.0f} ms + {slope * 100:.0f} ms / 100 px")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Distance to target when first seen (px)")
    ax.set_ylabel("Time to hit (ms)")
    ax.set_title("Time per target vs distance")
    ax.legend(loc="upper left", fontsize=8.5)


def draw_corrections(ax: plt.Axes, targets: list[Row]) -> None:
    hits = _hits(targets)
    aborted = sum(1 for t in targets if t["outcome"] == "aborted")
    counts = [sum(1 for h in hits if min(int(h["corrections"]), 2) == c) for c in (0, 1, 2)]
    labels = ["Hit on\nfirst move", "1 correction", "2 corrections", "Aborted"]
    values = [*counts, aborted]
    colors = [*CORRECTION_COLORS.values(), ABORT_COLOR]
    total = max(sum(values), 1)
    bars = ax.bar(labels, values, color=colors, width=0.6, zorder=3)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + total * 0.01,
                f"{v}  ({100 * v / total:.0f}%)", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_ylim(0, max(values + [1]) * 1.2)
    ax.set_ylabel("Targets")
    ax.grid(axis="x", visible=False)
    ax.set_title("Aim accuracy: corrections needed per target")


# --------------------------------------------------------------------- figures


def plot_dashboard(summary: dict[str, Any], targets: list[Row], path: Path) -> Path:
    """One-slide overview: headline numbers plus the four key charts."""
    fig = plt.figure(figsize=(16, 10))
    grid = fig.add_gridspec(3, 6, height_ratios=[0.5, 1, 1], hspace=0.45, wspace=0.45,
                            top=0.92)

    tp, acc, lat = summary["throughput"], summary["accuracy"], summary["latency"]
    kpis = [
        (f"{tp['targets_hit']}", "Targets hit", f"in {tp['duration_s']:.0f} s"),
        (f"{tp['hits_per_s']:.2f}/s", "Hit rate", f"{tp['hits_per_min']:.0f} per minute"),
        (f"{tp['time_per_target_ms']['mean']:.0f} ms", "Time per target",
         f"median {tp['time_per_target_ms']['median']:.0f} ms, "
         f"p90 {tp['time_per_target_ms']['p90']:.0f} ms"),
        (f"{acc['first_move_hit_pct']:.0f}%", "First-move hits",
         f"{acc['corrections_per_target']:.2f} corrections / target"),
        (f"{lat['reaction_ms']['mean']:.0f} ms", "Reaction latency",
         "camera frame \u2192 arm moving"),
        (f"{lat['camera_fps']:.0f} fps", "Perception",
         f"detection {lat['detect_ms']['mean']:.1f} ms / frame"),
    ]
    for i, kpi in enumerate(kpis):
        draw_kpi(fig.add_subplot(grid[0, i]), *kpi)

    draw_budget_bar(fig.add_subplot(grid[1, 0:3]), summary)
    draw_cumulative_hits(fig.add_subplot(grid[1, 3:6]), targets, tp["duration_s"])
    draw_time_vs_distance(fig.add_subplot(grid[2, 0:3]), targets)
    draw_corrections(fig.add_subplot(grid[2, 3:6]), targets)

    fig.suptitle(f"SO-101 Gridshot benchmark \u2014 {summary['meta']['run_id']}",
                 fontsize=17, fontweight="bold", color=INK, x=0.125, ha="left", y=0.97)
    return _save(fig, path)


def plot_time_budget_per_target(targets: list[Row], path: Path) -> Path:
    """Stacked column per target, so slow targets and their cause stand out."""
    fig, ax = plt.subplots(figsize=(14, 5))
    if not targets:
        _empty(ax)
        return _save(fig, path)
    idx = np.arange(1, len(targets) + 1)
    bottom = np.zeros(len(targets))
    for key, label, color in PHASES:
        vals = np.array([float(t.get(key, 0.0)) for t in targets])
        ax.bar(idx, vals, bottom=bottom, color=color, width=0.8, label=label, zorder=3)
        bottom += vals
    aborted = [i for i, t in enumerate(targets) if t["outcome"] == "aborted"]
    if aborted:
        ax.scatter(idx[aborted], bottom[aborted] + bottom.max() * 0.03, marker="X", s=60,
                   color=ABORT_COLOR, zorder=4)
    for i, t in enumerate(targets):
        if t["outcome"] != "aborted" and int(t["corrections"]) > 0:
            ax.text(idx[i], bottom[i], str(int(t["corrections"])), ha="center", va="bottom",
                    color=MUTED, fontsize=8)
    hit_totals = [b for b, t in zip(bottom, targets) if t["outcome"] == "hit"]
    mean = float(np.mean(hit_totals)) if hit_totals else 0.0
    ax.axhline(mean, color=INK, linestyle="--", linewidth=1.0)
    ax.text(len(targets) + 0.6, mean, f"mean per hit {mean:.0f} ms", va="bottom", ha="right",
            fontsize=9, color=INK)
    ax.set_xlim(0.3, len(targets) + 0.7)
    ax.set_xlabel("Target #   (number above bar = corrections, red X = aborted)")
    ax.set_ylabel("Milliseconds")
    ax.grid(axis="x", visible=False)
    ax.set_title("Time budget for every target")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=len(PHASES), fontsize=9)
    return _save(fig, path)


def plot_arm(moves: list[Row], targets: list[Row], path: Path) -> Path:
    """Arm motion time vs distance, and how far off the first move lands."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    if moves:
        for kind, color, label in (("first", "#5C7AEA", "First move"),
                                   ("correction", "#E8A838", "Correction")):
            sel = [m for m in moves if m["kind"] == kind]
            if sel:
                ax.scatter([float(m["dist_mm"]) for m in sel],
                           [float(m["motion_ms"]) + float(m["settle_ms"]) for m in sel],
                           s=36, color=color, edgecolor="white", linewidth=0.6,
                           label=label, zorder=3)
        rehomed = [m for m in moves if str(m.get("rehomed")) == "True"]
        if rehomed:
            ax.scatter([float(m["dist_mm"]) for m in rehomed],
                       [float(m["motion_ms"]) + float(m["settle_ms"]) for m in rehomed],
                       s=110, facecolor="none", edgecolor=ABORT_COLOR, linewidth=1.2,
                       label="Re-homed during move", zorder=4)
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.legend(loc="upper left", fontsize=9)
    else:
        _empty(ax)
    ax.set_xlabel("Mouse travel (mm)")
    ax.set_ylabel("Move + settle time (ms)")
    ax.set_title("Arm move time vs travel distance")

    ax = axes[1]
    pct = [
        100 * float(t["first_residual_px"]) / float(t["first_move_px"])
        for t in targets
        if float(t["first_residual_px"]) >= 0 and float(t["first_move_px"]) > 0
    ]
    n_first = sum(1 for t in targets if float(t["first_move_px"]) > 0)
    if pct:
        ax.hist(pct, bins=np.arange(0, max(pct) + 5, 5), color="#E8A838",
                edgecolor="white", zorder=3)
        ax.axvline(float(np.median(pct)), color=INK, linestyle="--", linewidth=1.0,
                   label=f"median {np.median(pct):.0f}% of the move")
        ax.legend(loc="upper right", fontsize=9)
    else:
        _empty(ax, "Every first move landed on target")
    ax.set_xlabel("Error left after first move (% of move distance)")
    ax.set_ylabel("Targets")
    ax.set_title(f"First-move error ({len(pct)} of {n_first} targets needed a correction)")
    return _save(fig, path)


def plot_latency(frames: list[Row], targets: list[Row], path: Path) -> Path:
    """Sensing side: reaction latency and per-frame detection cost."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))

    def hist(ax: plt.Axes, values: list[float], color: str, xlabel: str, title: str) -> None:
        if not values:
            _empty(ax)
            return
        ax.hist(values, bins=25, color=color, edgecolor="white", zorder=3)
        mean, p95 = float(np.mean(values)), float(np.percentile(values, 95))
        ax.axvline(mean, color=INK, linestyle="--", linewidth=1.0, label=f"mean {mean:.1f} ms")
        ax.axvline(p95, color=ABORT_COLOR, linestyle=":", linewidth=1.2,
                   label=f"p95 {p95:.1f} ms")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Count")
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=9)

    hist(axes[0],
         [float(t["reaction_ms"]) for t in targets if float(t["first_move_px"]) > 0],
         "#5C7AEA", "Milliseconds", "Reaction latency (camera frame \u2192 arm starts moving)")
    hist(axes[1],
         [float(f["detect_ms"]) for f in frames if str(f.get("skipped")) == "False"],
         "#8A9BC4", "Milliseconds", "Target detection time per frame")
    return _save(fig, path)


def plot_all(
    summary: dict[str, Any],
    frames: list[Row],
    moves: list[Row],
    targets: list[Row],
    out_dir: Path,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    apply_style()
    return [
        plot_dashboard(summary, targets, out_dir / "dashboard.png"),
        plot_time_budget_per_target(targets, out_dir / "time_budget.png"),
        plot_arm(moves, targets, out_dir / "arm.png"),
        plot_latency(frames, targets, out_dir / "latency.png"),
    ]
