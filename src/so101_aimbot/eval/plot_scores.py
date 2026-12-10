"""Bar charts for Gridshot scores in outputs/scores.csv."""

from __future__ import annotations

import csv
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib as mpl

# Participant bars share a slate palette; SO-101 is highlighted.
_BAR_COLOR = "#5C7AEA"
_BAR_COLOR_ROBOT = "#E8A838"
_GRID = "#DDE3EE"


def _apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
            "axes.titlesize": 13,
            "axes.titleweight": "600",
            "axes.labelsize": 11,
            "axes.labelweight": "normal",
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "figure.facecolor": "#F6F8FC",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#B8C4D9",
            "axes.linewidth": 0.8,
            "grid.color": _GRID,
            "grid.linewidth": 0.9,
        }
    )


def _bar_colors(names: list[str]) -> list[str]:
    return [_BAR_COLOR_ROBOT if n == "SO-101" else _BAR_COLOR for n in names]


def _plot_metric(
    ax: mpl.axes.Axes,
    names: list[str],
    values: list[float],
    title: str,
    ylabel: str,
    *,
    ylim_top: float | None = None,
) -> None:
    x = range(len(names))
    colors = _bar_colors(names)
    ax.bar(
        x,
        values,
        color=colors,
        width=0.62,
        edgecolor="#2C3E5C",
        linewidth=0.7,
        zorder=3,
    )
    ax.set_title(title, pad=12)
    ax.set_ylabel(ylabel)
    ax.set_xticks(list(x), names, rotation=28, ha="right")
    ax.yaxis.grid(True, linestyle="-", alpha=1.0, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if ylim_top is not None:
        ax.set_ylim(0, ylim_top)


def _repo_root() -> Path:
    """Project root (contains pyproject.toml), not src/."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise FileNotFoundError("Repo root not found (no pyproject.toml above this file)")


OUTPUTS_DIR = _repo_root() / "outputs"
SCORES_CSV = OUTPUTS_DIR / "scores.csv"
FIGURES_DIR = OUTPUTS_DIR / "figures"


def _load_rows(csv_path: Path) -> tuple[list[str], list[float], list[float], list[float]]:
    names: list[str] = []
    scores: list[float] = []
    accuracies: list[float] = []
    latencies: list[float] = []

    so101_scores: list[float] = []
    so101_accuracies: list[float] = []
    so101_latencies: list[float] = []

    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            name = row["name"].strip()
            score = float(row["score"])
            accuracy = float(row["accuracy"])
            latency = float(row["latency"])

            if name.startswith("SO-101"):
                so101_scores.append(score)
                so101_accuracies.append(accuracy)
                so101_latencies.append(latency)
                continue

            names.append(name)
            scores.append(score)
            accuracies.append(accuracy)
            latencies.append(latency)

    if so101_scores:
        names.append("SO-101")
        scores.append(statistics.mean(so101_scores))
        accuracies.append(statistics.mean(so101_accuracies))
        latencies.append(statistics.mean(so101_latencies))

    return names, scores, accuracies, latencies


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    _apply_style()

    names, scores, accuracies, latencies = _load_rows(SCORES_CSV)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.25))

    _plot_metric(axes[0], names, scores, "Score  \u2191", "Points")
    _plot_metric(axes[1], names, accuracies, "Accuracy  \u2191", "%", ylim_top=105)
    _plot_metric(axes[2], names, latencies, "Per hit latency  \u2193", "ms")

    fig.suptitle(
        "Gridshot evaluation",
        fontsize=16,
        fontweight="bold",
        color="#1E293B",
        y=1.02,
    )
    fig.subplots_adjust(left=0.07, right=0.98, top=0.82, bottom=0.22, wspace=0.42)

    out_path = FIGURES_DIR / "scores.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()