"""Plot the game score of every logged round in the order played.

Reads <bench>/<run>/game.json and meta.json (the bench logs release unzipped
into outputs/) and outputs/scores.csv for the hand-play and Dec 9 scores.

    pixi run -e dev python scripts/plot_score_history.py
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import StrMethodFormatter  # noqa: E402

# First round of each change in the README's progression table, in order.
CHANGES = [
    "20261216_201459",  # 1 first round with the real game
    "20261216_201847",  # 2 fixed allowance for sideways slack
    "20261218_003819",  # 3 slack as a play operator, learned online
    "20261218_012513",  # 4 clicks and corrections on raw mouse counts
    "20261218_020031",  # 5 faster short slides and settling
    "20261218_100240",  # 6 MLP response model
    "20261218_114956",  # 7 net retrained on its own rounds, final settings
]
FINAL_FIRST = "20261218_114956"
SCREENS = {"20261218_090255": "1920×1080 monitor", "20261218_122909": "laptop screen"}
MIN_DURATION_S = 29.0

INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"
DEV = "#9c9c9c"
FINAL = "#257de0"


def load_rounds(bench: Path) -> list[dict]:
    rounds = []
    for game_path in sorted(bench.glob("*/game.json")):
        run = game_path.parent
        game = json.loads(game_path.read_text())
        meta = json.loads((run / "meta.json").read_text())
        if game.get("score") is None:
            continue
        rounds.append(
            {
                "id": run.name,
                "score": float(game["score"]),
                "duration_s": float(meta["duration_s"]),
            }
        )
    return rounds


def load_reference(scores_csv: Path) -> tuple[float, float, float]:
    with scores_csv.open() as f:
        rows = list(csv.DictReader(f))
    arm = [float(r["score"]) for r in rows if r["name"].startswith("SO-101")]
    people = [float(r["score"]) for r in rows if not r["name"].startswith("SO-101")]
    return max(people), min(arm), max(arm)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--bench", type=Path, default=Path("outputs/bench"))
    p.add_argument("--scores", type=Path, default=Path("outputs/scores.csv"))
    p.add_argument("--out", type=Path, default=Path("docs/media/score-history.svg"))
    args = p.parse_args()

    all_rounds = load_rounds(args.bench)
    if not all_rounds:
        raise SystemExit(f"no rounds with a game.json under {args.bench}: unzip the "
                         "bench-logs-2026-12-16-18 release into outputs/ first")
    short = [r["id"] for r in all_rounds if r["duration_s"] < MIN_DURATION_S]
    rounds = [r for r in all_rounds if r["duration_s"] >= MIN_DURATION_S]
    ids = [r["id"] for r in rounds]
    x = list(range(1, len(rounds) + 1))
    final = [r["id"] >= FINAL_FIRST for r in rounds]
    human, v1_lo, v1_hi = load_reference(args.scores)

    plt.rcParams.update(
        {
            "font.family": ["Arial", "DejaVu Sans"],
            "font.size": 9,
            "axes.edgecolor": INK_2,
            "axes.labelcolor": INK,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "svg.hashsalt": "score-history",
        }
    )
    fig, ax = plt.subplots(figsize=(9.0, 3.8), dpi=150)
    fig.patch.set_facecolor("white")

    ax.axhspan(v1_lo, v1_hi, color="#ececec", lw=0, zorder=0)
    ax.text(64, (v1_lo + v1_hi) / 2, f"first version, Dec 9: {v1_lo:,.0f}–{v1_hi:,.0f}",
            ha="left", va="center", fontsize=8, color=INK_2)
    ax.axhline(human, color=INK, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(64, human + 90, f"best of four people by hand: {human:,.0f}",
            ha="left", va="bottom", fontsize=8, color=INK)

    for rid, label in SCREENS.items():
        later = [i for i, r in zip(x, ids) if r >= rid]
        if not later:
            continue
        xs = later[0] - 0.5
        ax.axvline(xs, color=INK_2, lw=0.8, ls=(0, (1, 2)), zorder=1)
        ax.text(xs + 1.0, 250, label, rotation=90, ha="left", va="bottom", fontsize=7.5, color=INK_2)

    # Numbers on top sit at the middle of each change's span of rounds.
    change_x = [ids.index(c) + 1 for c in CHANGES if c in ids]
    for cx in change_x[1:]:
        ax.axvline(cx - 0.5, color=GRID, lw=1, zorder=0)
    ends = change_x[1:] + [len(x) + 1]
    mids = [(a + b - 1) / 2 for a, b in zip(change_x, ends)]
    top = ax.secondary_xaxis("top")
    top.set_xticks(mids, [str(i + 1) for i in range(len(mids))])
    top.tick_params(length=0, labelsize=8, colors=INK_2)
    top.spines["top"].set_visible(False)

    dev_pts = [(xi, r["score"]) for xi, r, f in zip(x, rounds, final) if not f]
    fin_pts = [(xi, r["score"]) for xi, r, f in zip(x, rounds, final) if f]
    ax.scatter(*zip(*dev_pts), s=20, color=DEV, edgecolor="white", lw=0.6, zorder=3,
               label=f"development rounds ({len(dev_pts)})")
    ax.scatter(*zip(*fin_pts), s=20, color=FINAL, edgecolor="white", lw=0.6, zorder=3,
               label=f"final settings ({len(fin_pts)})")

    best_i = max(range(len(rounds)), key=lambda i: rounds[i]["score"])
    ax.annotate(f"{rounds[best_i]['score']:,.0f}", (x[best_i], rounds[best_i]["score"]),
                xytext=(6, 2), textcoords="offset points", ha="left", va="bottom",
                fontsize=8, color=INK)

    ax.set_xlim(0, len(x) + 1)
    ax.set_ylim(0, 7400)
    ax.set_xlabel("Round, in the order played (Dec 16–18)")
    ax.set_ylabel("Game score")
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.62, 0.02), frameon=False, fontsize=8,
              handletextpad=0.3, borderaxespad=0.2)

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"Date": None} if args.out.suffix == ".svg" else {}
    fig.savefig(args.out, facecolor="white", metadata=meta)
    print(f"{len(rounds)} rounds plotted ({len(fin_pts)} final), left out under "
          f"{MIN_DURATION_S:.0f} s: {', '.join(short) or 'none'} -> {args.out}")


if __name__ == "__main__":
    main()
