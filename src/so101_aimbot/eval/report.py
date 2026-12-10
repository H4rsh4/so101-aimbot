"""Summarize a benchmark run directory into JSON, Markdown and figures.

Usage: ``python -m so101_aimbot.eval.report [RUN_DIR]`` (defaults to the
latest run under ``outputs/bench``).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from so101_aimbot.eval.plot_bench import PHASES, plot_all
from so101_aimbot.eval.recorder import DEFAULT_BENCH_DIR

Row = dict[str, Any]

RUNS_SUMMARY_COLUMNS = [
    "run_id", "duration_s", "targets_hit", "targets_aborted", "hits_per_s",
    "time_per_target_ms", "time_per_target_p90_ms", "first_move_hit_pct",
    "corrections_per_target", "reaction_ms", "detect_ms", "camera_fps",
    *(key for key, _, _ in PHASES),
]


def _read_csv(path: Path) -> list[Row]:
    if not path.is_file():
        return []
    rows: list[Row] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            row: Row = {}
            for key, value in raw.items():
                try:
                    row[key] = float(value)
                except (TypeError, ValueError):
                    row[key] = value
            rows.append(row)
    return rows


def load_run(run_dir: Path) -> tuple[dict[str, Any], list[Row], list[Row], list[Row]]:
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    return (
        meta,
        _read_csv(run_dir / "frames.csv"),
        _read_csv(run_dir / "moves.csv"),
        _read_csv(run_dir / "targets.csv"),
    )


def _stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "median": 0.0, "p90": 0.0, "p95": 0.0, "std": 0.0, "n": 0}
    arr = np.asarray(values, dtype=float)
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "std": float(arr.std()),
        "n": int(arr.size),
    }


def summarize(
    meta: dict[str, Any], frames: list[Row], moves: list[Row], targets: list[Row]
) -> dict[str, Any]:
    duration = float(meta["duration_s"])
    hits = [t for t in targets if t["outcome"] == "hit"]
    aborted = [t for t in targets if t["outcome"] == "aborted"]
    moved = [t for t in hits if float(t["first_move_px"]) > 0]
    first_moves = [m for m in moves if m["kind"] == "first"]
    detected = [f for f in frames if str(f.get("skipped")) == "False"]
    residual_pct = [
        100 * float(t["first_residual_px"]) / float(t["first_move_px"])
        for t in targets
        if float(t["first_residual_px"]) >= 0 and float(t["first_move_px"]) > 0
    ]

    budget = {key: float(np.mean([float(h[key]) for h in hits])) if hits else 0.0
              for key, _, _ in PHASES}
    first_dist = [float(m["dist_mm"]) for m in first_moves]
    first_motion = [float(m["motion_ms"]) for m in first_moves]

    return {
        "meta": meta,
        "throughput": {
            "duration_s": duration,
            "targets_hit": len(hits),
            "targets_aborted": len(aborted),
            "hits_per_s": len(hits) / max(duration, 1e-9),
            "hits_per_min": 60 * len(hits) / max(duration, 1e-9),
            "time_per_target_ms": _stats([float(h["cycle_ms"]) for h in hits]),
        },
        "accuracy": {
            "first_move_hit_pct": (
                100 * sum(1 for t in moved if int(t["corrections"]) == 0) / len(moved)
                if moved else 0.0
            ),
            "corrections_per_target": (
                float(np.mean([float(t["corrections"]) for t in targets])) if targets else 0.0
            ),
            "moves_per_target": len(moves) / max(len(hits), 1),
            "first_move_error_pct_of_distance": _stats(residual_pct),
            "rehomes": int(sum(float(t["rehomes"]) for t in targets)),
        },
        "latency": {
            "reaction_ms": _stats([float(t["reaction_ms"]) for t in moved]),
            "detect_ms": _stats([float(f["detect_ms"]) for f in detected]),
            "capture_ms": _stats([float(f["capture_ms"]) for f in frames]),
            "camera_fps": len(frames) / max(duration, 1e-9),
            "detection_fps": len(detected) / max(duration, 1e-9),
            "ik_ms_per_move": _stats([float(m["ik_ms"]) for m in moves]),
        },
        "arm": {
            "first_move_mm": _stats(first_dist),
            "first_move_motion_ms": _stats(first_motion),
            "settle_ms_per_move": _stats([float(m["settle_ms"]) for m in moves]),
            "avg_speed_mm_s": (
                1e3 * sum(first_dist) / sum(first_motion) if sum(first_motion) > 0 else 0.0
            ),
        },
        "time_budget_ms": budget,
    }


def write_markdown(summary: dict[str, Any], figures: list[Path], path: Path) -> Path:
    tp, acc, lat, arm = (summary[k] for k in ("throughput", "accuracy", "latency", "arm"))
    budget = summary["time_budget_ms"]
    total = sum(budget.values()) or 1.0
    tpt = tp["time_per_target_ms"]
    lines = [
        f"# SO-101 Gridshot benchmark: {summary['meta']['run_id']}",
        "",
        f"![Dashboard](figures/{figures[0].name})",
        "",
        "## Headline",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Run length | {tp['duration_s']:.1f} s |",
        f"| Targets hit | {tp['targets_hit']} ({tp['targets_aborted']} aborted) |",
        f"| Hit rate | {tp['hits_per_s']:.2f} hits/s ({tp['hits_per_min']:.0f} per minute) |",
        f"| Time per target | {tpt['mean']:.0f} ms mean, {tpt['median']:.0f} ms median, "
        f"{tpt['p90']:.0f} ms p90 |",
        f"| Hit on first move | {acc['first_move_hit_pct']:.0f}% of targets |",
        f"| Corrections per target | {acc['corrections_per_target']:.2f} |",
        f"| Reaction latency (frame to arm moving) | {lat['reaction_ms']['mean']:.0f} ms mean, "
        f"{lat['reaction_ms']['p90']:.0f} ms p90 |",
        f"| Camera / detection rate | {lat['camera_fps']:.0f} fps / {lat['detection_fps']:.0f} fps |",
        f"| Detection time per frame | {lat['detect_ms']['mean']:.1f} ms "
        f"(p95 {lat['detect_ms']['p95']:.1f} ms) |",
        f"| Arm speed on first moves | {arm['avg_speed_mm_s']:.0f} mm/s over "
        f"{arm['first_move_mm']['mean']:.1f} mm average |",
        f"| Re-homes | {acc['rehomes']} |",
        "",
        "## Time budget per target",
        "",
        "Each target's time is split into exclusive phases, so the rows add up to "
        "the average time per target.",
        "",
        "| Phase | ms | Share |",
        "|---|---|---|",
        *(f"| {label} | {budget[key]:.0f} | {100 * budget[key] / total:.0f}% |"
          for key, label, _ in PHASES),
        f"| **Total** | **{total:.0f}** | 100% |",
        "",
        "## Figures",
        "",
        "**Time budget for every target**: one stacked bar per target; shows which "
        "targets were slow and why.",
        "",
        f"![Time budget](figures/{figures[1].name})",
        "",
        "**Arm**: move time against travel distance, and how much error the first "
        "move leaves behind.",
        "",
        f"![Arm](figures/{figures[2].name})",
        "",
        "**Latency**: reaction time from camera frame to arm motion, and detection "
        "cost per frame.",
        "",
        f"![Latency](figures/{figures[3].name})",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def append_runs_summary(summary: dict[str, Any], path: Path) -> None:
    tp, acc, lat = summary["throughput"], summary["accuracy"], summary["latency"]
    row = {
        "run_id": summary["meta"]["run_id"],
        "duration_s": round(tp["duration_s"], 2),
        "targets_hit": tp["targets_hit"],
        "targets_aborted": tp["targets_aborted"],
        "hits_per_s": round(tp["hits_per_s"], 3),
        "time_per_target_ms": round(tp["time_per_target_ms"]["mean"], 1),
        "time_per_target_p90_ms": round(tp["time_per_target_ms"]["p90"], 1),
        "first_move_hit_pct": round(acc["first_move_hit_pct"], 1),
        "corrections_per_target": round(acc["corrections_per_target"], 3),
        "reaction_ms": round(lat["reaction_ms"]["mean"], 1),
        "detect_ms": round(lat["detect_ms"]["mean"], 2),
        "camera_fps": round(lat["camera_fps"], 1),
        **{key: round(v, 1) for key, v in summary["time_budget_ms"].items()},
    }
    existing: list[dict[str, str]] = []
    if path.is_file():
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames == RUNS_SUMMARY_COLUMNS:
                existing = [r for r in reader if r["run_id"] != row["run_id"]]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RUNS_SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(existing)
        writer.writerow(row)


def build_report(run_dir: Path) -> tuple[dict[str, Any], list[Path]]:
    meta, frames, moves, targets = load_run(run_dir)
    summary = summarize(meta, frames, moves, targets)
    figures = plot_all(summary, frames, moves, targets, run_dir / "figures")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report = write_markdown(summary, figures, run_dir / "report.md")
    append_runs_summary(summary, run_dir.parent / "runs_summary.csv")
    return summary, [report, *figures]


def format_console(summary: dict[str, Any]) -> str:
    tp, acc, lat = summary["throughput"], summary["accuracy"], summary["latency"]
    budget = summary["time_budget_ms"]
    total = sum(budget.values()) or 1.0
    lines = [
        f"Targets hit:        {tp['targets_hit']} in {tp['duration_s']:.1f}s "
        f"({tp['hits_per_s']:.2f}/s), {tp['targets_aborted']} aborted",
        f"Time per target:    {tp['time_per_target_ms']['mean']:.0f} ms mean "
        f"(median {tp['time_per_target_ms']['median']:.0f}, p90 {tp['time_per_target_ms']['p90']:.0f})",
        f"First-move hits:    {acc['first_move_hit_pct']:.0f}%  "
        f"({acc['corrections_per_target']:.2f} corrections / target)",
        f"Reaction latency:   {lat['reaction_ms']['mean']:.0f} ms (camera frame -> arm moving)",
        f"Perception:         {lat['camera_fps']:.0f} fps, detection {lat['detect_ms']['mean']:.1f} ms",
        "Time budget per target:",
        *(f"  {label:<24}{budget[key]:6.0f} ms  {100 * budget[key] / total:3.0f}%"
          for key, label, _ in PHASES),
    ]
    return "\n".join(lines)


def _latest_run(root: Path) -> Path:
    runs = sorted(p.parent for p in root.glob("*/meta.json"))
    if not runs:
        raise FileNotFoundError(f"No benchmark runs under {root}")
    return runs[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild the report for a benchmark run.")
    parser.add_argument("run_dir", type=Path, nargs="?", help="Run directory (default: latest).")
    args = parser.parse_args()
    run_dir = (args.run_dir or _latest_run(DEFAULT_BENCH_DIR)).resolve()
    summary, paths = build_report(run_dir)
    print(format_console(summary))
    for path in paths:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
