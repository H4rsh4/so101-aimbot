"""Fit the mouse gain from the signed move log of one or more bench runs.

Each logged move says what it was asked to remove (``px_dx``/``px_dy``, the
target's offset from the crosshair) and what it was told to do
(``cmd_dx_mm``/``cmd_dy_mm``). The next offset logged for the same target, or
the target row's ``final_dx_px``/``final_dy_px`` after the last move, is what
the move left over. So each move gives one measurement of

    correction achieved (center pixels) = A @ command (mm)

where the planner assumes ``A = diag(px_per_mm_x, px_per_mm_y)`` from
``configs/mouse.yaml``. Offsets are turned into view angles with the same
perspective model the planner uses, so a wrong ``hfov_deg`` shows up as a gain
that changes with distance.

Usage: ``python -m so101_aimbot.eval.calibration_fit RUN_DIR [RUN_DIR ...]``
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from so101_aimbot.planning.calibrate import (
    MM_PER_INCH,
    MouseCursorCalibration,
    center_equivalent_px,
    load_mouse_calibration,
)


@dataclass(frozen=True, slots=True)
class MoveSample:
    """One move with the offset it faced and the offset it left."""

    run: str
    target_id: int
    move_index: int
    kind: str
    before_px: tuple[float, float]
    after_px: tuple[float, float]
    cmd_mm: tuple[float, float]
    target_radius_px: float


def _float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        result = float(value)
    except ValueError:
        return None
    return None if math.isnan(result) else result


def _read(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_samples(run_dir: Path) -> list[MoveSample]:
    """Pair each signed move in ``run_dir`` with the offset that followed it.

    Runs logged before the signed fields existed give no samples.
    """
    moves = [m for m in _read(run_dir / "moves.csv") if _float(m.get("px_dx")) is not None]
    finals: dict[int, tuple[float, float] | None] = {}
    radii: dict[int, float] = {}
    for row in _read(run_dir / "targets.csv"):
        target_id = _float(row.get("target_id"))
        if target_id is None:
            continue
        fx, fy = _float(row.get("final_dx_px")), _float(row.get("final_dy_px"))
        finals[int(target_id)] = (fx, fy) if fx is not None and fy is not None else None
        radii[int(target_id)] = _float(row.get("target_radius_px")) or 0.0

    by_target: dict[int, list[dict[str, str]]] = {}
    for move in moves:
        by_target.setdefault(int(float(move["target_id"])), []).append(move)

    samples: list[MoveSample] = []
    for target_id, rows in by_target.items():
        rows.sort(key=lambda m: int(float(m["move_index"])))
        for i, move in enumerate(rows):
            if i + 1 < len(rows):
                nxt = rows[i + 1]
                after = (float(nxt["px_dx"]), float(nxt["px_dy"]))
            else:
                final = finals.get(target_id)
                if final is None:
                    continue
                after = final
            samples.append(
                MoveSample(
                    run=run_dir.name,
                    target_id=target_id,
                    move_index=int(float(move["move_index"])),
                    kind=move.get("kind", ""),
                    before_px=(float(move["px_dx"]), float(move["px_dy"])),
                    after_px=after,
                    cmd_mm=(float(move["cmd_dx_mm"]), float(move["cmd_dy_mm"])),
                    target_radius_px=radii.get(target_id, 0.0),
                )
            )
    return samples


def _center_px(offset: tuple[float, float], focal_px: float | None) -> np.ndarray:
    if focal_px is None:
        return np.asarray(offset, dtype=float)
    return np.asarray(center_equivalent_px(offset[0], offset[1], focal_px), dtype=float)


@dataclass(slots=True)
class GainFit:
    n_used: int
    n_dropped: int
    matrix_px_per_mm: list[list[float]]
    px_per_inch_x: float
    px_per_inch_y: float
    configured_px_per_inch_x: float
    configured_px_per_inch_y: float
    first_move_error_pct_now: float
    first_move_error_pct_after_fit: float
    first_move_hit_pct_now: float
    first_move_hit_pct_after_fit: float
    by_direction: list[dict[str, Any]]
    by_distance: list[dict[str, Any]]


def _fit_matrix(cmd: np.ndarray, achieved: np.ndarray) -> np.ndarray:
    """Least-squares A with achieved ≈ cmd @ A.T."""
    solution, *_ = np.linalg.lstsq(cmd, achieved, rcond=None)
    return solution.T


def _robust_fit(cmd: np.ndarray, achieved: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit, then drop gross outliers (another target picked, a lost frame) and refit."""
    keep = np.ones(len(cmd), dtype=bool)
    matrix = _fit_matrix(cmd, achieved)
    for _ in range(3):
        residual = np.linalg.norm(achieved - cmd @ matrix.T, axis=1)
        scale = 1.4826 * np.median(np.abs(residual[keep] - np.median(residual[keep])))
        threshold = np.median(residual[keep]) + 4.0 * max(scale, 1.0)
        new_keep = residual <= threshold
        if new_keep.sum() < 3 or np.array_equal(new_keep, keep):
            break
        keep = new_keep
        matrix = _fit_matrix(cmd[keep], achieved[keep])
    return matrix, keep


def _direction(before: np.ndarray) -> str:
    dx, dy = abs(before[0]), abs(before[1])
    if dy <= 0.3 * dx:
        return "horizontal"
    if dx <= 0.3 * dy:
        return "vertical"
    return "diagonal"


def fit_gain(
    samples: list[MoveSample],
    calibration: MouseCursorCalibration,
    *,
    click_radius_ratio: float = 0.8,
) -> GainFit:
    """Fit the 2x2 mm-to-center-pixel map and report what it would change."""
    if len(samples) < 3:
        raise ValueError(f"need at least 3 signed moves to fit, got {len(samples)}")
    focal = calibration.focal_px
    before = np.array([_center_px(s.before_px, focal) for s in samples])
    after = np.array([_center_px(s.after_px, focal) for s in samples])
    cmd = np.array([s.cmd_mm for s in samples], dtype=float)
    achieved = before - after
    matrix, keep = _robust_fit(cmd, achieved)

    # What each move would have left if its command had come from the fitted
    # gains. Same seen offset, same physics: only the planner's gain changes.
    fitted_diag = np.diag(np.diag(matrix))
    ideal_cmd = before @ np.linalg.inv(fitted_diag).T
    left_after_fit = before - ideal_cmd @ matrix.T
    dist_before = np.linalg.norm(before, axis=1)
    err_now = np.linalg.norm(after, axis=1)
    err_fit = np.linalg.norm(left_after_fit, axis=1)
    gate = np.array([click_radius_ratio * s.target_radius_px for s in samples])

    first = np.array([s.move_index == 0 for s in samples]) & keep & (dist_before > 1.0)

    def pct(values: np.ndarray, mask: np.ndarray) -> float:
        return float(100.0 * np.median(values[mask] / dist_before[mask])) if mask.any() else 0.0

    def hit(errors: np.ndarray, mask: np.ndarray) -> float:
        has_gate = mask & (gate > 0)
        return float(100.0 * np.mean(errors[has_gate] <= gate[has_gate])) if has_gate.any() else 0.0

    by_direction = []
    labels = np.array([_direction(b) for b in before])
    for label in ("horizontal", "vertical", "diagonal"):
        mask = keep & (labels == label) & (dist_before > 1.0)
        if not mask.any():
            continue
        along = np.sum(achieved[mask] * before[mask], axis=1) / dist_before[mask] ** 2
        by_direction.append(
            {
                "direction": label,
                "n": int(mask.sum()),
                "achieved_over_asked_median": float(np.median(along)),
                "error_pct_now_median": pct(err_now, mask),
            }
        )

    by_distance = []
    for lo, hi in ((0, 60), (60, 150), (150, 250), (250, 1e9)):
        mask = keep & (dist_before >= lo) & (dist_before < hi)
        if not mask.any():
            continue
        along = np.sum(achieved[mask] * before[mask], axis=1) / dist_before[mask] ** 2
        by_distance.append(
            {
                "range_px": f"{lo}-{'' if hi >= 1e9 else int(hi)}",
                "n": int(mask.sum()),
                "achieved_over_asked_median": float(np.median(along)),
            }
        )

    return GainFit(
        n_used=int(keep.sum()),
        n_dropped=int((~keep).sum()),
        matrix_px_per_mm=matrix.tolist(),
        px_per_inch_x=float(matrix[0, 0] * MM_PER_INCH),
        px_per_inch_y=float(matrix[1, 1] * MM_PER_INCH),
        configured_px_per_inch_x=calibration.px_per_mm_x * MM_PER_INCH,
        configured_px_per_inch_y=calibration.px_per_mm_y * MM_PER_INCH,
        first_move_error_pct_now=pct(err_now, first),
        first_move_error_pct_after_fit=pct(err_fit, first),
        first_move_hit_pct_now=hit(err_now, first),
        first_move_hit_pct_after_fit=hit(err_fit, first),
        by_direction=by_direction,
        by_distance=by_distance,
    )


def format_fit(fit: GainFit) -> str:
    m = fit.matrix_px_per_mm
    lines = [
        f"Moves used: {fit.n_used} (dropped as outliers: {fit.n_dropped})",
        "",
        f"{'':14}{'configured':>12}{'fitted':>10}{'ratio':>8}",
        f"{'px/inch x':14}{fit.configured_px_per_inch_x:12.1f}{fit.px_per_inch_x:10.1f}"
        f"{fit.px_per_inch_x / fit.configured_px_per_inch_x:8.3f}",
        f"{'px/inch y':14}{fit.configured_px_per_inch_y:12.1f}{fit.px_per_inch_y:10.1f}"
        f"{fit.px_per_inch_y / fit.configured_px_per_inch_y:8.3f}",
        f"Cross terms (px/mm): x from y-mm {m[0][1]:+.2f}, y from x-mm {m[1][0]:+.2f}",
        "",
        "First moves, median error as % of distance and share inside the click gate:",
        f"  now           {fit.first_move_error_pct_now:5.1f}%   hit {fit.first_move_hit_pct_now:5.1f}%",
        f"  fitted gains  {fit.first_move_error_pct_after_fit:5.1f}%   hit {fit.first_move_hit_pct_after_fit:5.1f}%  (prediction)",
        "",
        "Achieved / asked along each move (1.0 is perfect; >1 overshoots):",
    ]
    for row in fit.by_direction:
        lines.append(
            f"  {row['direction']:<11} n={row['n']:<4} {row['achieved_over_asked_median']:.3f}"
            f"   error now {row['error_pct_now_median']:.1f}%"
        )
    lines.append("By distance (a trend means a gain that changes with move size):")
    for row in fit.by_distance:
        lines.append(
            f"  {row['range_px']:>8} px  n={row['n']:<4} {row['achieved_over_asked_median']:.3f}"
        )
    lines += [
        "",
        "Suggested configs/mouse.yaml:",
        f"  cursor_px_per_inch_x: {fit.px_per_inch_x:.0f}",
        f"  cursor_px_per_inch_y: {fit.px_per_inch_y:.0f}",
        "Then set short_move_gain: 1.0 in configs/robot.yaml and measure again;",
        "the fit is made on the commands actually sent, so it already includes that gain.",
    ]
    return "\n".join(lines)


def run_calibration(run_dir: Path) -> MouseCursorCalibration:
    """The calibration a run planned with: from its meta.json if recorded there
    (runs whose scales were computed from the game settings), else mouse.yaml."""
    meta_path = run_dir / "meta.json"
    if meta_path.is_file():
        recorded = json.loads(meta_path.read_text(encoding="utf-8")).get("calibration")
        if recorded:
            return MouseCursorCalibration(**recorded)
    return load_mouse_calibration()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit the mouse gain from signed bench runs.")
    parser.add_argument("run_dirs", nargs="+", type=Path, help="Run folders under outputs/bench.")
    parser.add_argument("--click-radius-ratio", type=float, default=0.8)
    parser.add_argument("--json", type=Path, help="Also write the fit to this JSON file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    samples: list[MoveSample] = []
    for run_dir in args.run_dirs:
        found = load_samples(run_dir)
        print(f"{run_dir}: {len(found)} signed moves")
        samples += found
    if not samples:
        raise SystemExit(
            "No signed moves found. Runs logged before 2026-12-12 lack px_dx/cmd_dx_mm; "
            "record new runs."
        )
    calibration = run_calibration(args.run_dirs[0])
    fit = fit_gain(samples, calibration, click_radius_ratio=args.click_radius_ratio)
    print()
    print(format_fit(fit))
    if args.json is not None:
        args.json.write_text(json.dumps(asdict(fit), indent=2), encoding="utf-8")
        print(f"\nWrote {args.json}")


if __name__ == "__main__":
    main()
