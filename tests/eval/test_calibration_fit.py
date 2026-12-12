from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest

from so101_aimbot.eval.calibration_fit import fit_gain, load_samples
from so101_aimbot.planning.calibrate import MouseCursorCalibration, center_equivalent_px

FOCAL = 946.0
CONFIG = MouseCursorCalibration(px_per_mm_x=230 / 25.4, px_per_mm_y=220 / 25.4, focal_px=FOCAL)
# The "real" mouse: x overshoots by 20%, y undershoots by 5%.
TRUE = np.diag([1.2 * CONFIG.px_per_mm_x, 0.95 * CONFIG.px_per_mm_y])


def _screen_from_center(cx: float, cy: float) -> tuple[float, float]:
    """Inverse of center_equivalent_px."""
    dx = FOCAL * math.tan(cx / FOCAL)
    dy = math.tan(cy / FOCAL) * math.hypot(FOCAL, dx)
    return dx, dy


def _command(offset: tuple[float, float]) -> np.ndarray:
    cx, cy = center_equivalent_px(*offset, FOCAL)
    return np.array([cx / CONFIG.px_per_mm_x, cy / CONFIG.px_per_mm_y])


def _write_run(run_dir: Path, rng: np.random.Generator) -> None:
    moves: list[dict[str, object]] = []
    targets: list[dict[str, object]] = []
    for target_id in range(60):
        offset = tuple(rng.choice([-1, 1]) * rng.uniform(80, 300, size=2) * rng.choice([0, 1], 2, p=[0.3, 0.7]))
        if math.hypot(*offset) < 50:
            offset = (150.0, 0.0)
        for move_index in range(2):
            cmd = _command(offset)
            moves.append(
                {
                    "target_id": target_id, "move_index": move_index,
                    "kind": "first" if move_index == 0 else "correction",
                    "px_dx": offset[0], "px_dy": offset[1],
                    "cmd_dx_mm": cmd[0], "cmd_dy_mm": cmd[1],
                }
            )
            center = np.array(center_equivalent_px(*offset, FOCAL))
            left = center - TRUE @ cmd + rng.normal(0.0, 1.5, size=2)
            offset = _screen_from_center(*left)
            if math.hypot(*offset) < 20:
                break
        targets.append(
            {"target_id": target_id, "final_dx_px": offset[0], "final_dy_px": offset[1],
             "target_radius_px": 40.0}
        )
    # A lost frame: the "after" offset belongs to another target.
    moves.append({"target_id": 999, "move_index": 0, "kind": "first", "px_dx": 200.0,
                  "px_dy": 0.0, "cmd_dx_mm": 20.0, "cmd_dy_mm": 0.0})
    targets.append({"target_id": 999, "final_dx_px": -400.0, "final_dy_px": 250.0,
                    "target_radius_px": 40.0})
    # The last target's final detection was skipped: blank cells.
    targets.append({"target_id": 1000, "final_dx_px": "", "final_dy_px": ""})
    moves.append({"target_id": 1000, "move_index": 0, "kind": "first", "px_dx": 100.0,
                  "px_dy": 0.0, "cmd_dx_mm": 10.0, "cmd_dy_mm": 0.0})

    run_dir.mkdir()
    for name, rows in (("moves.csv", moves), ("targets.csv", targets)):
        with (run_dir / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=sorted({k for r in rows for k in r}))
            writer.writeheader()
            writer.writerows(rows)


def test_fit_recovers_known_gain_error(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    _write_run(run_dir, np.random.default_rng(3))

    samples = load_samples(run_dir)
    assert not any(s.target_id == 1000 for s in samples)
    assert any(s.kind == "correction" for s in samples)

    fit = fit_gain(samples, CONFIG)

    assert fit.n_dropped >= 1
    assert fit.px_per_inch_x == pytest.approx(1.2 * 230, rel=0.01)
    assert fit.px_per_inch_y == pytest.approx(0.95 * 220, rel=0.01)
    assert abs(fit.matrix_px_per_mm[0][1]) < 0.1 and abs(fit.matrix_px_per_mm[1][0]) < 0.1
    assert fit.first_move_error_pct_after_fit < 0.25 * fit.first_move_error_pct_now
    assert fit.first_move_hit_pct_after_fit >= fit.first_move_hit_pct_now
    horizontal = next(r for r in fit.by_direction if r["direction"] == "horizontal")
    assert horizontal["achieved_over_asked_median"] == pytest.approx(1.2, abs=0.03)


def test_runs_without_signed_moves_give_no_samples(tmp_path: Path) -> None:
    run_dir = tmp_path / "old"
    run_dir.mkdir()
    (run_dir / "moves.csv").write_text("t_s,kind,dist_px\n0.3,first,120\n", encoding="utf-8")
    (run_dir / "targets.csv").write_text("t_s,outcome\n0.4,hit\n", encoding="utf-8")

    assert load_samples(run_dir) == []
