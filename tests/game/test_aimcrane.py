from __future__ import annotations

import math

import pytest

from so101_aimbot.game.aimcrane import GameSettings, calibration_for, parse_results
from so101_aimbot.planning.calibrate import center_equivalent_px


def test_settings_give_the_page_turn_rate_and_fov() -> None:
    cod = GameSettings(match_game="Call of Duty (MW / Warzone)", sensitivity=5)
    assert cod.deg_per_count == pytest.approx(0.033)
    assert cod.hfov_deg == 80.0
    default = GameSettings(match_game=None)
    assert default.deg_per_count == pytest.approx(0.033)
    assert default.hfov_deg == pytest.approx(106.26)


def test_one_grid_column_is_13_8_mm_at_800_cpi() -> None:
    """The game's columns are 14.3 deg apart; at 0.033 deg/count and 800 CPI
    that is 13.8 mm of mouse travel (from reading the game script)."""
    cal = calibration_for(GameSettings(), canvas_width_px=1323, mouse_counts_per_inch=800)
    assert cal.focal_px is not None
    column_px = cal.focal_px * math.tan(math.radians(14.3))  # on-screen offset of the next column
    yaw_px, _ = center_equivalent_px(column_px, 0.0, cal.focal_px)
    assert yaw_px / cal.px_per_mm_x == pytest.approx(13.8, abs=0.05)


def test_results_are_read_from_the_score_panel_only() -> None:
    text = (
        "Time left\n0 s\nHits\n3\nMisses\n9\n"  # live counters above the canvas
        "Score: 5,148\nNew best\nAgain\nHits\n52\nMisses\n1\nAccuracy\n98.1%\nPer hit\n581 ms\n"
    )
    assert parse_results(text) == {
        "score": 5148.0, "hits": 52.0, "misses": 1.0, "accuracy_pct": 98.1, "per_hit_ms": 581.0,
    }
    assert parse_results("Time left\n12 s\nHits\n3") == {}
