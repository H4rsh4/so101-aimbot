"""Unit tests for mouse-to-cursor scaling."""

from __future__ import annotations

import pytest

from so101_aimbot.planning.calibrate import (
    MouseCursorCalibration,
    cursor_px_per_inch_from_travel,
    load_mouse_calibration,
    pixel_delta_to_mouse_mm,
    px_per_mm_from_inch,
    set_cursor_px_per_inch,
    set_cursor_scale_from_travel,
)


def test_one_inch_of_mouse_travel_is_800_cursor_pixels() -> None:
    assert px_per_mm_from_inch(800) == pytest.approx(800 / 25.4)


def test_pixel_delta_to_mouse_mm_uses_axis_scales() -> None:
    calibration = MouseCursorCalibration(px_per_mm_x=20.0, px_per_mm_y=10.0)
    assert pixel_delta_to_mouse_mm(
        40.0, -20.0, calibration
    ) == pytest.approx((2.0, -2.0))


def test_pixel_delta_uses_configured_800_pixels_per_inch() -> None:
    calibration = load_mouse_calibration()
    dx_mm, dy_mm = pixel_delta_to_mouse_mm(800.0, -400.0, calibration)
    assert dx_mm == pytest.approx(25.4)
    assert dy_mm == pytest.approx(-12.7)


def test_travel_measurement_converts_to_pixels_per_inch() -> None:
    assert cursor_px_per_inch_from_travel(25.4, 800) == pytest.approx(800)
    assert cursor_px_per_inch_from_travel(12.7, -400) == pytest.approx(800)


@pytest.mark.parametrize(
    ("cursor_px_per_inch",),
    [(0,), (-1,)],
)
def test_px_per_mm_from_inch_rejects_non_positive(cursor_px_per_inch: float) -> None:
    with pytest.raises(ValueError):
        px_per_mm_from_inch(cursor_px_per_inch)


def test_set_cursor_scale_from_travel_round_trips(tmp_path) -> None:
    path = tmp_path / "mouse.yaml"
    calibration = set_cursor_scale_from_travel(25.4, 800, mouse_yaml=path)
    loaded = load_mouse_calibration(path)
    assert calibration.px_per_mm_x == pytest.approx(800 / 25.4)
    assert loaded.px_per_mm_x == pytest.approx(calibration.px_per_mm_x)
    assert loaded.px_per_mm_y == pytest.approx(calibration.px_per_mm_y)
    text = path.read_text()
    assert "game_width" not in text
    assert "warp" not in text


def test_set_cursor_px_per_inch_can_differ_by_axis(tmp_path) -> None:
    path = tmp_path / "mouse.yaml"
    set_cursor_px_per_inch(800, 400, mouse_yaml=path)
    loaded = load_mouse_calibration(path)
    assert loaded.px_per_mm_x == pytest.approx(800 / 25.4)
    assert loaded.px_per_mm_y == pytest.approx(400 / 25.4)
