"""Tests for the synchronous one-target pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from so101_aimbot.pipeline import Pipeline
from so101_aimbot.planning.calibrate import pixel_delta_to_mouse_mm
from so101_aimbot.types import CursorState, FrameBundle, PerceptionResult, Target


class FakeMouse:
    def __init__(self) -> None:
        self.events: list[tuple[str, float, float] | tuple[str]] = []

    def move_xy_mm(self, dx_mm: float, dy_mm: float) -> None:
        self.events.append(("move", dx_mm, dy_mm))

    def click(self) -> None:
        self.events.append(("click",))


def test_run_once_moves_in_planned_direction_without_early_click(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mouse = FakeMouse()
    pipeline = Pipeline(
        mouse=mouse,  # type: ignore[arg-type]
        perception_config={},
        robot_config={},
        actuate=True,
    )
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    perception = PerceptionResult(
        targets=[Target(130.0, 70.0)],
        cursor=CursorState(100.0, 100.0),
        selected=Target(130.0, 70.0),
    )
    monkeypatch.setattr(
        pipeline,
        "perceive",
        lambda _: (FrameBundle(raw=frame), perception),
    )

    step = pipeline.run_once(frame)

    expected_dx, expected_dy = pixel_delta_to_mouse_mm(30.0, -30.0)
    assert step.command is not None
    move = mouse.events[0]
    assert move[0] == "move"
    assert move[1:] == pytest.approx((expected_dx, expected_dy))
    assert mouse.events == [move]


def test_perceive_skips_perspective_warp_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_corners(*_args: object, **_kwargs: object) -> np.ndarray:
        raise AssertionError("corner search should not run")

    def fail_warp(*_args: object, **_kwargs: object) -> np.ndarray:
        raise AssertionError("perspective warp should not run")

    seen: dict[str, tuple[int, ...]] = {}

    def targets(frame: np.ndarray, **_kwargs: object) -> list[Target]:
        seen["targets"] = frame.shape
        return [Target(4.0, 5.0, radius_px=3.0)]

    def cursor(frame: np.ndarray, **_kwargs: object) -> CursorState:
        seen["cursor"] = frame.shape
        return CursorState(1.0, 2.0)

    monkeypatch.setattr("so101_aimbot.pipeline.find_game_corners", fail_corners)
    monkeypatch.setattr("so101_aimbot.pipeline.warp_game_region", fail_warp)
    monkeypatch.setattr("so101_aimbot.pipeline.detect_targets", targets)
    monkeypatch.setattr("so101_aimbot.pipeline.detect_cursor", cursor)

    pipeline = Pipeline(
        perception_config={"perspective_warp": False},
        robot_config={},
        actuate=False,
    )
    frame = np.zeros((20, 30, 3), dtype=np.uint8)
    bundle, result = pipeline.perceive(frame)

    assert bundle.warped is None
    assert np.shares_memory(bundle.raw, frame)
    assert seen == {"targets": frame.shape, "cursor": frame.shape}
    assert result.targets == [Target(4.0, 5.0, radius_px=3.0)]
    assert result.cursor == CursorState(1.0, 2.0)
    assert result.selected == Target(4.0, 5.0, radius_px=3.0)


def test_run_once_does_nothing_without_cursor_or_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mouse = FakeMouse()
    pipeline = Pipeline(
        mouse=mouse,  # type: ignore[arg-type]
        perception_config={},
        robot_config={},
        actuate=True,
    )
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    perception = PerceptionResult()
    monkeypatch.setattr(
        pipeline,
        "perceive",
        lambda _: (FrameBundle(raw=frame), perception),
    )

    step = pipeline.run_once(frame)

    assert step.command is None
    assert mouse.events == []
