"""Tests for the synchronous one-target pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from so101_aimbot.eval.events import BenchEvent
from so101_aimbot.pipeline import ControlWorker, Pipeline, Snapshot
from so101_aimbot.planning.calibrate import pixel_delta_to_mouse_mm
from so101_aimbot.types import CursorState, FrameBundle, PerceptionResult, Target


class FakeMouse:
    def __init__(self) -> None:
        self.events: list[tuple[str, float, float] | tuple[str]] = []
        self.last_traj_s = 0.0
        self.last_settle_s = 0.0

    def move_mouse_mm(self, forward_mm: float, left_mm: float) -> None:
        self.events.append(("move", forward_mm, left_mm))

    def click(self, *, on_pressed: object = None) -> None:
        self.events.append(("click",))
        if callable(on_pressed):
            on_pressed()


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
    assert move[1:] == pytest.approx((-expected_dy, -expected_dx))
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


def test_control_worker_never_blind_clicks_when_off_target_after_corrections() -> None:
    mouse = FakeMouse()
    pipeline = Pipeline(
        mouse=mouse,  # type: ignore[arg-type]
        perception_config={"max_corrections": 1, "frame_delay_s": 0.0, "click_radius_ratio": 0.8},
        robot_config={},
        actuate=True,
    )
    worker = ControlWorker(pipeline)
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    off_target = PerceptionResult(
        targets=[Target(200.0, 100.0, radius_px=20.0)],
        cursor=CursorState(100.0, 100.0),
        selected=Target(200.0, 100.0, radius_px=20.0),
    )
    snapshots = iter(
        Snapshot(seq=i, captured_at=float(i), frame=frame, on_target=False, perception=off_target)
        for i in range(1, 6)
    )
    worker._look = lambda *, allow_quick: next(snapshots, None)  # type: ignore[method-assign]

    worker._step()

    assert [e[0] for e in mouse.events] == ["move", "move"]
    assert worker.stats.clicks == 0
    assert worker.stats.aborted == 1


def test_control_worker_waits_for_stable_frame_before_correcting() -> None:
    mouse = FakeMouse()
    pipeline = Pipeline(
        mouse=mouse,  # type: ignore[arg-type]
        perception_config={"max_corrections": 1, "frame_delay_s": 0.0, "stable_tol_px": 6.0},
        robot_config={},
        actuate=True,
    )
    worker = ControlWorker(pipeline)
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    target = Target(200.0, 100.0, radius_px=20.0)

    def seen(cursor_x: float) -> PerceptionResult:
        return PerceptionResult(targets=[target], cursor=CursorState(cursor_x, 100.0), selected=target)

    snapshots = iter(
        [
            Snapshot(seq=1, captured_at=1.0, frame=frame, on_target=False, perception=seen(100.0)),
            # Stale frame still shows the pre-move cursor, then the display catches up.
            Snapshot(seq=2, captured_at=2.0, frame=frame, on_target=False, perception=seen(100.0)),
            Snapshot(seq=3, captured_at=3.0, frame=frame, on_target=False, perception=seen(198.0)),
            Snapshot(seq=4, captured_at=4.0, frame=frame, on_target=False, perception=seen(198.0)),
        ]
    )
    worker._look = lambda *, allow_quick: next(snapshots, None)  # type: ignore[method-assign]

    worker._step()

    assert [e[0] for e in mouse.events] == ["move", "click"]
    assert worker.stats.aborted == 0


def test_control_worker_clicks_immediately_when_post_move_quick_check_is_on_target() -> None:
    mouse = FakeMouse()
    pipeline = Pipeline(
        mouse=mouse,  # type: ignore[arg-type]
        perception_config={"max_corrections": 2, "frame_delay_s": 0.0, "click_radius_ratio": 0.8},
        robot_config={},
        actuate=True,
    )
    worker = ControlWorker(pipeline)
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    off_target = PerceptionResult(
        targets=[Target(200.0, 100.0, radius_px=20.0)],
        cursor=CursorState(100.0, 100.0),
        selected=Target(200.0, 100.0, radius_px=20.0),
    )
    snapshots = iter(
        [
            Snapshot(seq=1, captured_at=1.0, frame=frame, on_target=False, perception=off_target),
            # Quick post-move snapshot confirms on_target without needing full perception.
            Snapshot(seq=2, captured_at=2.0, frame=frame, on_target=True, perception=None),
        ]
    )
    worker._look = lambda *, allow_quick: next(snapshots, None)  # type: ignore[method-assign]

    worker._step()

    assert [e[0] for e in mouse.events] == ["move", "click"]
    assert worker.stats.clicks == 1
    assert worker.stats.aborted == 0


def test_control_worker_reports_target_time_budget() -> None:
    events: list[BenchEvent] = []
    mouse = FakeMouse()
    pipeline = Pipeline(
        mouse=mouse,  # type: ignore[arg-type]
        perception_config={"max_corrections": 2, "frame_delay_s": 0.0, "stable_tol_px": 6.0},
        robot_config={},
        actuate=True,
        event_callback=events.append,
    )
    worker = ControlWorker(pipeline)
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    target = Target(200.0, 100.0, radius_px=20.0)

    def seen(cursor_x: float) -> PerceptionResult:
        return PerceptionResult(targets=[target], cursor=CursorState(cursor_x, 100.0), selected=target)

    snapshots = iter(
        [
            Snapshot(seq=1, captured_at=1.0, frame=frame, on_target=False, perception=seen(100.0)),
            Snapshot(seq=2, captured_at=2.0, frame=frame, on_target=False, perception=seen(170.0)),
            Snapshot(seq=3, captured_at=3.0, frame=frame, on_target=False, perception=seen(170.0)),
            Snapshot(seq=4, captured_at=4.0, frame=frame, on_target=True, perception=None),
        ]
    )
    worker._look = lambda *, allow_quick: next(snapshots, None)  # type: ignore[method-assign]

    worker._step()
    pipeline.logger.flush(timeout=2.0)

    assert [e.kind for e in events] == ["move", "move", "target"]
    assert [e.fields["kind"] for e in events[:2]] == ["first", "correction"]
    done = events[-1].fields
    assert done["outcome"] == "hit"
    assert done["corrections"] == 1
    assert done["first_move_px"] == pytest.approx(100.0)
    assert done["first_residual_px"] == pytest.approx(30.0)
    phases = sum(
        float(done[k])
        for k in ("wait_ms", "plan_ms", "motion_ms", "settle_ms", "click_ms", "other_ms")
    )
    assert phases == pytest.approx(float(done["cycle_ms"]), abs=1e-6)


def test_run_once_reports_stage_timings(monkeypatch: pytest.MonkeyPatch) -> None:
    mouse = FakeMouse()
    pipeline = Pipeline(
        mouse=mouse,  # type: ignore[arg-type]
        perception_config={},
        robot_config={},
        actuate=True,
    )
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    # Target on the cursor: the pipeline moves (a tiny amount) and clicks.
    perception = PerceptionResult(
        targets=[Target(101.0, 100.0, radius_px=10.0)],
        cursor=CursorState(100.0, 100.0),
        selected=Target(101.0, 100.0, radius_px=10.0),
    )
    monkeypatch.setattr(
        pipeline,
        "perceive",
        lambda _: (FrameBundle(raw=frame), perception),
    )

    step = pipeline.run_once(frame)

    assert list(step.timings_ms) == ["perceive", "plan", "move", "click"]
    assert all(ms >= 0.0 for ms in step.timings_ms.values())
