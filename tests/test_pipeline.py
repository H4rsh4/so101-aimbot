"""Tests for the synchronous one-target pipeline."""

from __future__ import annotations

import time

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

    def move_mouse_mm(self, forward_mm: float, left_mm: float, *, correction: bool = False) -> None:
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


def test_control_worker_logs_signed_offsets_and_final_residual() -> None:
    events: list[BenchEvent] = []
    mouse = FakeMouse()
    mouse.last_slide_mm = (2.0, -7.5)  # type: ignore[attr-defined]
    mouse.last_settle_error_mm = (0.25, -0.5)  # type: ignore[attr-defined]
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

    def seen(cursor_x: float, cursor_y: float = 100.0) -> PerceptionResult:
        return PerceptionResult(
            targets=[target], cursor=CursorState(cursor_x, cursor_y), selected=target
        )

    snapshots = iter(
        [
            Snapshot(seq=1, captured_at=1.0, frame=frame, on_target=False, perception=seen(100.0, 130.0)),
            # The quick check fires before full detection of frame 2 finishes.
            Snapshot(seq=2, captured_at=2.0, frame=frame, on_target=True, perception=None),
        ]
    )
    worker._look = lambda *, allow_quick: next(snapshots, None)  # type: ignore[method-assign]
    # Detection of frame 2 lands while the click is under way.
    pipeline.shared.publish(
        Snapshot(seq=2, captured_at=2.0, frame=frame, on_target=True, perception=seen(196.0, 103.0))
    )

    worker._step()
    pipeline.logger.flush(timeout=2.0)

    move, done = (e.fields for e in events)
    assert move["target_id"] == done["target_id"] == 0
    assert move["move_index"] == 0
    assert move["seq"] == 1
    assert (move["px_dx"], move["px_dy"]) == pytest.approx((100.0, -30.0))
    expected = pixel_delta_to_mouse_mm(100.0, -30.0)
    assert (move["cmd_dx_mm"], move["cmd_dy_mm"]) == pytest.approx(expected)
    assert (move["slide_dx_mm"], move["slide_dy_mm"]) == (7.5, -2.0)
    assert (move["servo_err_x_mm"], move["servo_err_y_mm"]) == pytest.approx((0.25, -0.5))
    assert done["final_seq"] == 2
    assert (done["final_dx_px"], done["final_dy_px"]) == pytest.approx((4.0, -3.0))


def test_final_residual_is_blank_when_detection_was_skipped() -> None:
    events: list[BenchEvent] = []
    pipeline = Pipeline(
        mouse=FakeMouse(),  # type: ignore[arg-type]
        perception_config={"frame_delay_s": 0.0},
        robot_config={},
        actuate=True,
        event_callback=events.append,
    )
    worker = ControlWorker(pipeline)
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    snapshots = iter([Snapshot(seq=7, captured_at=1.0, frame=frame, on_target=True)])
    worker._look = lambda *, allow_quick: next(snapshots, None)  # type: ignore[method-assign]

    worker._step()
    pipeline.logger.flush(timeout=2.0)

    (done,) = (e.fields for e in events)
    assert done["reason"] == "center on target"
    assert "final_dx_px" not in done and "final_dy_px" not in done


def test_shared_state_keeps_only_recent_detections() -> None:
    from so101_aimbot.pipeline import SharedState

    shared = SharedState()
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    empty = PerceptionResult(targets=[], cursor=None, selected=None)
    for seq in range(1, SharedState.RECENT_DETECTIONS + 11):
        shared.publish(Snapshot(seq=seq, captured_at=0.0, frame=frame, on_target=False))
        shared.publish(Snapshot(seq=seq, captured_at=0.0, frame=frame, on_target=False, perception=empty))

    assert shared.detection_for(1) is None
    assert shared.detection_for(SharedState.RECENT_DETECTIONS + 10) is empty


class CountingMouse(FakeMouse):
    """A fake mouse whose counts report ``gain`` times each move, in screen millimetres."""

    count_verify = True
    count_verify_radius_ratio = 0.6
    count_verify_latency_s = 0.0

    def __init__(self, gain: float) -> None:
        super().__init__()
        self.gain = gain
        self.view = [0.0, 0.0]
        self.history: list[tuple[float, tuple[float, float]]] = []

    def move_mouse_mm(self, forward_mm: float, left_mm: float, *, correction: bool = False) -> None:
        super().move_mouse_mm(forward_mm, left_mm)
        self.view[0] += -left_mm * self.gain
        self.view[1] += -forward_mm * self.gain
        self.history.append((time.perf_counter(), tuple(self.view)))

    def count_reference(self, t: float) -> tuple[float, float]:
        earlier = [view for when, view in self.history if when <= t]
        return earlier[-1] if earlier else (0.0, 0.0)

    def counted_view_mm(self, ref: tuple[float, float]) -> tuple[float, float]:
        return self.view[0] - ref[0], self.view[1] - ref[1]


def _counting_worker(gain: float, later: list[Snapshot]) -> tuple[CountingMouse, ControlWorker]:
    mouse = CountingMouse(gain)
    pipeline = Pipeline(
        mouse=mouse,  # type: ignore[arg-type]
        perception_config={"max_corrections": 2, "frame_delay_s": 0.0, "click_radius_ratio": 0.8},
        robot_config={},
        actuate=True,
    )
    worker = ControlWorker(pipeline)
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    target = Target(200.0, 100.0, radius_px=20.0)
    first = Snapshot(seq=1, captured_at=1.0, frame=frame, on_target=False,
                     perception=PerceptionResult(targets=[target], cursor=CursorState(100.0, 100.0), selected=target))
    snapshots = iter([first, *later])
    looked: list[int] = []

    def look(*, allow_quick: bool) -> Snapshot | None:
        snap = next(snapshots, None)
        looked.append(snap.seq if snap else -1)
        worker._last_snap = snap
        return snap

    worker._look = look  # type: ignore[method-assign]
    worker.looked = looked  # type: ignore[attr-defined]
    return mouse, worker


def test_counts_on_target_click_without_waiting_for_a_frame() -> None:
    mouse, worker = _counting_worker(1.0, [])
    worker._step()
    assert [e[0] for e in mouse.events] == ["move", "click"]
    assert worker.stats.count_clicks == 1 and worker.looked == [1]  # type: ignore[attr-defined]


def test_counts_short_of_target_correct_from_the_counts() -> None:
    mouse, worker = _counting_worker(0.8, [])
    worker._step()
    assert [e[0] for e in mouse.events] == ["move", "move", "click"]
    want, _ = pixel_delta_to_mouse_mm(100.0, 0.0)
    # The correction asks for what the counts say is left: 20% of the move.
    assert -mouse.events[1][2] == pytest.approx(0.2 * want, rel=1e-6)
    assert worker.stats.count_clicks == 1 and worker.looked == [1]  # type: ignore[attr-defined]


def test_dead_counts_hand_the_target_to_the_screen() -> None:
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    on_target = Snapshot(seq=2, captured_at=2.0, frame=frame, on_target=True, perception=None)
    mouse, worker = _counting_worker(0.0, [on_target])
    worker._step()
    assert [e[0] for e in mouse.events] == ["move", "click"]
    assert worker.stats.count_clicks == 0 and worker.looked == [1, 2]  # type: ignore[attr-defined]


def test_next_target_comes_from_the_same_frame_after_a_count_click() -> None:
    mouse = CountingMouse(1.0)
    pipeline = Pipeline(
        mouse=mouse,  # type: ignore[arg-type]
        perception_config={"max_corrections": 2, "frame_delay_s": 0.0, "frame_chain": 1},
        robot_config={},
        actuate=True,
    )
    worker = ControlWorker(pipeline)
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    near, far = Target(200.0, 100.0, radius_px=20.0), Target(100.0, 300.0, radius_px=20.0)
    first = Snapshot(seq=1, captured_at=1.0, frame=frame, on_target=False,
                     perception=PerceptionResult(targets=[near, far], cursor=CursorState(100.0, 100.0), selected=near))
    looks = iter([first])

    def look(*, allow_quick: bool) -> Snapshot | None:
        snap = next(looks, None)
        worker._last_snap = snap
        return snap

    worker._look = look  # type: ignore[method-assign]
    worker._step()
    worker._step()
    moves = [e for e in mouse.events if e[0] == "move"]
    assert [e[0] for e in mouse.events] == ["move", "click", "move", "click"]
    # The second move is the second target's offset in the frame less the
    # counted travel to the first (perspective makes it not a pixel difference).
    far_mm, near_mm = pixel_delta_to_mouse_mm(0.0, 200.0), pixel_delta_to_mouse_mm(100.0, 0.0)
    want = (far_mm[0] - near_mm[0], far_mm[1] - near_mm[1])
    assert (-moves[1][2], -moves[1][1]) == pytest.approx(want, rel=1e-6)
    assert worker.stats.count_clicks == 2 and worker.stats.frame_chained == 1
    worker._step()  # the frame's targets are used up: look again (none left here)
    assert len(mouse.events) == 4


def test_same_frame_targets_far_out_in_the_old_frame_need_a_fresh_look() -> None:
    mouse = CountingMouse(1.0)
    mouse.count_verify_max_mm = 25.0  # type: ignore[attr-defined]
    pipeline = Pipeline(
        mouse=mouse,  # type: ignore[arg-type]
        perception_config={"max_corrections": 2, "frame_delay_s": 0.0, "frame_chain": 2},
        robot_config={},
        actuate=True,
    )
    worker = ControlWorker(pipeline)
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    # After clicking the near one, the far one is only ~500 px (~23 mm) away,
    # but in the frame it was ~600 px (~26 mm) out, where errors are larger.
    near, far = Target(200.0, 100.0, radius_px=20.0), Target(700.0, 100.0, radius_px=20.0)
    first = Snapshot(seq=1, captured_at=1.0, frame=frame, on_target=False,
                     perception=PerceptionResult(targets=[near, far], cursor=CursorState(100.0, 100.0), selected=near))
    looks = iter([first])

    def look(*, allow_quick: bool) -> Snapshot | None:
        snap = next(looks, None)
        worker._last_snap = snap
        return snap

    worker._look = look  # type: ignore[method-assign]
    worker._step()
    worker._step()
    assert [e[0] for e in mouse.events] == ["move", "click"]
    assert worker.stats.frame_chained == 0


def test_expected_time_choice_prefers_cheap_vertical_moves_over_nearer_sideways_ones() -> None:
    mouse = FakeMouse()
    pipeline = Pipeline(
        mouse=mouse,  # type: ignore[arg-type]
        perception_config={"target_choice": {"x_ms_per_mm": 20.0, "y_ms_per_mm": 5.0, "lookahead": 0.0}},
        robot_config={},
        actuate=True,
    )
    worker = ControlWorker(pipeline)
    side, down = Target(300.0, 100.0, radius_px=20.0), Target(100.0, 350.0, radius_px=20.0)
    seen = PerceptionResult(targets=[side, down], cursor=CursorState(100.0, 100.0), selected=side)
    assert worker._choose_target(seen).selected is down
    nearest = ControlWorker(Pipeline(mouse=mouse, perception_config={}, robot_config={}, actuate=True))  # type: ignore[arg-type]
    assert nearest._choose_target(seen).selected is side
