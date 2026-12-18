"""Threaded perception / mouse-control pipeline.

A perception thread grabs frames as fast as it can. For each frame it first
publishes a cheap "is the crosshair on purple" check, then the full target
detection. A control thread consumes only frames captured after the arm last
stopped moving: an on-target frame is clicked immediately, anything else is
planned and moved toward. The click press and every settled move wake the
perception thread so the next frame is grabbed right away.
"""

from __future__ import annotations

import dataclasses
import math
import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from so101_aimbot.config import load_config
from so101_aimbot.control.arm import ArmController
from so101_aimbot.control.mouse import MouseController
from so101_aimbot.eval.timing import StageTimer
from so101_aimbot.perception.detect import (
    center_cursor,
    center_on_target,
    detect_cursor,
    detect_targets,
)
from so101_aimbot.perception.preprocess import find_game_corners, warp_game_region
from so101_aimbot.perception.select import select_nearest_target
from so101_aimbot.planning.calibrate import current_calibration, pixel_delta_to_mouse_mm
from so101_aimbot.planning.trajectory import plan_mouse_command
from so101_aimbot.async_log import AsyncLogger
from so101_aimbot.eval.events import BenchEventCallback
from so101_aimbot.types import (
    CursorState,
    FrameBundle,
    MouseCommand,
    PerceptionResult,
    Target,
)

class FrameSource(Protocol):
    def read_latest(self, *, drain: int = ...) -> NDArray[np.uint8]: ...

    def release(self) -> None: ...


@dataclass(slots=True)
class PipelineStep:
    """Everything produced from one camera frame."""

    frames: FrameBundle
    perception: PerceptionResult
    command: MouseCommand | None
    # Wall-clock milliseconds per stage: perceive, plan, move, click.
    timings_ms: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Snapshot:
    """One captured frame and what perception has learned about it so far.

    The quick on-target result is published first with ``perception=None``;
    the same ``seq`` is republished once full detection finishes.
    """

    seq: int
    captured_at: float
    frame: NDArray[np.uint8]
    on_target: bool
    perception: PerceptionResult | None = None


@dataclass(slots=True)
class RunStats:
    """Counters and timing totals the control thread reports on exit."""

    started_at: float = dataclasses.field(default_factory=time.perf_counter)
    clicks: int = 0
    center_clicks: int = 0
    # Clicks decided on the arm mouse's counts instead of a fresh frame, and
    # targets taken from an earlier frame without a new look.
    count_clicks: int = 0
    frame_chained: int = 0
    moves: int = 0
    aborted: int = 0
    suspect_misclicks: int = 0
    latency_s: float = 0.0
    traj_s: float = 0.0
    settle_s: float = 0.0
    last_click_at: float | None = None
    click_interval_s: float = 0.0
    click_intervals: int = 0

    def record_click(self, now: float) -> None:
        if self.last_click_at is not None:
            self.click_interval_s += now - self.last_click_at
            self.click_intervals += 1
        self.last_click_at = now
        self.clicks += 1

    def summary(self) -> str:
        elapsed = time.perf_counter() - self.started_at
        moves = max(self.moves, 1)
        c2c = (
            f", {1e3 * self.click_interval_s / self.click_intervals:.0f}ms click-to-click"
            if self.click_intervals > 0
            else ""
        )
        return (
            f"[stats] {elapsed:.1f}s  clicks={self.clicks} "
            f"({self.clicks / max(elapsed, 1e-9):.2f}/s{c2c}, center={self.center_clicks}, "
            f"on counts={self.count_clicks}, same frame={self.frame_chained}, "
            f"aborted={self.aborted}, suspect misses={self.suspect_misclicks})  "
            f"moves={self.moves} ({self.moves / max(self.clicks, 1):.2f}/click)  "
            f"avg per move: frame age={1e3 * self.latency_s / moves:.0f}ms "
            f"traj={1e3 * self.traj_s / moves:.0f}ms "
            f"settle={1e3 * self.settle_s / moves:.0f}ms"
        )


class SharedState:
    """Latest snapshot plus the timing marks both workers coordinate on."""

    # Full detections kept by frame seq, so the control thread can look up a
    # frame it acted on from the quick check alone once detection catches up.
    RECENT_DETECTIONS = 64

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._latest: Snapshot | None = None
        self._recent: dict[int, PerceptionResult] = {}
        self.kick = threading.Event()
        self.stop = threading.Event()
        self.motion_done_at = 0.0
        self.last_click_at = -math.inf
        self.error: BaseException | None = None

    def publish(self, snapshot: Snapshot) -> None:
        with self._cond:
            self._latest = snapshot
            if snapshot.perception is not None:
                self._recent[snapshot.seq] = snapshot.perception
                while len(self._recent) > self.RECENT_DETECTIONS:
                    del self._recent[next(iter(self._recent))]
            self._cond.notify_all()

    def latest(self) -> Snapshot | None:
        with self._cond:
            return self._latest

    def detection_for(self, seq: int) -> PerceptionResult | None:
        """Full detection of frame ``seq``, if it ran and is still kept."""
        with self._cond:
            return self._recent.get(seq)

    def wait_for(
        self,
        *,
        after: float,
        min_seq: int = 0,
        full: bool = False,
        timeout: float | None = None,
    ) -> Snapshot | None:
        """Block until a snapshot captured at or after ``after`` is available.

        Returns None on stop or timeout.
        """
        deadline = None if timeout is None else time.perf_counter() + timeout
        with self._cond:
            while not self.stop.is_set():
                snap = self._latest
                if (
                    snap is not None
                    and snap.captured_at >= after
                    and snap.seq >= min_seq
                    and (not full or snap.perception is not None)
                ):
                    return snap
                wait_s = 0.1
                if deadline is not None:
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0.0:
                        return None
                    wait_s = min(wait_s, remaining)
                self._cond.wait(wait_s)
        return None

    def fail(self, error: BaseException) -> None:
        if self.error is None:
            self.error = error
        self.stop.set()
        self.kick.set()
        with self._cond:
            self._cond.notify_all()


class Pipeline:
    """Perceive targets and drive the mouse toward them.

    ``start`` runs perception and control on separate threads. ``run_once``
    is the synchronous one-frame helper used by tests and offline scripts.
    """

    def __init__(
        self,
        arm: ArmController | None = None,
        mouse: MouseController | None = None,
        *,
        perception_config: dict[str, Any] | None = None,
        robot_config: dict[str, Any] | None = None,
        actuate: bool = False,
        event_callback: BenchEventCallback | None = None,
    ) -> None:
        self.perception_config = (
            perception_config if perception_config is not None else load_config("perception")
        )
        self.robot_config = (
            robot_config if robot_config is not None else load_config("robot")
        )
        self.logger = AsyncLogger(event_callback)
        self.mouse = mouse
        if self.mouse is None and arm is not None:
            self.mouse = MouseController(arm, config=self.robot_config)

        self.actuate = bool(actuate)
        if self.actuate and self.mouse is None:
            raise ValueError("actuate=True requires a mouse controller or arm")

        self._corners: NDArray[np.float32] | None = None
        self.shared = SharedState()
        self._threads: list[threading.Thread] = []

    # ------------------------------------------------------------------ perception

    def perceive(self, frame: NDArray[np.uint8]) -> tuple[FrameBundle, PerceptionResult]:
        """Detect targets, locate the cursor, then choose the nearest target."""
        warp = bool(self.perception_config.get("perspective_warp", True))
        warped: NDArray[np.uint8] | None = None
        work = frame
        if warp:
            if self._corners is None:
                self._corners = find_game_corners(frame, config=self.perception_config)
            if self._corners is not None:
                size = (
                    int(self.perception_config.get("warp_width", 960)),
                    int(self.perception_config.get("warp_height", 540)),
                )
                warped = warp_game_region(frame, self._corners, size=size)
                work = warped

        cfg = self.perception_config
        scale = float(cfg.get("detect_scale", 1.0))
        small = work
        if 0.0 < scale < 1.0:
            small = cv2.resize(work, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        sx = work.shape[1] / small.shape[1]
        sy = work.shape[0] / small.shape[0]

        offset_x = float(cfg.get("target_offset_x", 0.0))
        offset_y = float(cfg.get("target_offset_y", 0.0))
        targets = [
            Target(
                x=t.x * sx + offset_x,
                y=t.y * sy + offset_y,
                confidence=t.confidence,
                radius_px=t.radius_px * sy,
            )
            for t in detect_targets(small, config=cfg)
        ]
        cursor: CursorState | None
        if cfg.get("cursor_mode", "detect") == "center":
            cursor = center_cursor(work, config=cfg)
        else:
            cursor = detect_cursor(small, config=cfg)
            if cursor is not None:
                cursor = CursorState(x=cursor.x * sx, y=cursor.y * sy)
        selected = select_nearest_target(targets, cursor)
        return (
            FrameBundle(raw=frame, warped=warped),
            PerceptionResult(targets=targets, cursor=cursor, selected=selected),
        )

    def quick_on_target(self, frame: NDArray[np.uint8]) -> bool:
        """Cheap center-patch check; only valid when the cursor is the center."""
        if self.perception_config.get("cursor_mode", "detect") != "center":
            return False
        if bool(self.perception_config.get("perspective_warp", True)):
            return False
        return center_on_target(frame, config=self.perception_config)

    # ------------------------------------------------------------------ planning

    def plan_perception(self, perception: PerceptionResult) -> MouseCommand | None:
        """Convert target-minus-cursor pixels into mouse-pad millimetres."""
        click_radius_ratio = float(self.perception_config.get("click_radius_ratio", 0.8))
        command = plan_mouse_command(
            perception.cursor,
            perception.selected,
            click_radius_ratio=click_radius_ratio,
        )
        if command is None or command.click:
            return command

        assert perception.cursor is not None and perception.selected is not None
        dx_px = abs(perception.selected.x - perception.cursor.x)
        dy_px = abs(perception.selected.y - perception.cursor.y)

        cfg = self.robot_config
        click_within_px = float(cfg.get("click_within_px", 0.0))
        if dx_px < click_within_px and dy_px < click_within_px:
            return MouseCommand(dx=0.0, dy=0.0, click=True)

        # A nearly vertical move can otherwise turn a few pixels of lateral
        # error into a pan reversal. Verify both axes as usual after sliding.
        ignore = float(cfg.get("lateral_ignore_radius_ratio", 0.0)) * perception.selected.radius_px
        if dx_px <= ignore < dy_px:
            command.dx = 0.0

        # Apply the configured gain for short horizontal moves.
        short_move_px = float(cfg.get("short_move_px", 0.0))
        short_move_gain = float(cfg.get("short_move_gain", 1.0))
        if dx_px < short_move_px:
            command.dx *= short_move_gain
        return command

    def plan(self, frame: NDArray[np.uint8]) -> MouseCommand | None:
        """Plan from a frame without moving the robot."""
        _, perception = self.perceive(frame)
        return self.plan_perception(perception)

    # ------------------------------------------------------------------ control

    def execute(
        self,
        command: MouseCommand,
        *,
        on_pressed: Callable[[], None] | None = None,
        timer: StageTimer | None = None,
    ) -> None:
        """Move, wait for the controller to settle, and then click."""
        if not self.actuate:
            return
        if self.mouse is None:
            raise RuntimeError("No mouse controller is configured")

        # Screen right is mouse-left negative and screen down is mouse-forward
        # negative. move_mouse_mm is synchronous and waits for the arm to settle.
        if abs(command.dx) > 1e-9 or abs(command.dy) > 1e-9:
            with timer.stage("move") if timer else nullcontext():
                self.mouse.move_mouse_mm(-command.dy, -command.dx, correction=command.correction)

        # This is deliberately after the blocking move.
        if command.click:
            with timer.stage("click") if timer else nullcontext():
                self.mouse.click(on_pressed=on_pressed)

    def run_once(self, frame: NDArray[np.uint8]) -> PipelineStep:
        """Process and, when enabled, execute one target from one frame."""
        timer = StageTimer()
        with timer.stage("perceive"):
            frames, perception = self.perceive(frame)
        with timer.stage("plan"):
            command = self.plan_perception(perception)
        if command is not None:
            self.execute(command, timer=timer)
        return PipelineStep(
            frames=frames,
            perception=perception,
            command=command,
            timings_ms=timer.lap(),
        )

    def tick(self, frame: NDArray[np.uint8]) -> MouseCommand | None:
        """Compatibility wrapper returning only the generated command."""
        return self.run_once(frame).command

    # ------------------------------------------------------------------ threads

    def start(self, camera_factory: Callable[[], FrameSource]) -> None:
        """Start the perception and control threads.

        The camera is built inside the perception thread because display
        capture handles are thread-local.
        """
        if self._threads:
            raise RuntimeError("Pipeline already started")
        self.shared = SharedState()
        self._threads = [
            PerceptionWorker(self, camera_factory),
            ControlWorker(self),
        ]
        for thread in self._threads:
            thread.start()

    def stop(self) -> None:
        self.shared.stop.set()
        self.shared.kick.set()

    def join(self, timeout: float | None = None) -> None:
        deadline = None if timeout is None else time.perf_counter() + timeout
        for thread in self._threads:
            remaining = None if deadline is None else max(0.0, deadline - time.perf_counter())
            thread.join(remaining)
        self._threads = []
        remaining = None if deadline is None else max(0.0, deadline - time.perf_counter())
        self.logger.flush(remaining)

    @property
    def running(self) -> bool:
        return bool(self._threads) and not self.shared.stop.is_set()

    def latest(self) -> Snapshot | None:
        return self.shared.latest()

    def raise_if_failed(self) -> None:
        if self.shared.error is not None:
            raise self.shared.error

    def emit_bench_event(self, event_kind: str, /, **fields: float | int | str | bool) -> None:
        self.logger.event(event_kind, fields)

    def log(self, message: str) -> None:
        self.logger.log(message)


class PerceptionWorker(threading.Thread):
    """Free-running frame grab, quick center check, then full detection."""

    def __init__(self, pipeline: Pipeline, camera_factory: Callable[[], FrameSource]) -> None:
        super().__init__(name="perception", daemon=True)
        self.pipeline = pipeline
        self.camera_factory = camera_factory

    def run(self) -> None:
        shared = self.pipeline.shared
        camera: FrameSource | None = None
        try:
            camera = self.camera_factory()
            seq = 0
            while not shared.stop.is_set():
                shared.kick.clear()
                captured_at = time.perf_counter()
                frame = camera.read_latest(drain=1)
                capture_ms = 1e3 * (time.perf_counter() - captured_at)
                seq += 1
                snap = Snapshot(
                    seq=seq,
                    captured_at=captured_at,
                    frame=frame,
                    on_target=self.pipeline.quick_on_target(frame),
                )
                shared.publish(snap)
                if shared.kick.is_set():
                    # The arm finished moving or clicked after this frame was
                    # grabbed, so full detection on it would be stale.
                    self.pipeline.emit_bench_event(
                        "frame", seq=seq, capture_ms=capture_ms, skipped=True
                    )
                    continue
                perceive_started = time.perf_counter()
                _, perception = self.pipeline.perceive(frame)
                cursor = perception.cursor
                self.pipeline.emit_bench_event(
                    "frame",
                    seq=seq,
                    capture_ms=capture_ms,
                    detect_ms=1e3 * (time.perf_counter() - perceive_started),
                    n_targets=len(perception.targets),
                    skipped=False,
                    # For the miss check (eval/miss_check.py): capture time on
                    # the perf_counter clock the arm mouse's counts use, and
                    # what was seen, as x:y:radius pixels.
                    captured_pc=snap.captured_at,
                    cursor_x=cursor.x if cursor is not None else None,
                    cursor_y=cursor.y if cursor is not None else None,
                    targets=";".join(f"{t.x:.1f}:{t.y:.1f}:{t.radius_px:.1f}" for t in perception.targets),
                )
                shared.publish(dataclasses.replace(snap, perception=perception))
        except BaseException as error:  # noqa: BLE001
            shared.fail(error)
        finally:
            if camera is not None:
                camera.release()


class ControlWorker(threading.Thread):
    """Owns the arm and handles one target at a time.

    For each target: move toward it, then make up to ``max_corrections``
    correction moves (each planned from a fresh frame) until the crosshair is
    on it, then click, then pick the next target.
    """

    def __init__(self, pipeline: Pipeline) -> None:
        super().__init__(name="control", daemon=True)
        self.pipeline = pipeline
        cfg = pipeline.perception_config
        # Display latency: frames grabbed sooner than this after the arm stops
        # can still show the cursor where it was mid-move.
        self.frame_delay_s = float(cfg.get("frame_delay_s", 0.03))
        self.max_corrections = int(cfg.get("max_corrections", 2))
        # A correction is only planned once two consecutive frames agree on the
        # cursor-to-target offset; otherwise the display is still catching up.
        self.stable_tol_px = float(cfg.get("stable_tol_px", 6.0))
        self.max_stable_frames = int(cfg.get("max_stable_frames", 4))
        # After a click the game spawns a replacement target; wait up to this
        # long for the target count to recover before picking the nearest one.
        self.respawn_wait_s = float(cfg.get("respawn_wait_s", 0.2))
        # Which target next: "nearest", or by expected time (cost_* below):
        # ms per mm sideways and vertical, extra for a move too long to check
        # on the counts, and the share of the cheapest following target added.
        choice = cfg.get("target_choice", "nearest")
        self.choice = dict(choice) if isinstance(choice, dict) else None
        self._min_seq = 0
        self._just_clicked = False
        self._target_count = 0
        self._respawn_expect = 0
        # (target index, sideways mm still needed) when the last slide began,
        # so the next frame of the same target shows how far it really went.
        self._observe_from: tuple[int, float] | None = None
        # The most recent snapshot a look returned: the frame a plan is made from.
        self._last_snap: Snapshot | None = None
        # After a click on the counts: the plan frame, its count reference, the
        # targets already taken from it and how many more may be.
        self._chain: dict[str, Any] | None = None
        self.stats = RunStats()
        self._target = _TargetTimer()

    def run(self) -> None:
        self.stats = RunStats()
        self._target = _TargetTimer()
        try:
            while not self.pipeline.shared.stop.is_set():
                self._step()
        except BaseException as error:  # noqa: BLE001
            self.pipeline.shared.fail(error)
        finally:
            self.pipeline.log(self.stats.summary())

    def _step(self) -> None:
        if self._chain is not None and self._step_from_frame():
            return
        # Right after a click the hit sphere can still be on screen, so the
        # quick center check would click it again.
        snap = self._look(allow_quick=not self._just_clicked)
        if snap is None:
            return
        if snap.on_target and not self._just_clicked:
            self._click("center on target", snap)
            return

        perception = snap.perception
        assert perception is not None
        if self._just_clicked:
            self._just_clicked = False
            if len(_without_center_targets(perception).targets) < len(perception.targets):
                self.stats.suspect_misclicks += 1
            perception = self._await_respawn(perception)
            if perception is None:
                return

        plan_snap = self._last_snap or snap
        perception = self._choose_target(perception)
        command = self._plan(perception)
        if command is None:
            return
        if command.click:
            self._click("already on target", snap)
            return
        self._move(command, perception, snap, label="target")

        # With the arm mouse's counts, check the click and plan corrections
        # from what the mouse reported instead of waiting for a fresh frame.
        if getattr(self.pipeline.mouse, "count_verify", False):
            if self._verify_on_counts(perception, plan_snap):
                return

        self._screen_corrections()

    def _screen_corrections(self) -> None:
        """Correct from fresh frames until on target, or abort after ``max_corrections``."""
        # Always verify on a fresh post-move frame before clicking. Never click
        # blindly after exhausting corrections.
        for attempt in range(self.max_corrections + 1):
            snap = self._look_stable()
            if snap is None:
                return
            if snap.on_target:
                self._click("verified on target", snap)
                return
            assert snap.perception is not None
            command = self._plan(snap.perception)
            if command is None:
                # The target vanished (timed out or was hit); start over.
                return
            if command.click:
                self._click("verified inside core", snap)
                return
            if attempt >= self.max_corrections:
                self.stats.aborted += 1
                self._finish_target("aborted", snap=snap)
                self.pipeline.log("abort (off target after move)")
                return
            self._move(command, snap.perception, snap, label="  correct")

    def _await_respawn(self, perception: PerceptionResult) -> PerceptionResult | None:
        """Read frames until the clicked target's replacement has spawned.

        Targets under the crosshair are ignored, since the hit sphere can
        linger. Gives up after ``respawn_wait_s`` and uses the latest frame.
        """
        deadline = self.pipeline.shared.last_click_at + self.respawn_wait_s
        while True:
            filtered = _without_center_targets(perception)
            if len(filtered.targets) >= self._respawn_expect or time.perf_counter() >= deadline:
                self._target_count = len(filtered.targets)
                return filtered
            snap = self._look(allow_quick=False)
            if snap is None:
                return None
            assert snap.perception is not None
            perception = snap.perception

    def _look(self, *, allow_quick: bool) -> Snapshot | None:
        """Wait for a frame grabbed after the arm settled and the display caught up.

        Returns the quick snapshot when ``allow_quick`` and it is on target,
        otherwise waits for full detection of that frame or a later one.
        """
        shared = self.pipeline.shared
        after = shared.motion_done_at + self.frame_delay_s
        wait_started = time.perf_counter()
        snap = shared.wait_for(after=after, min_seq=self._min_seq)
        if snap is None:
            return None
        if not (allow_quick and snap.on_target) and snap.perception is None:
            snap = shared.wait_for(after=after, min_seq=snap.seq, full=True)
            if snap is None:
                return None
        self._target.wait_s += time.perf_counter() - wait_started
        self._min_seq = snap.seq + 1
        self._last_snap = snap
        if snap.perception is not None and not self._just_clicked:
            self._target_count = len(snap.perception.targets)
        return snap

    def _look_stable(self) -> Snapshot | None:
        """Like ``_look``, but wait until the cursor offset stops changing.

        An on-target frame returns at once. Otherwise up to
        ``max_stable_frames`` later frames are read until two in a row agree,
        so a frame still showing the pre-move cursor never drives a correction.
        """
        snap = self._look(allow_quick=True)
        for _ in range(self.max_stable_frames):
            if snap is None or snap.on_target:
                return snap
            nxt = self._look(allow_quick=True)
            if nxt is None or nxt.on_target:
                return nxt
            if _offsets_agree(snap.perception, nxt.perception, self.stable_tol_px):
                return nxt
            snap = nxt
        return snap

    def _move(
        self,
        command: MouseCommand,
        perception: PerceptionResult,
        snap: Snapshot,
        *,
        label: str,
        observe: bool = True,
    ) -> None:
        cursor = perception.cursor
        target = perception.selected
        assert cursor is not None and target is not None
        latency_s = time.perf_counter() - snap.captured_at
        if observe:
            self._observe(perception)
        else:
            self._observe_from = None
        move_started = time.perf_counter()
        self.pipeline.execute(MouseCommand(dx=command.dx, dy=command.dy, correction=self._target.moves > 0))
        move_s = time.perf_counter() - move_started
        shared = self.pipeline.shared
        shared.motion_done_at = time.perf_counter()
        shared.kick.set()
        mouse = self.pipeline.mouse
        rehomed = bool(getattr(mouse, "last_rehomed", False))
        ik_s = float(getattr(mouse, "last_ik_s", 0.0))
        settle_s = float(getattr(mouse, "last_settle_s", 0.0))
        motion_s = max(0.0, move_s - ik_s - settle_s)
        px_dx = target.x - cursor.x
        px_dy = target.y - cursor.y
        dist_px = math.hypot(px_dx, px_dy)
        dist_mm = math.hypot(command.dx, command.dy)
        servo_err = getattr(mouse, "last_settle_error_mm", None)
        slide = getattr(mouse, "last_slide_mm", None)
        slack = getattr(mouse, "last_slack", None)
        counts = getattr(mouse, "last_counts", None)
        self._observe_from = (self._target.index, _sideways_mm(perception)) if observe else None

        rec = self._target
        is_first = rec.moves == 0
        if is_first:
            rec.first_move_px = dist_px
            rec.first_move_mm = dist_mm
            rec.reaction_s = latency_s
            rec.target_radius_px = target.radius_px
        elif rec.moves == 1:
            rec.first_residual_px = dist_px
        move_index = rec.moves
        rec.moves += 1
        rec.plan_s += ik_s
        rec.motion_s += motion_s
        rec.settle_s += settle_s
        rec.rehomes += int(rehomed)
        # Signed vectors, so a fit can compare what each move was asked to do
        # (px_dx/px_dy, screen pixels, +x right and +y down; cmd_*_mm, the
        # planned mouse millimetres on the same axes) with what it did: the
        # next offset logged for this target_id is what the move left over.
        self.pipeline.emit_bench_event(
            "move",
            kind="first" if is_first else "correction",
            target_id=rec.index,
            move_index=move_index,
            seq=snap.seq,
            px_dx=px_dx,
            px_dy=px_dy,
            cmd_dx_mm=command.dx,
            cmd_dy_mm=command.dy,
            slide_dx_mm=-slide[1] if slide is not None else None,
            slide_dy_mm=-slide[0] if slide is not None else None,
            dist_px=dist_px,
            dist_mm=dist_mm,
            servo_err_x_mm=servo_err[0] if servo_err is not None else None,
            servo_err_y_mm=servo_err[1] if servo_err is not None else None,
            frame_age_ms=1e3 * latency_s,
            ik_ms=1e3 * ik_s,
            motion_ms=1e3 * motion_s,
            settle_ms=1e3 * settle_s,
            rehomed=rehomed,
            # Slack model before this slide, and the sideways travel it
            # predicted, in cmd_dx_mm's screen-right sign.
            slack_u=slack["u"] if slack else None,
            slack_width_mm=slack["width_mm"] if slack else None,
            slack_gain=slack["gain"] if slack else None,
            predicted_dx_mm=-slack["predicted_left_mm"] if slack else None,
            # Count feedback: sensor millimetres the arm's mouse reported for
            # the whole move and for the main slide, the creep that finished
            # it (commanded, screen-right sign), and whether the slide stopped
            # early on the counts.
            count_dx_mm=counts["dx_mm"] if counts else None,
            count_dy_mm=counts["dy_mm"] if counts else None,
            count_slide_dx_mm=counts["slide_dx_mm"] if counts else None,
            count_slide_dy_mm=counts["slide_dy_mm"] if counts else None,
            creep_dx_mm=counts["creep_dx_mm"] if counts else None,
            creep_dy_mm=counts["creep_dy_mm"] if counts else None,
            creep_ms=counts["creep_ms"] if counts else None,
            early_stop=counts["early_stop"] if counts else None,
            count_scale_x=counts["scale_x"] if counts else None,
            count_lag_ms=counts["lag_ms"] if counts else None,
            count_stop_lag_ms=counts["stop_lag_ms"] if counts else None,
        )
        self.pipeline.log(
            f"{label} "
            f"px=({target.x - cursor.x:+.1f}, {target.y - cursor.y:+.1f}) "
            f"mm=({command.dx:+.2f}, {command.dy:+.2f})"
            f"  age={1e3 * latency_s:.0f}ms"
            + (f"  counted ({counts['dx_mm']:+.2f}, {counts['dy_mm']:+.2f})"
               f" (creep ({counts['creep_dx_mm']:+.2f}, {counts['creep_dy_mm']:+.2f}) in {counts['creep_ms']:.0f}ms"
               f"{', stopped early' if counts['early_stop'] else ''})" if counts else "")
            + ("  rehomed" if rehomed else "")
        )
        if self.pipeline.actuate and mouse is not None:
            self.stats.moves += 1
            self.stats.latency_s += latency_s
            self.stats.traj_s += mouse.last_traj_s
            self.stats.settle_s += mouse.last_settle_s

    def _observe(self, perception: PerceptionResult) -> None:
        """Tell the mouse controller how far its last slide moved the view sideways.

        Only a frame of the same target counts: the change in the sideways
        millimetres still needed is the travel the slide achieved.
        """
        pending, self._observe_from = self._observe_from, None
        mouse = self.pipeline.mouse
        observe = getattr(mouse, "observe_view_lateral", None) or getattr(mouse, "observe_lateral", None)
        if pending is None or observe is None or not self.pipeline.actuate:
            return
        index, before = pending
        after = _sideways_mm(perception)
        if index != self._target.index or before is None or after is None:
            return
        update = observe(-(before - after))  # screen right is mouse left negative
        if update and "width_mm" in update:
            self.pipeline.log(
                f"  slack {update['width_mm']:.2f} mm, gain {update['gain']:.3f} "
                f"(saw {-update['observed_left_mm']:+.2f}, expected {-update['predicted_left_mm']:+.2f} mm)"
            )
        elif update:
            self.pipeline.log(f"  counts scale {update['scale_x']:.3f} (screen/counts {update['ratio']:.3f})")

    def _plan(self, perception: PerceptionResult) -> MouseCommand | None:
        started = time.perf_counter()
        command = self.pipeline.plan_perception(perception)
        self._target.plan_s += time.perf_counter() - started
        return command

    def _verify_on_counts(self, perception: PerceptionResult, plan_snap: Snapshot) -> bool:
        """Click or correct from the counts after the first move. False hands the target to the screen.

        The target is still, so what is left to go is its offset in the plan
        frame minus the travel the mouse has reported since that frame was
        shown (capture time less the display latency). A click needs the
        rest inside ``verify_radius_ratio`` of the target radius, tighter
        than the screen's gate because nothing checks the counts' scale.
        After a click on the counts, the next target may come from the same
        frame (see ``_step_from_frame``).
        """
        mouse = self.pipeline.mouse
        cursor, target = perception.cursor, perception.selected
        assert cursor is not None and target is not None
        ref = mouse.count_reference(plan_snap.captured_at - mouse.count_verify_latency_s)
        want = pixel_delta_to_mouse_mm(target.x - cursor.x, target.y - cursor.y)
        clicked = self._finish_on_counts(want, ref, target.radius_px, cursor, plan_snap,
                                         offset_px=(target.x - cursor.x, target.y - cursor.y))
        if clicked:
            chain = self.pipeline.perception_config.get("frame_chain", 0)
            self._chain = {"perception": perception, "snap": plan_snap, "ref": ref,
                           "used": [target], "left": int(chain)}
        return clicked

    def _move_cost(self, dx_mm: float, dy_mm: float) -> float:
        """Expected milliseconds to reach a target this far away (screen mm)."""
        c = self.choice or {}
        cost = float(c.get("x_ms_per_mm", 11.3)) * abs(dx_mm) + float(c.get("y_ms_per_mm", 7.8)) * abs(dy_mm)
        if math.hypot(dx_mm, dy_mm) > getattr(self.pipeline.mouse, "count_verify_max_mm", math.inf):
            cost += float(c.get("far_ms", 150.0))
        return cost

    def _cheapest(self, options: list[tuple[Target, tuple[float, float]]]) -> tuple[Target, tuple[float, float]] | None:
        """The option (target, mm still to go) with the lowest expected time, looking one target ahead."""
        ahead = float((self.choice or {}).get("lookahead", 0.5))
        best = None
        for t, rest in options:
            cost = self._move_cost(*rest)
            following = [self._move_cost(r[0] - rest[0], r[1] - rest[1]) for u, r in options if u is not t]
            if following:
                cost += ahead * min(following)
            if best is None or cost < best[0]:
                best = (cost, t, rest)
        return None if best is None else (best[1], best[2])

    def _choose_target(self, perception: PerceptionResult) -> PerceptionResult:
        """Pick the next target by expected time instead of distance (``target_choice``)."""
        cursor = perception.cursor
        if self.choice is None or cursor is None or len(perception.targets) < 2:
            return perception
        options = [(t, pixel_delta_to_mouse_mm(t.x - cursor.x, t.y - cursor.y)) for t in perception.targets
                   if math.hypot(t.x - cursor.x, t.y - cursor.y) > t.radius_px]
        chosen = self._cheapest(options)
        if chosen is None or chosen[0] is perception.selected:
            return perception
        return PerceptionResult(targets=perception.targets, cursor=cursor, selected=chosen[0])

    def _step_from_frame(self) -> bool:
        """Go for another target from the last plan frame, steered by the counts.

        Gridshot keeps three targets up and they stay put, so the other two
        in the frame the last target was planned from are still there; their
        offsets now are their offsets then minus the counted travel since.
        This skips the post-click look and respawn wait. True when handled.
        """
        chain, self._chain = self._chain, None
        if chain is None or chain["left"] <= 0:
            return False
        mouse = self.pipeline.mouse
        perception, ref, plan_snap = chain["perception"], chain["ref"], chain["snap"]
        cursor = perception.cursor
        got = mouse.counted_view_mm(ref)
        px_per_mm = current_calibration().px_per_mm_x
        best = None
        options = []
        for t in perception.targets:
            if any(t is u for u in chain["used"]):
                continue
            want = pixel_delta_to_mouse_mm(t.x - cursor.x, t.y - cursor.y)
            rest = math.hypot(want[0] - got[0], want[1] - got[1])
            if rest * px_per_mm <= 1.5 * t.radius_px:
                continue  # under the crosshair now: the sphere just hit
            if math.hypot(*want) > getattr(mouse, "count_verify_max_mm", math.inf):
                # Far from the centre of the frame it was seen in: scale and
                # perspective errors there are too large to click on counts.
                # (Checking the remaining move instead let targets 33-40 mm
                # out of an old frame through.)
                continue
            options.append((t, (want[0] - got[0], want[1] - got[1]), want))
            if best is None or rest < best[0]:
                best = (rest, t, want)
        if best is None:
            return False
        _, target, want = best
        if self.choice is not None:
            chosen = self._cheapest([(t, r) for t, r, _ in options])
            target, want = next((t, w) for t, _, w in options if t is chosen[0])
        self._just_clicked = False
        self.stats.frame_chained += 1
        clicked = self._finish_on_counts(want, ref, target.radius_px, cursor, plan_snap,
                                         label="target (same frame)",
                                         offset_px=(target.x - cursor.x, target.y - cursor.y))
        if clicked:
            chain["used"].append(target)
            chain["left"] -= 1
            self._chain = chain
            return True
        # Off target after the corrections: hand it to the screen as usual.
        self._screen_corrections()
        return True

    def _finish_on_counts(
        self,
        want: tuple[float, float],
        ref: tuple[int, int],
        radius_px: float,
        cursor: CursorState,
        plan_snap: Snapshot,
        *,
        label: str | None = None,
        offset_px: tuple[float, float] = (0.0, 0.0),
    ) -> bool:
        """Move (if ``label``), then click or correct on the counts until the rest is inside the gate.

        ``offset_px`` is where the target sat in the plan frame. Off centre a
        sphere looks bigger than it will under the crosshair (by up to
        1/cos^2 of its angle), so the radius is scaled back for the gate.
        """
        mouse = self.pipeline.mouse
        cal = current_calibration()
        angle = math.atan(math.hypot(*offset_px) / cal.focal_px) if cal.focal_px else 0.0
        centred_radius_px = radius_px * math.cos(angle) ** 2
        gate_mm = mouse.count_verify_radius_ratio * centred_radius_px / cal.px_per_mm_x
        if math.hypot(*want) > getattr(mouse, "count_verify_max_mm", math.inf):
            return False  # a long move: small scale errors add up, so check on screen
        moves = self.max_corrections + (1 if label else 0)
        wait_quiet = getattr(mouse, "wait_counts_quiet", None)
        for attempt in range(moves + 1):
            if wait_quiet is not None and (attempt > 0 or not label):
                # Decide only once the mouse is still: a correction planned
                # while it is still coasting overshoots (20261218_015306:
                # 2.77 moves per target when corrections skipped this wait).
                wait_quiet()
            got = mouse.counted_view_mm(ref)
            rest = (want[0] - got[0], want[1] - got[1])
            if attempt == 0 and label is None and math.hypot(*want) > 3.0 and math.hypot(*got) < 0.2 * math.hypot(*want):
                self.pipeline.log("  counts barely moved: checking on screen")
                return False
            clickable = math.hypot(*rest) <= gate_mm and not (attempt == 0 and label)
            rest_px = (rest[0] * cal.px_per_mm_x, rest[1] * cal.px_per_mm_y)
            if clickable:
                self.stats.count_clicks += 1
                self._click("counted on target", plan_snap, final_px=rest_px)
                return True
            if attempt >= moves:
                self.pipeline.log("  counts still off target: checking on screen")
                return False
            # A frame as the counts see it, for the move log.
            seen = Target(cursor.x + rest_px[0], cursor.y + rest_px[1], radius_px=radius_px)
            self._move(
                MouseCommand(dx=rest[0], dy=rest[1]),
                PerceptionResult(targets=[seen], cursor=cursor, selected=seen),
                plan_snap,
                label=label if (attempt == 0 and label) else "  count-correct",
                observe=False,
            )
        return False

    def _click(self, reason: str, snap: Snapshot, *, final_px: tuple[float, float] | None = None) -> None:
        click_started = time.perf_counter()
        self.pipeline.execute(
            MouseCommand(dx=0.0, dy=0.0, click=True),
            on_pressed=self._on_pressed,
        )
        now = time.perf_counter()
        self._target.click_s += now - click_started
        self.stats.record_click(now)
        if reason == "center on target":
            self.stats.center_clicks += 1
        self._finish_target("hit", reason=reason, snap=snap, final_px=final_px)
        self.pipeline.log(f"click ({reason})")

    def _finish_target(
        self, outcome: str, *, reason: str = "", snap: Snapshot,
        final_px: tuple[float, float] | None = None,
    ) -> None:
        """Report the finished target's time budget and start timing the next.

        ``snap`` is the frame the click (or abort) was decided on. Its offset
        is what the last move left over. A quick on-target click acts before
        that frame's full detection, so the detection is looked up here,
        after the click, when it has normally finished; if it was skipped the
        final offset is left blank.
        """
        rec = self._target
        now = time.perf_counter()
        cycle_s = now - rec.started_at
        accounted = rec.wait_s + rec.plan_s + rec.motion_s + rec.settle_s + rec.click_s
        final_dx = final_dy = None
        if final_px is not None:
            # Clicked on the counts: the residual is what they left, in pixels.
            final_dx, final_dy = final_px
            self._observe_from = None
        else:
            final = snap.perception or self.pipeline.shared.detection_for(snap.seq)
            if final is not None:
                self._observe(final)
            if final is not None and final.cursor is not None and final.selected is not None:
                final_dx = final.selected.x - final.cursor.x
                final_dy = final.selected.y - final.cursor.y
        self.pipeline.emit_bench_event(
            "target",
            target_id=rec.index,
            outcome=outcome,
            # Press time of a click (perf_counter clock), for the miss check.
            press_pc=self.pipeline.shared.last_click_at if outcome == "hit" else None,
            reason=reason,
            final_seq=snap.seq,
            final_dx_px=final_dx,
            final_dy_px=final_dy,
            cycle_ms=1e3 * cycle_s,
            wait_ms=1e3 * rec.wait_s,
            plan_ms=1e3 * rec.plan_s,
            motion_ms=1e3 * rec.motion_s,
            settle_ms=1e3 * rec.settle_s,
            click_ms=1e3 * rec.click_s,
            other_ms=1e3 * max(0.0, cycle_s - accounted),
            moves=rec.moves,
            corrections=max(0, rec.moves - 1),
            rehomes=rec.rehomes,
            first_move_px=rec.first_move_px,
            first_move_mm=rec.first_move_mm,
            first_residual_px=rec.first_residual_px,
            target_radius_px=rec.target_radius_px,
            reaction_ms=1e3 * rec.reaction_s,
        )
        self._target = _TargetTimer(started_at=now, index=rec.index + 1)

    def _on_pressed(self) -> None:
        shared = self.pipeline.shared
        now = time.perf_counter()
        shared.last_click_at = now
        shared.motion_done_at = now
        self._just_clicked = True
        self._respawn_expect = self._target_count
        shared.kick.set()


@dataclass(slots=True)
class _TargetTimer:
    """Where the control thread's time went since the previous target ended.

    Phases are exclusive, so they sum (with ``other``) to the cycle time.
    ``first_residual_px`` is the offset still left after the first move, or
    -1 when no correction was needed.
    """

    started_at: float = dataclasses.field(default_factory=time.perf_counter)
    # Counts targets in the run; ties a target's moves to its target row.
    index: int = 0
    wait_s: float = 0.0
    plan_s: float = 0.0
    motion_s: float = 0.0
    settle_s: float = 0.0
    click_s: float = 0.0
    moves: int = 0
    rehomes: int = 0
    first_move_px: float = 0.0
    first_move_mm: float = 0.0
    first_residual_px: float = -1.0
    target_radius_px: float = 0.0
    reaction_s: float = 0.0


def _sideways_mm(perception: PerceptionResult) -> float | None:
    """Screen-right mouse millimetres from the crosshair to the selected target."""
    if perception.cursor is None or perception.selected is None:
        return None
    dx_mm, _ = pixel_delta_to_mouse_mm(
        perception.selected.x - perception.cursor.x,
        perception.selected.y - perception.cursor.y,
    )
    return dx_mm


def _offsets_agree(
    a: PerceptionResult | None,
    b: PerceptionResult | None,
    tol_px: float,
) -> bool:
    """True when both frames put the selected target at the same cursor offset.

    A missing cursor or target counts as agreement so the caller acts on it.
    """
    if a is None or b is None:
        return True
    if a.cursor is None or a.selected is None or b.cursor is None or b.selected is None:
        return True
    adx = a.selected.x - a.cursor.x
    ady = a.selected.y - a.cursor.y
    bdx = b.selected.x - b.cursor.x
    bdy = b.selected.y - b.cursor.y
    return math.hypot(adx - bdx, ady - bdy) <= tol_px


def _without_center_targets(perception: PerceptionResult) -> PerceptionResult:
    cursor = perception.cursor
    if cursor is None:
        return perception
    targets = [
        target
        for target in perception.targets
        if math.hypot(target.x - cursor.x, target.y - cursor.y) > target.radius_px
    ]
    return PerceptionResult(
        targets=targets,
        cursor=cursor,
        selected=select_nearest_target(targets, cursor),
    )
