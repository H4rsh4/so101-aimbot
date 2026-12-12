"""Live window and video of a simulated run.

Left: what the robot sees (the delayed screen) with its detections, the
target it chose, the centre check box and a flash on every click. Top right:
the mouse pad from above, with the mouse turning with the base and its path
(orange where it was lifted off the pad). Bottom right: the arm from the side,
and a zoomed gauge of the mouse's height against the lift-off line.

Drawing runs on the main thread and competes with the pipeline threads, so a
run with the viewer is slightly slower than one without; leave it off for
timing comparisons.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pinocchio as pin
from numpy.typing import NDArray

from so101_aimbot.pipeline import Pipeline, Snapshot
from so101_aimbot.planning.kinematics import So101Kinematics
from so101_aimbot.sim.world import SimWorld

GAME_W, GAME_H = 960, 540
SIDE_W = 480
PAD_H = 300
ARM_H = GAME_H - PAD_H
CANVAS = (GAME_H, GAME_W + SIDE_W)

BG = (24, 20, 18)
PANEL = (38, 32, 28)
GRID = (60, 52, 46)
TEXT = (235, 235, 235)
DIM = (150, 150, 150)
YELLOW = (0, 215, 255)
CYAN = (255, 200, 80)
GREEN = (90, 220, 90)
RED = (70, 70, 235)
ORANGE = (40, 150, 255)
ARM = (200, 200, 200)

MOUSE_LENGTH_MM = 62.0
MOUSE_WIDTH_MM = 36.0
TRAIL_S = 2.0
FLASH_S = 0.3


def _text(img: NDArray[np.uint8], text: str, org: tuple[int, int], color=TEXT, scale=0.5, thick=1) -> None:
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


class SimViewer:
    """Composes viewer frames; shows them in a window and/or writes a video."""

    def __init__(
        self,
        world: SimWorld,
        pipeline: Pipeline,
        robot_config: dict[str, Any],
        *,
        show: bool = False,
        video_path: Path | None = None,
        fps: float = 30.0,
        window: str = "SO-101 simulator",
    ) -> None:
        self.world = world
        self.pipeline = pipeline
        self.show = show
        self.fps = fps
        self.window = window
        self.started_at = time.perf_counter()
        self._next_at = self.started_at
        self.quit_requested = False
        # The viewer's own kinematics: Pinocchio data is not thread-safe.
        self.kin = So101Kinematics(
            robot_config.get("urdf_path", "assets/so101/so101_new_calib.urdf"),
            [float(v) for v in robot_config["home_arm_deg"]],
            target_frame=str(robot_config.get("target_frame", "gripper_frame_link")),
        )
        self.home_xy = self.kin.home_pose.position_mm[:2].copy()
        self.pan_xy = self.kin.pan_axis_xy_mm.copy()
        self.home_pan_deg = float(robot_config["home_arm_deg"][0])
        self.pad_radius_mm = float(robot_config.get("max_radius_mm", 120.0))
        self.contact_z = float(self.kin.home_pose.position_mm[2])
        self.perception_config = pipeline.perception_config
        self._writer: cv2.VideoWriter | None = None
        self.video_path = video_path
        if video_path is not None:
            size = (CANVAS[1], CANVAS[0])
            for codec in ("avc1", "mp4v"):
                writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*codec), fps, size)
                if writer.isOpened():
                    self._writer = writer
                    break
            if self._writer is None:
                raise RuntimeError(f"Could not open a video writer for {video_path}")

    # ------------------------------------------------------------------ loop

    def tick(self) -> None:
        """Draw if a frame is due; write every due video slot to keep real time."""
        now = time.perf_counter()
        if now < self._next_at:
            if self.show and (cv2.waitKey(1) & 0xFF) == ord("q"):
                self.quit_requested = True
            return
        image = self.compose()
        while self._next_at <= now:
            if self._writer is not None:
                self._writer.write(image)
            self._next_at += 1.0 / self.fps
        if self.show:
            cv2.imshow(self.window, image)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                self.quit_requested = True

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if self.show:
            cv2.destroyWindow(self.window)

    # ------------------------------------------------------------------ drawing

    def compose(self) -> NDArray[np.uint8]:
        state = self.world.snapshot()
        canvas = np.empty((*CANVAS, 3), dtype=np.uint8)
        canvas[:] = BG
        canvas[:, :GAME_W] = self._game_panel(self.pipeline.latest(), state)
        canvas[:PAD_H, GAME_W:] = self._pad_panel(state)
        canvas[PAD_H:, GAME_W:] = self._arm_panel(state)
        cv2.line(canvas, (GAME_W, 0), (GAME_W, GAME_H), GRID, 1)
        cv2.line(canvas, (GAME_W, PAD_H), (GAME_W + SIDE_W, PAD_H), GRID, 1)
        return canvas

    def _game_panel(self, snap: Snapshot | None, state: dict[str, Any]) -> NDArray[np.uint8]:
        if snap is None:
            panel = np.full((GAME_H, GAME_W, 3), BG, dtype=np.uint8)
            _text(panel, "waiting for the first frame", (20, 40))
            return panel
        h, w = snap.frame.shape[:2]
        s = min(GAME_W / w, GAME_H / h)
        panel = np.full((GAME_H, GAME_W, 3), BG, dtype=np.uint8)
        scaled = cv2.resize(snap.frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        panel[: scaled.shape[0], : scaled.shape[1]] = scaled
        cfg = self.perception_config
        cx, cy = w * s / 2.0, h * s / 2.0
        perception = snap.perception
        if perception is not None:
            for t in perception.targets:
                cv2.circle(panel, (int(t.x * s), int(t.y * s)), max(2, int(t.radius_px * s)), CYAN, 1, cv2.LINE_AA)
            if perception.selected is not None:
                sel = perception.selected
                tip = (int(sel.x * s), int(sel.y * s))
                cv2.circle(panel, tip, max(2, int(sel.radius_px * s)), YELLOW, 2, cv2.LINE_AA)
                gate = float(cfg.get("click_radius_ratio", 0.8)) * sel.radius_px * s
                cv2.circle(panel, tip, max(1, int(gate)), YELLOW, 1, cv2.LINE_AA)
                cv2.arrowedLine(panel, (int(cx), int(cy)), tip, YELLOW, 1, cv2.LINE_AA, tipLength=0.04)
        half = float(cfg.get("center_check_half_px", 16)) * h / float(cfg.get("reference_height", 1080)) * s
        box_color = GREEN if snap.on_target else RED
        cv2.rectangle(panel, (int(cx - half), int(cy - half)), (int(cx + half), int(cy + half)), box_color, 1)

        real_game = self.world.mouse is not None
        # The real game judges its own hits, so only the presses are known.
        flashes = [(t, None) for t in state["presses"]] if real_game else state["clicks"]
        for t_click, hit in flashes:
            age = state["t"] - t_click
            if 0.0 <= age < FLASH_S:
                color = TEXT if hit is None else (GREEN if hit else RED)
                label = "CLICK" if hit is None else ("HIT" if hit else "MISS")
                radius = int(14 + 60 * age / FLASH_S)
                cv2.circle(panel, (int(cx), int(cy)), radius, color, 2, cv2.LINE_AA)
                _text(panel, label, (int(cx) + 18, int(cy) - 18), color, 0.6, 2)

        elapsed = state["t"] - self.started_at
        if real_game:
            _text(panel, "SIMULATED ARM", (12, 24), ORANGE, 0.55, 2)
            _text(panel, f"t {elapsed:5.1f} s   clicks {self.world.mouse.clicks}   (real AimCrane; score on the page)",
                  (170, 24))
        else:
            rate = 60.0 * state["hits"] / elapsed if elapsed > 1.0 else 0.0
            _text(panel, "SIMULATED", (12, 24), ORANGE, 0.55, 2)
            _text(panel, f"t {elapsed:5.1f} s   hits {state['hits']}   misses {state['misses']}   {rate:.0f} hits/min",
                  (120, 24))
        status, color = self._status(state)
        _text(panel, status, (12, 50), color, 0.5)
        source = (
            "robot's view: real AimCrane canvas capture" if real_game
            else f"robot's view (screen {1e3 * self.world.cfg.display_latency_s:.0f} ms behind)"
        )
        _text(panel, source, (12, GAME_H - 12), DIM, 0.45)
        return panel

    def _status(self, state: dict[str, Any]) -> tuple[str, tuple[int, int, int]]:
        cfg = self.world.cfg
        arm_error = np.abs(state["goal"][:4] - state["pos"][:4])
        if state["goal"][5] < state["pos"][5] - cfg.gripper_deadband or state["button_down"]:
            return "clicking", GREEN
        if np.any(arm_error > cfg.servo_deadband_deg):
            return "arm moving", YELLOW
        return "looking (waiting for a fresh frame)", DIM

    def _pad_panel(self, state: dict[str, Any]) -> NDArray[np.uint8]:
        panel = np.full((PAD_H, SIDE_W, 3), PANEL, dtype=np.uint8)
        scale = (PAD_H - 50) / (2.0 * self.pad_radius_mm + 20.0)
        ox, oy = SIDE_W / 2.0, PAD_H / 2.0 + 8

        def to_px(xy: np.ndarray) -> tuple[int, int]:
            # Pad +x (mouse forward at home) points up; pad +y (left) points left.
            d = np.asarray(xy, dtype=float) - self.home_xy
            return int(round(ox - d[1] * scale)), int(round(oy - d[0] * scale))

        cv2.circle(panel, to_px(self.home_xy), int(self.pad_radius_mm * scale), GRID, 1, cv2.LINE_AA)
        hx, hy = to_px(self.home_xy)
        cv2.drawMarker(panel, (hx, hy), GRID, cv2.MARKER_CROSS, 10, 1)

        trail = [p for p in state["trail"] if state["t"] - p[0] <= TRAIL_S]
        for a, b in zip(trail, trail[1:]):
            color = ORANGE if (a[4] or b[4]) else GREEN
            cv2.line(panel, to_px(np.array(a[1:3])), to_px(np.array(b[1:3])), color, 2, cv2.LINE_AA)

        pos = state["pos"]
        tcp = self.kin.forward(pos[:4]).position_mm
        heading = math.radians(pos[0] - self.home_pan_deg) * self.kin.pan_axis_sign
        fwd = np.array([math.cos(heading), math.sin(heading)])
        left = np.array([-fwd[1], fwd[0]])
        corners = [
            tcp[:2] + fwd * sx * MOUSE_LENGTH_MM / 2 + left * sy * MOUSE_WIDTH_MM / 2
            for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))
        ]
        lifted = tcp[2] - self.contact_z > (self.world.cfg.lift_off_mm or math.inf)
        body_color = ORANGE if lifted else TEXT
        cv2.polylines(panel, [np.array([to_px(c) for c in corners], dtype=np.int32)], True, body_color, 1, cv2.LINE_AA)
        cv2.line(panel, to_px(tcp[:2]), to_px(tcp[:2] + fwd * MOUSE_LENGTH_MM / 2), body_color, 1, cv2.LINE_AA)
        towards_base = self.pan_xy - tcp[:2]
        towards_base = towards_base / np.linalg.norm(towards_base)
        cv2.line(panel, to_px(tcp[:2]), to_px(tcp[:2] + towards_base * 400.0), ARM, 3, cv2.LINE_AA)
        cv2.circle(panel, to_px(tcp[:2]), 4, YELLOW, -1, cv2.LINE_AA)

        _text(panel, "mouse pad, top view", (10, 20), TEXT, 0.5)
        _text(panel, "path: green on pad, orange lifted", (10, PAD_H - 10), DIM, 0.42)
        _text(panel, "base", (to_px(tcp[:2] + towards_base * 150.0)[0] + 6, PAD_H - 26), DIM, 0.42)
        return panel

    def _arm_panel(self, state: dict[str, Any]) -> NDArray[np.uint8]:
        panel = np.full((ARM_H, SIDE_W, 3), PANEL, dtype=np.uint8)
        pos = state["pos"]
        q = self.kin._configuration(pos[:4])
        pin.framesForwardKinematics(self.kin.model, self.kin.data, q)
        points = [self.kin.data.oMi[j].translation * 1000.0 for j in range(1, self.kin.model.njoints)]
        tcp = self.kin.forward(pos[:4]).position_mm
        points.append(tcp)
        radial = tcp[:2] - self.pan_xy
        radial = radial / np.linalg.norm(radial)

        def rz(p: np.ndarray) -> tuple[float, float]:
            return float((p[:2] - self.pan_xy) @ radial), float(p[2])

        gauge_w = 110
        area_w = SIDE_W - gauge_w
        scale = 0.95
        base_x, ground_y = 40, ARM_H - 30

        def to_px(r: float, z: float) -> tuple[int, int]:
            return int(round(base_x + r * scale * (area_w - 60) / 330.0)), int(
                round(ground_y - (z - self.contact_z) * scale * (area_w - 60) / 330.0)
            )

        cv2.line(panel, (10, to_px(0, self.contact_z)[1]), (area_w - 10, to_px(0, self.contact_z)[1]), GRID, 2)
        pan_r, pan_z = rz(np.array([*self.pan_xy, points[0][2]]))
        cv2.rectangle(panel, (to_px(pan_r, 0)[0] - 10, to_px(0, pan_z)[1]),
                      (to_px(pan_r, 0)[0] + 10, to_px(0, self.contact_z)[1]), ARM, -1)
        pixels = [to_px(*rz(p)) for p in points]
        for a, b in zip(pixels, pixels[1:]):
            cv2.line(panel, a, b, ARM, 4, cv2.LINE_AA)
        for p in pixels[:-1]:
            cv2.circle(panel, p, 5, YELLOW, -1, cv2.LINE_AA)
        grip_color = GREEN if state["button_down"] else TEXT
        cv2.circle(panel, pixels[-1], 6, grip_color, -1, cv2.LINE_AA)
        _text(panel, "arm, side view", (10, 20), TEXT, 0.5)
        if state["button_down"]:
            _text(panel, "button down", (pixels[-1][0] - 40, pixels[-1][1] + 22), GREEN, 0.45)

        # Mouse height gauge: -3 mm (pressed in) to +4 mm.
        lo, hi = -3.0, 4.0
        gx0, gx1 = area_w + 40, area_w + 60
        gy0, gy1 = 34, ARM_H - 20

        def gy(height: float) -> int:
            return int(round(gy1 - (height - lo) / (hi - lo) * (gy1 - gy0)))

        cv2.rectangle(panel, (gx0, gy0), (gx1, gy1), GRID, 1)
        cv2.line(panel, (gx0 - 6, gy(0.0)), (gx1 + 6, gy(0.0)), DIM, 1)
        lift_off = self.world.cfg.lift_off_mm
        if lift_off is not None:
            cv2.line(panel, (gx0 - 6, gy(lift_off)), (gx1 + 6, gy(lift_off)), RED, 1)
            _text(panel, "lift-off", (gx0 - 34, gy(lift_off) - 5), RED, 0.38)
        height = float(tcp[2] - self.contact_z)
        lifted = lift_off is not None and height > lift_off
        marker = gy(float(np.clip(height, lo, hi)))
        cv2.rectangle(panel, (gx0 + 2, marker - 2), (gx1 - 2, marker + 2), ORANGE if lifted else GREEN, -1)
        _text(panel, "pad", (gx1 + 8, gy(0.0) + 4), DIM, 0.38)
        _text(panel, "mouse height", (area_w + 8, 20), TEXT, 0.45)
        _text(panel, f"{height:+.2f} mm", (gx0 - 16, gy1 + 14), ORANGE if lifted else TEXT, 0.42)
        return panel
