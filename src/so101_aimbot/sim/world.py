"""Simulated SO-101, mouse and Gridshot, stepped in wall-clock time.

The real pipeline, planner, ``MouseController`` and ``ArmController`` run
unchanged against this world through ``SimRobot`` (in place of LeRobot's
SO101Follower) and ``SimDisplay`` (in place of screen capture). What is
modelled here, and nothing else:

* Servos: each joint chases its goal with a first-order lag, a speed limit
  and a deadband (the servo stops when it is within the deadband, so it can
  settle slightly short). Serial reads and writes take fixed times.
* Mouse sensor: the gripper point's motion over the pad, taken from forward
  kinematics of the simulated joints and expressed in the mouse's own frame,
  which turns with the base. Motion while the mouse is lifted more than
  ``lift_off_mm`` above the pad is not counted.
* Game: a camera that yaws and pitches by mouse counts, targets on a grid on a
  flat wall, a crosshair at the screen centre, and hits judged on the true
  view at the moment the gripper presses the button.
* Display: frames show the world as it was ``display_latency_s`` ago, and a
  grab takes ``capture_s``.

Defaults are set from the first version's logged runs where those measured something
(capture time, target size and move lengths) and are marked as assumptions
otherwise. The point is to exercise the real code and compare strategies, not
to predict the arm's numbers.
"""

from __future__ import annotations

import bisect
import math
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from so101_aimbot.control.arm import ALL_JOINT_NAMES
from so101_aimbot.planning.calibrate import focal_px_from_fov, load_mouse_calibration
from so101_aimbot.planning.kinematics import So101Kinematics


@dataclass(slots=True)
class SimConfig:
    # Screen and game. The crosshair is at the frame centre; the focal length
    # comes from hfov_deg and game_width_px, as in configs/mouse.yaml.
    width: int = 1920
    height: int = 1080
    hfov_deg: float = 80.0
    game_width_px: float = 1588.0
    grid_cols: int = 3
    grid_rows: int = 3
    # Grid spacing and target radius at the screen centre. Horizontal step is
    # 1.7x vertical, measured on real Gridshot frames (192 vs 113 px). The
    # absolute size matches the first version's logged runs: radius ~44 px and
    # first-move clusters near 125 px (one row) and 210-260 px.
    grid_step_x_px: float = 213.0
    grid_step_y_px: float = 125.0
    target_radius_px: float = 44.0
    n_targets: int = 3
    # A hit target vanishes at once; its replacement shows up this much later.
    # Set so the time from click to next move lands near the logs (96 ms).
    respawn_delay_s: float = 0.045
    # Mouse. None takes the gain from configs/mouse.yaml (perfect calibration);
    # the scales then inject a calibration error.
    true_px_per_inch_x: float | None = None
    true_px_per_inch_y: float | None = None
    gain_scale_x: float = 1.0
    gain_scale_y: float = 1.0
    # Assumed: typical gaming-mouse lift-off distance. None tracks at any height.
    lift_off_mm: float | None = 2.0
    # Sideways lost motion on the pad, as a play operator: a reversal must take
    # up lateral_slack_mm of tangential motion before the sensor moves, then
    # it reports lateral_slack_gain times the rest. 0 and 1 give a rigid arm.
    # The real rig measured about 6.75 mm on 2026-12-18 (20261218_001924).
    lateral_slack_mm: float = 0.0
    lateral_slack_gain: float = 1.0
    # Display. capture_s is the logged mss grab time; latency is assumed.
    display_latency_s: float = 0.025
    capture_s: float = 0.021
    # Servos (assumed). With these, first-move streaming (211 ms) and click
    # (55 ms) match the logs; settle comes out ~32 ms per move against ~46 ms
    # on the arm, which this first-order model does not reproduce.
    servo_tau_s: float = 0.02
    servo_max_speed_deg_s: float = 300.0
    servo_deadband_deg: float = 0.088
    gripper_tau_s: float = 0.18
    gripper_deadband: float = 0.02
    bus_read_s: float = 0.003
    bus_write_s: float = 0.001
    # The gripper presses the mouse button below this position (0-100 scale)
    # and releases it above the second value.
    button_press_below: float = 2.6
    button_release_above: float = 2.7
    step_s: float = 0.001
    seed: int = 0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class GameStats:
    hits: int = 0
    misses: int = 0
    clicks: list[tuple[float, bool]] = field(default_factory=list)

    @property
    def accuracy(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


class GridshotGame:
    """Targets on a wall grid, viewed by a yaw/pitch camera at the origin.

    Camera axes: x right, y down, z forward. Yaw turns about the world
    vertical, then pitch about the camera's x axis (down is positive), as in
    a first-person game; this is the model ``center_equivalent_px`` inverts.
    """

    def __init__(self, cfg: SimConfig, rng: np.random.Generator) -> None:
        self.cfg = cfg
        self.rng = rng
        self.focal_px = focal_px_from_fov(cfg.hfov_deg, cfg.game_width_px)
        self.yaw = 0.0
        self.pitch = 0.0
        cols = np.arange(cfg.grid_cols) - (cfg.grid_cols - 1) / 2.0
        rows = np.arange(cfg.grid_rows) - (cfg.grid_rows - 1) / 2.0
        # Wall at distance focal_px, so grid steps are screen pixels at the centre.
        self.cells = [
            np.array([c * cfg.grid_step_x_px, r * cfg.grid_step_y_px, self.focal_px])
            for r in rows
            for c in cols
        ]
        self.active: list[int] = []
        self.pending: list[tuple[float, int]] = []
        self.stats = GameStats()
        start = int(len(self.cells) // 2)  # do not start under the crosshair
        free = [i for i in range(len(self.cells)) if i != start]
        self.active = [int(i) for i in rng.choice(free, size=cfg.n_targets, replace=False)]

    def _rotation(self, yaw: float, pitch: float) -> np.ndarray:
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
        # Positive pitch turns the forward axis toward +y (down).
        rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, sp], [0.0, -sp, cp]])
        return ry @ rx  # camera-to-world

    def turn(self, yaw_delta: float, pitch_delta: float) -> None:
        self.yaw += yaw_delta
        self.pitch = float(np.clip(self.pitch + pitch_delta, -1.4, 1.4))

    def project(
        self, yaw: float, pitch: float, cells: list[int]
    ) -> list[tuple[float, float, float]]:
        """Screen (x, y, radius) of the given cells for this view."""
        world_to_cam = self._rotation(yaw, pitch).T
        cx, cy = self.cfg.width / 2.0, self.cfg.height / 2.0
        out = []
        for i in cells:
            wall = self.cells[i]
            v = world_to_cam @ _unit(wall)
            if v[2] <= 1e-3:
                continue
            dist = float(np.linalg.norm(wall))
            radius = self.cfg.target_radius_px * self.focal_px / (dist * v[2])
            out.append((cx + self.focal_px * v[0] / v[2], cy + self.focal_px * v[1] / v[2], radius))
        return out

    def click(self, now: float) -> bool:
        """Fire at the crosshair: a hit removes the target and spawns another."""
        forward = self._rotation(self.yaw, self.pitch) @ np.array([0.0, 0.0, 1.0])
        hit_cell = None
        for i in self.active:
            wall = self.cells[i]
            angle = math.acos(float(np.clip(forward @ _unit(wall), -1.0, 1.0)))
            if angle <= math.atan2(self.cfg.target_radius_px, float(np.linalg.norm(wall))):
                hit_cell = i
                break
        if hit_cell is None:
            self.stats.misses += 1
            self.stats.clicks.append((now, False))
            return False
        self.active.remove(hit_cell)
        taken = set(self.active) | {cell for _, cell in self.pending} | {hit_cell}
        free = [i for i in range(len(self.cells)) if i not in taken]
        self.pending.append((now + self.cfg.respawn_delay_s, int(self.rng.choice(free))))
        self.stats.hits += 1
        self.stats.clicks.append((now, True))
        return True

    def spawn_due(self, now: float) -> bool:
        """Show replacements whose delay has passed; True if any appeared."""
        due = [item for item in self.pending if item[0] <= now]
        if not due:
            return False
        for item in due:
            self.pending.remove(item)
            self.active.append(item[1])
        return True


class SimWorld:
    """Servo, mouse-sensor and game state, advanced lazily to wall-clock time."""

    HISTORY_S = 1.0

    def __init__(
        self,
        cfg: SimConfig,
        robot_config: dict[str, Any],
        *,
        mouse: Any | None = None,
    ) -> None:
        """With ``mouse`` (a ``VirtualMouse``) the simulated mouse's motion and
        button go to the real game as OS input instead of the built-in game.
        """
        self.cfg = cfg
        self.mouse = mouse
        self.lock = threading.RLock()
        self.rng = np.random.default_rng(cfg.seed)
        home = [float(v) for v in robot_config["home_arm_deg"]]
        self.kin = So101Kinematics(
            robot_config.get("urdf_path", "assets/so101/so101_new_calib.urdf"),
            home,
            target_frame=str(robot_config.get("target_frame", "gripper_frame_link")),
        )
        grip = dict(robot_config.get("gripper", {}) or {})
        gripper_open = float(grip.get("open", 3.0))
        self.pos = np.array([*home, gripper_open], dtype=float)
        self.goal = self.pos.copy()
        self.home_pan_deg = home[0]
        self.contact_z_mm = float(self.kin.home_pose.position_mm[2])
        self._tcp = self.kin.forward(self.pos[:4]).position_mm
        self.button_down = False
        self.presses: list[float] = []
        self.lifted_steps = 0
        self.tracked_mm = 0.0
        # Position within the sideways slack, mm (see SimConfig.lateral_slack_mm).
        self.slack_mm = 0.0
        # Recent gripper-point positions for the viewer: (t, x, y, z, lifted).
        self.trail: deque[tuple[float, float, float, float, bool]] = deque(maxlen=4000)

        mouse = load_mouse_calibration()
        px_mm_x = (
            cfg.true_px_per_inch_x / 25.4 if cfg.true_px_per_inch_x else mouse.px_per_mm_x
        )
        px_mm_y = (
            cfg.true_px_per_inch_y / 25.4 if cfg.true_px_per_inch_y else mouse.px_per_mm_y
        )
        self.px_per_mm = (px_mm_x * cfg.gain_scale_x, px_mm_y * cfg.gain_scale_y)

        self.game = GridshotGame(cfg, self.rng)
        self.t = time.perf_counter()
        self._history: list[tuple[float, float, float, tuple[int, ...]]] = []
        self._record()

    # ------------------------------------------------------------------ time

    def advance(self, now: float | None = None) -> None:
        """Step servos, sensor and game up to ``now``."""
        now = time.perf_counter() if now is None else now
        with self.lock:
            while self.t < now:
                dt = min(self.cfg.step_s, now - self.t)
                self.t += dt
                self._step(dt)
                if self.game.pending and self.game.spawn_due(self.t):
                    self._record()

    def _step(self, dt: float) -> None:
        cfg = self.cfg
        err = self.goal - self.pos
        tau = np.full(6, cfg.servo_tau_s)
        tau[5] = cfg.gripper_tau_s
        band = np.full(6, cfg.servo_deadband_deg)
        band[5] = cfg.gripper_deadband
        speed = np.clip(err / tau, -cfg.servo_max_speed_deg_s, cfg.servo_max_speed_deg_s)
        speed[np.abs(err) <= band] = 0.0
        if not speed.any():
            return
        step = speed * dt
        # Never step past the goal.
        step = np.where(np.abs(step) > np.abs(err), err, step)
        before_pan = self.pos[0]
        self.pos += step

        if step[:4].any():
            tcp = self.kin.forward(self.pos[:4]).position_mm
            moved = tcp[:2] - self._tcp[:2]
            self._tcp = tcp
            lifted = cfg.lift_off_mm is not None and tcp[2] - self.contact_z_mm > cfg.lift_off_mm
            self.trail.append((self.t, float(tcp[0]), float(tcp[1]), float(tcp[2]), bool(lifted)))
            if lifted:
                self.lifted_steps += 1
            else:
                # The mouse's forward axis is pad +x at home and turns with the
                # base, so its heading is the pan change since home.
                pan_mid = 0.5 * (before_pan + self.pos[0]) - self.home_pan_deg
                heading = math.radians(pan_mid) * self.kin.pan_axis_sign
                forward = moved[0] * math.cos(heading) + moved[1] * math.sin(heading)
                left = -moved[0] * math.sin(heading) + moved[1] * math.cos(heading)
                if cfg.lateral_slack_mm > 0 or cfg.lateral_slack_gain != 1.0:
                    half = 0.5 * cfg.lateral_slack_mm
                    slack = min(max(self.slack_mm + left, -half), half)
                    left = cfg.lateral_slack_gain * (left + self.slack_mm - slack)
                    self.slack_mm = slack
                self.tracked_mm += math.hypot(forward, left)
                # Mouse right (left < 0) turns the view right; pulling the
                # mouse back (forward < 0) pitches the view down.
                if self.mouse is not None:
                    self.mouse.travel(-left * cfg.gain_scale_x, -forward * cfg.gain_scale_y)
                else:
                    f = self.game.focal_px
                    self.game.turn(-left * self.px_per_mm[0] / f, -forward * self.px_per_mm[1] / f)

        if step[5]:
            grip = self.pos[5]
            if not self.button_down and grip < cfg.button_press_below:
                self.button_down = True
                self.presses.append(self.t)
                del self.presses[:-10]
                if self.mouse is not None:
                    self.mouse.button(True)
                else:
                    self.game.click(self.t)
            elif self.button_down and grip > cfg.button_release_above:
                self.button_down = False
                if self.mouse is not None:
                    self.mouse.button(False)
        self._record()

    def _record(self) -> None:
        entry = (self.t, self.game.yaw, self.game.pitch, tuple(self.game.active))
        if self._history and self._history[-1][1:] == entry[1:]:
            return
        self._history.append(entry)
        cutoff = self.t - self.HISTORY_S
        if self._history[0][0] < cutoff and len(self._history) > 2:
            keep = bisect.bisect_left(self._history, (cutoff,))
            del self._history[: max(0, keep - 1)]

    # ------------------------------------------------------------------ views

    def seen_at(self, when: float) -> list[tuple[float, float, float]]:
        """Screen targets as the display showed them at time ``when``."""
        with self.lock:
            index = bisect.bisect_right(self._history, (when, math.inf)) - 1
            _, yaw, pitch, active = self._history[max(index, 0)]
            return self.game.project(yaw, pitch, list(active))

    def snapshot(self) -> dict[str, Any]:
        """Copy of the state the viewer draws, taken under the lock."""
        with self.lock:
            return {
                "t": self.t,
                "pos": self.pos.copy(),
                "goal": self.goal.copy(),
                "trail": list(self.trail),
                "hits": self.game.stats.hits,
                "misses": self.game.stats.misses,
                "clicks": list(self.game.stats.clicks[-5:]),
                "button_down": self.button_down,
                "presses": list(self.presses),
            }

    def joints(self) -> dict[str, float]:
        with self.lock:
            return {f"{name}.pos": float(v) for name, v in zip(ALL_JOINT_NAMES, self.pos)}

    def set_goals(self, goals: dict[str, float]) -> None:
        with self.lock:
            for i, name in enumerate(ALL_JOINT_NAMES):
                key = f"{name}.pos"
                if key in goals:
                    self.goal[i] = float(goals[key])
