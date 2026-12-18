"""Mouse motion built from FK, one IK solve, and one joint trajectory."""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from so101_aimbot.config import load_config
from so101_aimbot.control.arm import ArmController
from so101_aimbot.control.slack import PlayAxis
from so101_aimbot.planning.kinematics import So101Kinematics
from so101_aimbot.planning.pad_geometry import (
    polar_to_xy_mm,
    ray_to_disk_boundary_mm,
)
from so101_aimbot.planning.ruckig_traj import JointLimits, run_joint_trajectory
from so101_aimbot.types import MouseCommand


class MouseController:
    """Move the mouse in pad coordinates and click with the gripper."""

    def __init__(
        self,
        arm: ArmController,
        *,
        kinematics: So101Kinematics | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        self.arm = arm
        self.config = dict(config) if config is not None else load_config("robot")
        self.home_arm_deg = _home_arm(self.config)
        self.wrist_roll_deg = self.home_arm_deg[4]
        self.kinematics = kinematics or So101Kinematics(
            self.config.get("urdf_path", "assets/so101/so101_new_calib.urdf"),
            self.home_arm_deg,
            target_frame=str(self.config.get("target_frame", "gripper_frame_link")),
        )

        self.home_xyz_mm = self.kinematics.home_pose.position_mm.copy()
        self.contact_z_mm = float(self.home_xyz_mm[2])
        self.pan_axis_xy_mm = self.kinematics.pan_axis_xy_mm.copy()
        home_rel = self.home_xyz_mm[:2] - self.pan_axis_xy_mm
        # Angle from the arm's radial direction at home to pad +x. The mouse
        # turns with shoulder_pan, so its forward axis keeps this angle to the
        # radial direction wherever the arm is.
        self._mouse_heading_rad = -math.atan2(home_rel[1], home_rel[0])
        self.max_radius_mm = float(self.config.get("max_radius_mm", 150.0))
        self.lift_mm = float(self.config.get("lift_mm", 50.0))
        self.position_tolerance_mm = float(
            self.config.get("position_tolerance_mm", 0.8)
        )
        motion = dict(self.config.get("motion", {}))
        self.dt_s = float(motion.get("dt_s", 0.01))
        self.limits = JointLimits.from_config(motion)
        self.synchronization = str(motion.get("synchronization", "phase"))
        # Seconds spent streaming trajectories and waiting to settle during
        # the most recent move_polar / move_xy_mm call.
        self.last_traj_s = 0.0
        self.last_settle_s = 0.0
        self.last_ik_s = 0.0
        # True when the most recent move_mouse_mm re-homed before sliding.
        self.last_rehomed = False
        # Pad-plane xy (base frame, mm) of where the arm settled minus where
        # it was sent, for the most recent move: how far the servos stopped
        # short. None until the first move (or in dry run before connecting).
        self.last_settle_error_mm: tuple[float, float] | None = None
        # Sideways travel can be lost after a reversal. The camera data
        # cannot distinguish play in the arm from friction at the pad.
        lateral = dict(self.config.get("lateral_deadband_mm") or {})
        self.lateral_deadband_same_mm = float(lateral.get("same", 0.0))
        self.lateral_deadband_reverse_mm = float(lateral.get("reverse", 0.0))
        self.lateral_extra_ratio = float(lateral.get("max_extra_ratio", math.inf))
        self.lateral_gain = float(self.config.get("lateral_gain", 1.0))
        self.max_slide_mm = float(self.config.get("max_slide_mm", math.inf))
        if not (self.lateral_extra_ratio >= 0 and self.lateral_gain > 0 and self.max_slide_mm > 0):
            raise ValueError("Invalid lateral compensation or slide limit")
        self._last_lateral_dir = 0
        # Lost motion on each axis, as play operators (control/slack.py):
        # sideways is the pan joint, forward the lift and elbow.
        lateral_slack = dict(self.config.get("lateral_slack") or {})
        self.slack: PlayAxis | None = PlayAxis(lateral_slack, "lateral_slack") if lateral_slack else None
        if self.slack is not None and (
            self.lateral_deadband_same_mm or self.lateral_deadband_reverse_mm or self.lateral_gain != 1.0
        ):
            raise ValueError("Use lateral_slack or lateral_deadband_mm/lateral_gain, not both")
        forward_slack = dict(self.config.get("forward_slack") or {})
        self.forward_slack: PlayAxis | None = (
            PlayAxis(forward_slack, "forward_slack") if forward_slack else None
        )
        # Final slide request in mouse coordinates, after compensation and clipping.
        self.last_slide_mm = (0.0, 0.0)
        # Sideways travel added to the most recent move_mouse_mm (signed, mm).
        self.last_lateral_extra_mm = 0.0
        self.virtual_click = bool(self.config.get("virtual_click", False))
        self._virtual_mouse: Any | None = None
        if self.virtual_click:
            from pynput.mouse import Button, Controller

            self._virtual_mouse = Controller()
            self._virtual_button = Button.left

    def connect(self) -> None:
        if not self.arm.connected:
            self.arm.connect()

    def teach_home_from_current(self) -> dict[str, Any]:
        """Return the calibration values that should be persisted."""
        arm_deg = self.arm.read_arm()
        return {
            "home_arm_deg": arm_deg,
            "max_radius_mm": self.max_radius_mm,
            "lift_mm": self.lift_mm,
        }

    def current_xyz_mm(self) -> np.ndarray:
        return self.kinematics.forward(self.arm.read_arm()[:4]).position_mm

    def current_pad_xy_mm(self) -> tuple[float, float]:
        delta = self.current_xyz_mm() - self.home_xyz_mm
        return float(delta[0]), float(delta[1])

    def commanded_xyz_mm(self) -> np.ndarray:
        return self.kinematics.forward(self.arm.commanded_arm[:4]).position_mm

    def commanded_pad_xy_mm(self) -> tuple[float, float]:
        delta = self.commanded_xyz_mm() - self.home_xyz_mm
        return float(delta[0]), float(delta[1])

    def move_xy_mm(self, dx_mm: float, dy_mm: float) -> None:
        distance = math.hypot(dx_mm, dy_mm)
        direction = math.degrees(math.atan2(dy_mm, dx_mm))
        self.move_polar(distance, direction)

    def move_polar(self, distance_mm: float, direction_deg: float) -> None:
        """Move by distance and angle, resetting home at the pad boundary."""
        remaining = float(distance_mm)
        if remaining < 0.0:
            raise ValueError("distance_mm must be non-negative")

        self.last_traj_s = 0.0
        self.last_settle_s = 0.0
        self.last_ik_s = 0.0
        resets = 0
        while remaining > self.position_tolerance_mm:
            # Plan from the servo goals, not the measured joints: the servos
            # stop short of their goal, and re-planning from where they
            # stopped would swallow any delta smaller than that error.
            x_mm, y_mm = self.commanded_pad_xy_mm()
            available = ray_to_disk_boundary_mm(
                (x_mm, y_mm), direction_deg, self.max_radius_mm
            )
            step_mm = min(remaining, available)
            if step_mm <= self.position_tolerance_mm:
                if resets >= 2:
                    raise RuntimeError("Mouse motion made no progress after homing")
                self.go_home()
                resets += 1
                continue

            dx_mm, dy_mm = polar_to_xy_mm(step_mm, direction_deg)
            self._move_to(
                [x_mm + dx_mm, y_mm + dy_mm, self.contact_z_mm],
                relative_to_home=True,
            )
            remaining -= step_mm
            resets = 0
            if remaining > self.position_tolerance_mm:
                self.go_home()

    def move_mouse_mm(self, forward_mm: float, left_mm: float) -> None:
        """Slide the mouse by a displacement measured in its own frame.

        ``forward_mm`` and ``left_mm`` are pad +x and +y at home. The mouse is
        carried around the pan axis, so away from home its axes are turned by
        the pan angle; the move is planned in that rotated frame. Sideways
        travel is an arc about the pan axis (at constant radius it is a pure
        pan rotation) and forward travel is a change of radius, which is what
        the sensor reports as its own x and y.

        A move that would leave the pad disk is made in one slide from home
        instead of being split, because lifting mid-move costs accuracy.
        """
        self.last_traj_s = 0.0
        self.last_settle_s = 0.0
        self.last_ik_s = 0.0
        self.last_rehomed = False
        self.last_lateral_extra_mm = 0.0
        self.last_slide_mm = (0.0, 0.0)
        self.last_settle_error_mm = None
        for axis in (self.slack, self.forward_slack):
            if axis is not None:
                axis.last = None
        if math.hypot(forward_mm, left_mm) <= self.position_tolerance_mm:
            return

        requested = forward_mm, left_mm
        forward_mm, left_mm = self._slide_request(*requested)
        target = self._mouse_target_xyz(forward_mm, left_mm)
        if not self._on_pad(target):
            self.go_home()
            self.last_rehomed = True
            # A lift clears the previous loading direction.
            forward_mm, left_mm = self._slide_request(*requested)
            target = self._mouse_target_xyz(forward_mm, left_mm)
            if not self._on_pad(target):
                lo, hi = 0.0, 1.0
                for _ in range(30):
                    mid = 0.5 * (lo + hi)
                    if self._on_pad(self._mouse_target_xyz(mid * forward_mm, mid * left_mm)):
                        lo = mid
                    else:
                        hi = mid
                forward_mm, left_mm = lo * forward_mm, lo * left_mm
                self.last_lateral_extra_mm *= lo
                target = self._mouse_target_xyz(forward_mm, left_mm)

        initial = list(self.arm.commanded_arm[:4])
        start_rel = self.commanded_xyz_mm()[:2] - self.pan_axis_xy_mm
        end_rel = target[:2] - self.pan_axis_xy_mm
        turn_rad = math.atan2(end_rel[1], end_rel[0]) - math.atan2(start_rel[1], start_rel[0])
        initial[0] += math.degrees(turn_rad) * self.kinematics.pan_axis_sign
        self._move_to(target, initial_deg=initial)
        self.last_slide_mm = forward_mm, left_mm
        if self.slack is not None:
            self.slack.advance(left_mm)
        if self.forward_slack is not None:
            self.forward_slack.advance(forward_mm)
        if abs(requested[1]) > self.position_tolerance_mm:
            self._last_lateral_dir = 1 if left_mm > 0 else -1

    # ----------------------------------------------- sideways slack (compatibility)

    @property
    def slack_enabled(self) -> bool:
        return self.slack is not None

    @property
    def slack_width_mm(self) -> float:
        return self.slack.width_mm if self.slack is not None else 0.0

    @slack_width_mm.setter
    def slack_width_mm(self, value: float) -> None:
        self.slack.width_mm = float(value)

    @property
    def slack_gain(self) -> float:
        return self.slack.gain if self.slack is not None else 1.0

    @slack_gain.setter
    def slack_gain(self, value: float) -> None:
        self.slack.gain = float(value)

    @property
    def slack_adapt_rate(self) -> float:
        return self.slack.adapt_rate if self.slack is not None else 0.0

    @slack_adapt_rate.setter
    def slack_adapt_rate(self, value: float) -> None:
        self.slack.adapt_rate = float(value)

    @property
    def _slack_u(self) -> float:
        return self.slack.u if self.slack is not None else 0.0

    @_slack_u.setter
    def _slack_u(self, value: float) -> None:
        self.slack.u = float(value)

    @property
    def last_slack(self) -> dict[str, float] | None:
        """Sideways slack before the most recent slide and its predicted travel (left, mm)."""
        if self.slack is None or self.slack.last is None:
            return None
        return {**self.slack.last, "predicted_left_mm": self.slack.last["predicted_mm"]}

    def _advance_slack(self, x_mm: float) -> None:
        self.slack.advance(x_mm)

    def observe_lateral(self, achieved_left_mm: float) -> dict[str, float] | None:
        """Learn the sideways slack from measured travel (the screen, without count feedback)."""
        if self.slack is None:
            return None
        update = self.slack.observe(achieved_left_mm)
        if update is None:
            return None
        return {**update, "observed_left_mm": update["observed_mm"], "predicted_left_mm": update["predicted_mm"]}

    def _slide_request(self, forward_mm: float, left_mm: float) -> tuple[float, float]:
        """Apply the lateral response and bound the resulting vector."""
        extra = 0.0
        if self.slack is not None:
            sent = self.slack.command(left_mm, self.position_tolerance_mm)
            extra = sent - left_mm
            left_mm = sent
        else:
            if abs(left_mm) > self.position_tolerance_mm:
                reverse = self._last_lateral_dir * left_mm < 0
                allowance = self.lateral_deadband_reverse_mm if reverse else self.lateral_deadband_same_mm
                extra = math.copysign(min(allowance, self.lateral_extra_ratio * abs(left_mm)), left_mm)
            left_mm = left_mm * self.lateral_gain + extra
        if self.forward_slack is not None:
            forward_mm = self.forward_slack.command(forward_mm, self.position_tolerance_mm)
        scale = min(1.0, self.max_slide_mm / math.hypot(forward_mm, left_mm))
        self.last_lateral_extra_mm = scale * extra
        return scale * forward_mm, scale * left_mm

    def _mouse_target_xyz(self, forward_mm: float, left_mm: float) -> np.ndarray:
        """Contact-height point reached by a mouse-frame move from the current goal."""
        rel = self.commanded_xyz_mm()[:2] - self.pan_axis_xy_mm
        r0 = math.hypot(rel[0], rel[1])
        phi0 = math.atan2(rel[1], rel[0])
        cos_h = math.cos(self._mouse_heading_rad)
        sin_h = math.sin(self._mouse_heading_rad)
        radial_mm = forward_mm * cos_h - left_mm * sin_h
        tangential_mm = forward_mm * sin_h + left_mm * cos_h
        r1 = r0 + radial_mm
        if r1 <= 0.0:
            raise ValueError("mouse move would cross the pan axis")
        # Arc length swept on a path whose radius goes from r0 to r1.
        phi1 = phi0 + tangential_mm / (0.5 * (r0 + r1))
        return np.array(
            [
                self.pan_axis_xy_mm[0] + r1 * math.cos(phi1),
                self.pan_axis_xy_mm[1] + r1 * math.sin(phi1),
                self.contact_z_mm,
            ]
        )

    def _on_pad(self, xyz_mm: np.ndarray) -> bool:
        offset = xyz_mm[:2] - self.home_xyz_mm[:2]
        return math.hypot(offset[0], offset[1]) <= self.max_radius_mm + 1e-6

    def go_home(self) -> None:
        """Lift, move above home, then drop onto home."""
        current = self.commanded_xyz_mm()
        lift_z = self.contact_z_mm + self.lift_mm
        self._move_to([current[0], current[1], lift_z])
        self._move_to([self.home_xyz_mm[0], self.home_xyz_mm[1], lift_z])
        self._move_to(self.home_xyz_mm)
        self.arm.resync_from_present()
        self._last_lateral_dir = 0  # set down flat: no tip to undo
        # Where the slack settles after a lift is unknown: assume the middle.
        for axis in (self.slack, self.forward_slack):
            if axis is not None:
                axis.reset()

    def click(self, *, on_pressed: Callable[[], None] | None = None) -> None:
        if self.virtual_click:
            assert self._virtual_mouse is not None
            self._virtual_mouse.click(self._virtual_button)
            if on_pressed is not None:
                on_pressed()
            return
        self.arm.click(on_pressed=on_pressed)

    def _move_to(
        self,
        xyz_mm: Sequence[float],
        *,
        relative_to_home: bool = False,
        initial_deg: Sequence[float] | None = None,
    ) -> None:
        target = np.asarray(xyz_mm, dtype=float).reshape(3)
        if relative_to_home:
            target[:2] += self.home_xyz_mm[:2]

        current_arm = self.arm.commanded_arm
        ik_started = time.perf_counter()
        target_active = self.kinematics.inverse(
            target,
            initial_deg=current_arm[:4] if initial_deg is None else initial_deg,
            tolerance_mm=self.position_tolerance_mm,
        )
        self.last_ik_s += time.perf_counter() - ik_started

        def command(active_deg: list[float]) -> None:
            self.arm.move_arm([*active_deg, self.wrist_roll_deg])

        started = time.perf_counter()
        run_joint_trajectory(
            dt_s=self.dt_s,
            current_deg=current_arm[:4],
            target_deg=target_active,
            limits=self.limits,
            on_sample=command,
            realtime=not self.arm.dry_run,
            synchronization=self.synchronization,
        )
        streamed = time.perf_counter()
        self.arm.wait_until_settled()
        self.last_traj_s += streamed - started
        self.last_settle_s += time.perf_counter() - streamed
        measured = getattr(self.arm, "last_settled_arm", None)
        if measured is not None:
            error = (
                self.kinematics.forward(measured[:4]).position_mm
                - self.kinematics.forward(self.arm.commanded_arm[:4]).position_mm
            )
            self.last_settle_error_mm = (float(error[0]), float(error[1]))


def execute_mouse_command(arm: ArmController, command: MouseCommand) -> None:
    """Execute a relative move and optional click."""
    mouse = MouseController(arm)
    mouse.connect()
    if abs(command.dx) > 1e-9 or abs(command.dy) > 1e-9:
        mouse.move_xy_mm(command.dx, command.dy)
    if command.click:
        mouse.click()


def _home_arm(config: Mapping[str, Any]) -> list[float]:
    values = config.get("home_arm_deg")
    if values is None:
        raise ValueError("robot config is missing home_arm_deg")
    home = [float(value) for value in values]
    if len(home) != 5:
        raise ValueError("home_arm_deg must contain five angles")
    return home
