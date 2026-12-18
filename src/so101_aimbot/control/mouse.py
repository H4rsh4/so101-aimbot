"""Mouse motion built from FK, one IK solve, and one joint trajectory."""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from so101_aimbot.config import load_config
from so101_aimbot.control.arm import ArmController
from so101_aimbot.control.response import DirectionalResponse, class_key
from so101_aimbot.control.response_net import NetResponse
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
        counter: Any | None = None,
    ) -> None:
        """``counter`` replaces the raw mouse reader (tests); it needs ``read()``
        returning total x and y counts and a time, like ``RawMouseCounter``."""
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
        # Short slides (largest joint change under short_deg) may use higher
        # jerk and acceleration: their time is set almost only by the jerk
        # limit (time ~ jerk^-1/3), and corrections are mostly short.
        self.short_deg = float(motion.get("short_deg", 0.0))
        # Brake at this fraction of the acceleration limit (slides only).
        self.decel_scale = float(motion.get("decel_scale", 1.0))
        jerk_scale = float(motion.get("short_jerk_scale", 1.0))
        accel_scale = float(motion.get("short_accel_scale", 1.0))
        self.limits_short = JointLimits(
            list(self.limits.velocity_deg_s),
            [a * accel_scale for a in self.limits.acceleration_deg_s2],
            [j * jerk_scale for j in self.limits.jerk_deg_s3],
        )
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
        # Direction-aware response model (control/response.py): when enabled it
        # chooses each axis's slide instead of the slack models, and learns
        # from the counts after every slide.
        # With ``net`` set, a small net that also sees the previous slide
        # chooses them (control/response_net.py) and the lines are its fallback.
        response = dict(self.config.get("response_model") or {})
        self.response: DirectionalResponse | NetResponse | None = None
        if response.get("enabled", False):
            self.response = NetResponse(response) if response.get("net") else DirectionalResponse(response)
        self._last_dir = {"fwd": 0, "left": 0}
        self._kind = "first"
        self._planned_slide = (0.0, 0.0)
        self._response_plan: list[tuple[str, str, int, float]] = []
        self.last_response: dict[str, str | None] = {"fwd": None, "left": None}
        # Count feedback: the arm's own mouse reports where it really went. The
        # main slide aims a little short and can stop early if the counts get
        # there first; a creep in the same direction then finishes the move
        # on the counts.
        feedback = dict(self.config.get("count_feedback") or {})
        self.count_device = str(feedback.get("device", "")) if feedback.get("enabled", True) else ""
        # What the counts are used for: steering each slide with a creep
        # (slow on this arm), and checking the click and planning corrections
        # in the pipeline instead of waiting for a screen frame.
        self.count_creep = bool(feedback.get("creep", True))
        self.count_verify_enabled = bool(feedback.get("verify", False))
        self.count_verify_radius_ratio = float(feedback.get("verify_radius_ratio", 0.6))
        self.count_verify_latency_s = float(feedback.get("verify_latency_s", 0.04))
        # Longer moves (target offset in the plan frame) are checked on the screen.
        self.count_verify_max_mm = float(feedback.get("verify_max_mm", 25.0))
        self.counts_per_mm = float(feedback.get("counts_per_inch", 800.0)) / 25.4
        # Game millimetres per sensor millimetre, sideways and forward. The
        # sideways one is refined from the screen after every move.
        self.count_scale_x = float(feedback.get("scale_x", 1.0))
        self.count_scale_y = float(feedback.get("scale_y", 1.0))
        self.count_scale_rate = float(feedback.get("scale_rate", 0.2))
        # Creep speed is proportional to what is still missing (reached in
        # creep_tau_s), between creep_min_mm_s and creep_mm_s.
        self.creep_mm_s = float(feedback.get("creep_mm_s", 100.0))
        self.creep_min_mm_s = float(feedback.get("creep_min_mm_s", 25.0))
        self.creep_tau_s = float(feedback.get("creep_tau_s", 0.08))
        # The counts are exact, so the slack models may learn faster from them.
        self.count_adapt_rate = feedback.get("adapt_rate")
        self.creep_tolerance_mm = float(feedback.get("tolerance_mm", 0.4))
        # Drift on the other axis (or an overshoot) is pulled back beyond this.
        self.creep_drift_tolerance_mm = float(feedback.get("drift_tolerance_mm", 0.8))
        # With count feedback a move is settled once the mouse goes quiet.
        self.counts_quiet_s = float(feedback.get("quiet_s", 0.02))
        self.counts_quiet_max_s = float(feedback.get("quiet_max_s", 0.15))
        # settle: "counts" ends a slide once at least settle_min_s has passed
        # and the mouse is quiet, instead of waiting for the joints to stop
        # ringing (~40-100 ms after long slides). Decisions use the counts,
        # so what matters is that the mouse has stopped.
        self.count_settle = str(feedback.get("settle", "joints"))
        self.count_settle_min_s = float(feedback.get("settle_min_s", 0.03))
        # After a click, wait up to click_wait_down_s for the mouse to report
        # the button press, then click_after_down_s more, before moving.
        self.click_wait_down_s = float(feedback.get("click_wait_down_s", 0.15))
        # Endpoint adjustment: late in a slide, once the mouse is sliding, the
        # gap between commanded and counted travel is this slide's own slack
        # and windup; the end of the slide is moved to want + beta * gap.
        # beta (how much of the gap is left when the arm stops) is learned
        # per axis from where the mouse really stopped.
        adjust = dict(feedback.get("endpoint_adjust") or {})
        self.adjust_enabled = bool(adjust.get("enabled", False))
        self.adjust_at_mm = float(adjust.get("at_mm", 3.0))
        self.adjust_at_frac = float(adjust.get("at_frac", 0.35))
        self.adjust_max_mm = float(adjust.get("max_mm", 3.0))
        self.adjust_min_moving = float(adjust.get("min_moving", 0.3))
        beta = adjust.get("beta", 0.8)
        self.adjust_beta = [float(b) for b in beta] if isinstance(beta, (list, tuple)) else [float(beta)] * 2  # (fwd, left)
        self.adjust_beta_rate = float(adjust.get("beta_rate", 0.2))
        # Record the mid-slide gap without changing the slide (for analysis).
        self.adjust_measure_only = bool(adjust.get("measure_only", False))
        self._adjust_info: dict[str, Any] | None = None
        self._adjust_measure: dict[str, Any] | None = None
        self.last_click_seen: bool | None = None
        self.click_after_down_s = float(feedback.get("click_after_down_s", 0.005))
        self.creep_max_mm = float(feedback.get("max_creep_mm", 12.0))
        # How long the mouse keeps going after the commands stop, as a time at
        # the speed it had: during a creep, and when a full-speed slide is
        # stopped early. Both are learned.
        self.creep_lag_s = float(feedback.get("lag_s", 0.03))
        self.stop_lag_s = float(feedback.get("stop_lag_s", 0.05))
        self._stop_info: tuple[int, float, float] | None = None
        # Aim short by this much plus a share of the distance: long fast slides
        # overshoot by up to ~3 mm as the mouse breaks free, and the creep
        # only finishes moves the same way.
        self.approach_short_mm = float(feedback.get("approach_short_mm", 1.0))
        self.approach_short_ratio = float(feedback.get("approach_short_ratio", 0.0))
        self.early_stop = bool(feedback.get("early_stop", True))
        self.counter = counter
        self.last_counter: Any | None = None
        self._owns_counter = False
        self._view_pending: tuple[int, int] | None = None
        # Counts of the most recent move_mouse_mm, for the bench log.
        self.last_counts: dict[str, float] | None = None
        # Final slide request in mouse coordinates, after compensation and clipping.
        self.last_slide_mm = (0.0, 0.0)
        # Sideways travel added to the most recent move_mouse_mm (signed, mm).
        self.last_lateral_extra_mm = 0.0
        # Gripper resting position between clicks (None: open). Closer to the
        # button's press point makes the press reach the mouse sooner.
        grip = dict(self.config.get("gripper") or {})
        self.gripper_ready = float(grip["ready"]) if grip.get("ready") is not None else None
        self.gripper_closed = float(grip.get("closed", 0.5))
        self.virtual_click = bool(self.config.get("virtual_click", False))
        self._virtual_mouse: Any | None = None
        if self.virtual_click:
            from pynput.mouse import Button, Controller

            self._virtual_mouse = Controller()
            self._virtual_button = Button.left

    def connect(self) -> None:
        if not self.arm.connected:
            self.arm.connect()
        if self.counter is None and self.count_device and not self.arm.dry_run:
            from so101_aimbot.control.raw_mouse import RawMouseCounter

            self.counter = RawMouseCounter(self.count_device)
            self.counter.start()
            self._owns_counter = True
        if self.gripper_ready is not None and self.counter is not None and not self.arm.dry_run:
            self.arm.set_gripper(self.gripper_ready, wait=False)

    def disconnect(self) -> None:
        """Stop the raw mouse reader (the arm is disconnected separately)."""
        if self._owns_counter and self.counter is not None:
            self.counter.stop()
            # Kept for the run logs (its history and button events).
            self.last_counter = self.counter
            self.counter = None
            self._owns_counter = False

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

    def move_mouse_mm(self, forward_mm: float, left_mm: float, *, correction: bool = False) -> None:
        """Slide the mouse by a displacement measured in its own frame.

        ``forward_mm`` and ``left_mm`` are pad +x and +y at home. The mouse is
        carried around the pan axis, so away from home its axes are turned by
        the pan angle; the move is planned in that rotated frame. Sideways
        travel is an arc about the pan axis (at constant radius it is a pure
        pan rotation) and forward travel is a change of radius, which is what
        the sensor reports as its own x and y.

        A move that would leave the pad disk is made in one slide from home
        instead of being split, because lifting mid-move costs accuracy.

        With count feedback the slide aims a little short, may stop early when
        the counts get there first, and a creep finishes it on the counts.
        """
        self.last_traj_s = 0.0
        self.last_settle_s = 0.0
        self.last_ik_s = 0.0
        self.last_rehomed = False
        self.last_lateral_extra_mm = 0.0
        self.last_slide_mm = (0.0, 0.0)
        self.last_settle_error_mm = None
        self.last_counts = None
        self._response_plan = []
        self.last_response = {"fwd": None, "left": None}
        self._kind = "correction" if correction else "first"
        for axis in (self.slack, self.forward_slack):
            if axis is not None:
                axis.last = None
        if math.hypot(forward_mm, left_mm) <= self.position_tolerance_mm:
            return

        requested = forward_mm, left_mm
        use_counts = (self.counter is not None and self.count_creep
                      and max(abs(forward_mm), abs(left_mm)) > self.creep_tolerance_mm)
        plan = requested
        if use_counts:
            # Aim short on each axis, so the move ends with a creep the same
            # way instead of an overshoot that needs a reversal.
            plan = tuple(self._short(v) for v in requested)
        forward_mm, left_mm = self._slide_request(*plan)
        target = self._mouse_target_xyz(forward_mm, left_mm)
        if not self._on_pad(target):
            self.go_home()
            self.last_rehomed = True
            # A lift clears the previous loading direction.
            forward_mm, left_mm = self._slide_request(*plan)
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
        start_xyz = self.commanded_xyz_mm()
        c0 = self.counter.read() if self.counter is not None else None
        should_stop = self._stop_when_counted(c0, requested) if use_counts and self.early_stop else None
        self._adjust_info = None
        retarget = None
        if c0 is not None and self.adjust_enabled and not self.count_creep:
            retarget = self._endpoint_adjuster(start_xyz, (forward_mm, left_mm), requested, c0)
        # A creep needs the slide settled on the joints (the counts go quiet
        # while the slack is still being taken up); without it the counts
        # may settle the slide (count_feedback.settle).
        settle_on_counts = (self.counter is not None and not self.count_creep
                            and self.count_settle == "counts")
        stopped = self._move_to(target, initial_deg=initial, should_stop=should_stop,
                                settle_on_counts=settle_on_counts, retarget=retarget)
        if stopped or self._adjust_info is not None:
            forward_mm, left_mm = self._mouse_delta_mm(start_xyz, self.commanded_xyz_mm())
        self.last_slide_mm = forward_mm, left_mm
        if self.slack is not None:
            self.slack.advance(left_mm)
        if self.forward_slack is not None:
            self.forward_slack.advance(forward_mm)
        if abs(requested[1]) > self.position_tolerance_mm:
            self._last_lateral_dir = 1 if left_mm > 0 else -1
        for name, sent in (("fwd", forward_mm), ("left", left_mm)):
            if abs(sent) > 0.05:
                self._last_dir[name] = 1 if sent > 0 else -1
        if self._response_plan and (forward_mm, left_mm) != self._planned_slide:
            # Clipped or scaled after planning: learn from what was really sent.
            sent_now = {"fwd": forward_mm, "left": left_mm}
            self._response_plan = [(name, key, d, d * sent_now[name]) for name, key, d, _ in self._response_plan]
        if c0 is not None:
            self._finish_on_counts(c0, requested, stopped=stopped)

    def _short(self, want_mm: float) -> float:
        if abs(want_mm) <= self.creep_tolerance_mm:
            return want_mm
        short = self.approach_short_mm + self.approach_short_ratio * abs(want_mm)
        return want_mm - math.copysign(min(short, 0.5 * abs(want_mm)), want_mm)

    # ------------------------------------------------------------ count feedback

    @property
    def count_verify(self) -> bool:
        """True when the pipeline may check clicks and plan corrections from the counts."""
        return self.counter is not None and self.count_verify_enabled

    def count_reference(self, t: float) -> tuple[int, int]:
        """Raw count totals at perf_counter time ``t`` (now, if the reader keeps no history)."""
        at = getattr(self.counter, "counts_at", None)
        if at is not None:
            return at(t)
        x, y, _ = self.counter.read()
        return x, y

    def counted_view_mm(self, reference: tuple[int, int]) -> tuple[float, float]:
        """Game millimetres the mouse has moved since ``reference``, screen right and down positive."""
        x, y, _ = self.counter.read()
        return (
            (x - reference[0]) * self.count_scale_x / self.counts_per_mm,
            (y - reference[1]) * self.count_scale_y / self.counts_per_mm,
        )

    def _counted_mm(self, since: tuple[int, int, float]) -> tuple[float, float]:
        """Game millimetres (forward, left) the mouse has reported since ``since``."""
        x, y, _ = self.counter.read()
        return (
            -(y - since[1]) * self.count_scale_y / self.counts_per_mm,
            -(x - since[0]) * self.count_scale_x / self.counts_per_mm,
        )

    def _endpoint_adjuster(
        self,
        start_xyz: np.ndarray,
        plan: tuple[float, float],
        want: tuple[float, float],
        since: tuple[int, int, float],
    ) -> Callable[[list[float]], Sequence[float] | None]:
        """A retarget hook for the slide: once, late in the slide, re-aim its end on the counts."""
        trigger = max(self.adjust_at_mm, self.adjust_at_frac * math.hypot(*plan))
        state = {"done": False, "prev": (0.0, 0.0)}

        def moving(got: tuple[float, float], prev: tuple[float, float], i: int) -> bool:
            d = 1.0 if want[i] > 0 else -1.0
            # Sliding now (>15 mm/s at 10 ms samples), or well under way.
            return d * (got[i] - prev[i]) > 0.15 or d * got[i] >= self.adjust_min_moving * abs(want[i])

        def retarget(q_cmd: list[float]) -> Sequence[float] | None:
            if state["done"]:
                return None
            got = self._counted_mm(since)
            prev, state["prev"] = state["prev"], got
            sent = self._mouse_delta_mm(start_xyz, self.kinematics.forward(q_cmd).position_mm)
            if math.hypot(plan[0] - sent[0], plan[1] - sent[1]) > trigger:
                return None
            # Armed: act at the first sample where every asked axis is sliding.
            asked = [i for i in range(2) if abs(want[i]) > self.creep_tolerance_mm]
            if not asked or not all(moving(got, prev, i) for i in asked):
                return None
            state["done"] = True
            if self.adjust_measure_only:
                self._adjust_measure = {"sent": sent, "got": got,
                                        "speed": ((got[0] - prev[0]) / self.dt_s, (got[1] - prev[1]) / self.dt_s)}
                return None
            new_plan = list(plan)
            lags = [0.0, 0.0]
            for i in range(2):
                if abs(want[i]) <= self.creep_tolerance_mm:
                    continue
                d = 1.0 if want[i] > 0 else -1.0
                lags[i] = sent[i] - got[i]
                goal = want[i] + self.adjust_beta[i] * lags[i]
                limit = max(self.adjust_max_mm, 0.3 * abs(plan[i]))
                goal = min(max(goal, plan[i] - limit), plan[i] + limit)
                # Never back up: that would mean taking up the slack again.
                if d * (goal - sent[i]) < 0:
                    goal = sent[i]
                new_plan[i] = goal
            if max(abs(new_plan[0] - plan[0]), abs(new_plan[1] - plan[1])) < 0.05:
                return None
            target = self._mouse_target_xyz(new_plan[0], new_plan[1], base_xyz=start_xyz)
            if not self._on_pad(target):
                return None
            ik_started = time.perf_counter()
            q = self.kinematics.inverse(target, initial_deg=q_cmd, tolerance_mm=self.position_tolerance_mm)
            self.last_ik_s += time.perf_counter() - ik_started
            self._adjust_info = {"lag": lags, "plan": plan, "new_plan": tuple(new_plan),
                                 "sent_final": tuple(new_plan)}
            return q

        return retarget

    def _stop_when_counted(
        self, since: tuple[int, int, float], want: tuple[float, float]
    ) -> Callable[[], bool]:
        """End the slide once the larger axis, plus its expected coast, reaches its target.

        Stopping cuts both axes short; the creep finishes the other one.
        """
        axis = 0 if abs(want[0]) >= abs(want[1]) else 1
        sign = 1.0 if want[axis] > 0 else -1.0
        last = {"t": time.perf_counter(), "got": 0.0}
        self._stop_info = None

        def check() -> bool:
            got = self._counted_mm(since)[axis]
            now = time.perf_counter()
            speed = (got - last["got"]) / max(now - last["t"], self.dt_s)
            last.update(t=now, got=got)
            if sign * (want[axis] - got) <= abs(speed) * self.stop_lag_s:
                self._stop_info = (axis, got, abs(speed))
                return True
            return False

        return check

    def _finish_on_counts(
        self, since: tuple[int, int, float], want: tuple[float, float], *, stopped: bool
    ) -> None:
        """Learn the slack from the slide's counted travel, then creep the rest of the way."""
        if self.response is not None or self.slack is not None or self.forward_slack is not None:
            # Learn from where the mouse stopped, not where it was still coasting.
            self.wait_counts_quiet()
        slid = self._counted_mm(since)
        info = self._adjust_info
        if info is not None and not self.arm.dry_run:
            # How much of the mid-slide gap was still there when the mouse stopped.
            for i in range(2):
                lag = info["lag"][i]
                if abs(lag) > 0.5:
                    seen = (info["sent_final"][i] - slid[i]) / lag
                    if -0.5 <= seen <= 2.0:
                        b = self.adjust_beta[i] + self.adjust_beta_rate * (seen - self.adjust_beta[i])
                        self.adjust_beta[i] = min(max(b, 0.0), 1.5)
        if self.response is not None:
            counted = {"fwd": slid[0], "left": slid[1]}
            for name, key, d, sent_along in self._response_plan:
                self.response.update(key, sent_along, d * counted[name])
            if isinstance(self.response, NetResponse):
                self.response.observe(self.last_slide_mm, slid)
        if self.count_adapt_rate is not None:
            for axis in (self.slack, self.forward_slack):
                if axis is not None and axis.adapt_rate > 0:
                    axis.adapt_rate = float(self.count_adapt_rate)
        if stopped and self._stop_info is not None and not self.arm.dry_run:
            axis, at_stop, speed = self._stop_info
            if speed > 5.0:
                coast = (slid[axis] - at_stop) * (1 if want[axis] > 0 else -1)
                self.stop_lag_s = min(max(self.stop_lag_s + 0.3 * (max(coast, 0.0) / speed - self.stop_lag_s), 0.0), 0.15)
        if self.forward_slack is not None:
            self.forward_slack.observe(slid[0])
        if self.slack is not None:
            self.slack.observe(slid[1])
        crept, creep_s = self._creep(since, want) if self.count_creep else ((0.0, 0.0), 0.0)
        x, y, _ = self.counter.read()
        dx, dy = x - since[0], y - since[1]
        self._view_pending = (dx, dy)
        self.last_counts = {
            "dx_mm": dx / self.counts_per_mm,
            "dy_mm": dy / self.counts_per_mm,
            "slide_dx_mm": -slid[1] / self.count_scale_x,
            "slide_dy_mm": -slid[0] / self.count_scale_y,
            "creep_dx_mm": -crept[1],
            "creep_dy_mm": -crept[0],
            "creep_ms": 1e3 * creep_s,
            "early_stop": stopped,
            "adjust_dx_mm": -(info["new_plan"][1] - info["plan"][1]) if info else 0.0,
            "adjust_dy_mm": -(info["new_plan"][0] - info["plan"][0]) if info else 0.0,
            "lag_dx_mm": -info["lag"][1] if info else None,
            "lag_dy_mm": -info["lag"][0] if info else None,
            "beta_fwd": self.adjust_beta[0],
            "beta_left": self.adjust_beta[1],
            "scale_x": self.count_scale_x,
            "lag_ms": 1e3 * self.creep_lag_s,
            "stop_lag_ms": 1e3 * self.stop_lag_s,
        }

    def _creep(self, since: tuple[int, int, float], want: tuple[float, float]) -> tuple[tuple[float, float], float]:
        """Push in small steps toward whatever the counts say is still missing, on both axes.

        An asked axis short of its target is pushed on to within
        ``tolerance_mm`` and never pushed back (an overshoot is left to the
        screen); an axis that was not asked but drifted is pulled back, one
        way only, beyond ``drift_tolerance_mm``.
        Speed is proportional to how far the arm still has to go, the slack
        the model says is left to take up included. Once an axis is moving
        toward its target it stops a little early for the coast (learned).
        Returns the commanded creep (forward, left) and its duration.
        """
        tol, drift_tol = self.creep_tolerance_mm, self.creep_drift_tolerance_mm
        axes = (self.forward_slack, self.slack)
        realtime = not self.arm.dry_run
        started = time.perf_counter()
        start_xyz = self.commanded_xyz_mm()
        before = prev = self._counted_mm(since)
        direction = [0.0, 0.0]
        travelled, next_t, by_counts = 0.0, started, False
        at_stop, last_speed, pushed = before, self.creep_min_mm_s, False
        while travelled < self.creep_max_mm:
            got = self._counted_mm(since)
            speed_now = [(got[i] - prev[i]) / self.dt_s for i in range(2)]
            prev = got
            togo = [0.0, 0.0]
            for i in range(2):
                e = want[i] - got[i]
                d = 1.0 if e > 0 else -1.0
                asked = abs(want[i]) > tol
                if asked and e * want[i] <= 0:
                    continue  # reached or past: an overshoot is left to the screen
                if not asked and direction[i] and d != direction[i]:
                    continue  # drift is pulled back one way only
                toward = d * speed_now[i] > 5.0
                limit = tol if asked else drift_tol
                if toward:
                    limit = max(limit, d * speed_now[i] * self.creep_lag_s)
                if abs(e) <= limit:
                    continue
                direction[i] = d
                # Slack still to take up before the mouse follows (none once it moves).
                axis = axes[i]
                takeup = 0.0 if toward or axis is None else 0.5 * axis.width_mm * (1.0 - d * axis.u)
                togo[i] = d * (abs(e) + takeup)
            if not any(togo):
                by_counts, at_stop = pushed, got
                break
            norm = math.hypot(*togo)
            last_speed = min(max(norm / self.creep_tau_s, self.creep_min_mm_s), self.creep_mm_s)
            step = [v / norm * last_speed * self.dt_s for v in togo]
            target = self._mouse_target_xyz(step[0], step[1])
            if not self._on_pad(target):
                break
            ik_started = time.perf_counter()
            q = self.kinematics.inverse(target, initial_deg=self.arm.commanded_arm[:4],
                                        tolerance_mm=self.position_tolerance_mm)
            self.last_ik_s += time.perf_counter() - ik_started
            self.arm.move_arm([*q, self.wrist_roll_deg])
            for i, axis in enumerate(axes):
                if axis is not None and step[i] and axis.width_mm > 0:
                    axis.u = min(max(axis.u + 2.0 * step[i] / axis.width_mm, -1.0), 1.0)
            travelled += last_speed * self.dt_s
            pushed = True
            if realtime:
                next_t += self.dt_s
                time.sleep(max(0.0, next_t - time.perf_counter()))
        if not pushed:
            return (0.0, 0.0), 0.0
        streamed = time.perf_counter()
        self._wait_counts_quiet()
        self.last_traj_s += streamed - started
        self.last_settle_s += time.perf_counter() - streamed
        final = self._counted_mm(since)
        crept = self._mouse_delta_mm(start_xyz, self.commanded_xyz_mm())
        if realtime and by_counts:
            # How far the mouse coasted after the creep stopped, as a time at creep speed.
            coast = max([max(0.0, (final[i] - at_stop[i]) * direction[i]) for i in range(2) if direction[i]] or [0.0])
            coast_s = coast / last_speed
            self.creep_lag_s = min(max(self.creep_lag_s + 0.3 * (coast_s - self.creep_lag_s), 0.0), 0.04)
        for i, axis in enumerate(axes):
            if axis is not None and abs(crept[i]) > 1e-6:
                sign = 1.0 if crept[i] > 0 else -1.0
                axis.settle(sign, sign * (final[i] - before[i]) > 0.3, 0.0)
        return crept, time.perf_counter() - started

    def wait_counts_quiet(self) -> None:
        """Wait until the mouse has reported no more than a count for ``quiet_s`` (it has stopped)."""
        if self.counter is None or self.arm.dry_run:
            return
        deadline = time.perf_counter() + self.counts_quiet_max_s
        x, y, t = self.counter.read()
        last, quiet_since = (x, y), (t or time.perf_counter())
        while True:
            now = time.perf_counter()
            if now - quiet_since >= self.counts_quiet_s or now >= deadline:
                return
            time.sleep(0.003)
            x, y, _ = self.counter.read()
            if abs(x - last[0]) > 1 or abs(y - last[1]) > 1:
                last, quiet_since = (x, y), time.perf_counter()

    _wait_counts_quiet = wait_counts_quiet

    def observe_view_lateral(self, achieved_left_mm: float) -> dict[str, float] | None:
        """The screen's measure of the last move's sideways travel (game mm, left).

        With count feedback the slack is learned from the counts, so the
        screen instead calibrates game millimetres per counted millimetre.
        Without it, this is ``observe_lateral``.
        """
        if self.counter is None:
            return self.observe_lateral(achieved_left_mm)
        pending, self._view_pending = self._view_pending, None
        if pending is None:
            return None
        counted = -pending[0] / self.counts_per_mm
        if abs(counted) < 3.0:
            return None
        ratio = achieved_left_mm / counted
        if not 0.6 <= ratio <= 1.6:
            return None
        self.count_scale_x += self.count_scale_rate * (ratio - self.count_scale_x)
        return {"scale_x": self.count_scale_x, "ratio": ratio, "observed_left_mm": achieved_left_mm}

    def _mouse_delta_mm(self, start_xyz: np.ndarray, end_xyz: np.ndarray) -> tuple[float, float]:
        """Mouse-frame (forward, left) of a move between two pad points: the inverse of ``_mouse_target_xyz``."""
        a = start_xyz[:2] - self.pan_axis_xy_mm
        b = end_xyz[:2] - self.pan_axis_xy_mm
        r0, r1 = math.hypot(*a), math.hypot(*b)
        turn = math.atan2(b[1], b[0]) - math.atan2(a[1], a[0])
        radial, tangential = r1 - r0, turn * 0.5 * (r0 + r1)
        cos_h, sin_h = math.cos(self._mouse_heading_rad), math.sin(self._mouse_heading_rad)
        return radial * cos_h + tangential * sin_h, -radial * sin_h + tangential * cos_h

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

    def _response_command(self, forward_mm: float, left_mm: float) -> tuple[float, float]:
        """Each axis's slide from the direction-aware response model."""
        self._response_plan = []
        out = {"fwd": forward_mm, "left": left_mm}
        items = []
        for name, want in (("fwd", forward_mm), ("left", left_mm)):
            if abs(want) <= self.position_tolerance_mm:
                continue
            d = 1 if want > 0 else -1
            items.append((name, class_key(self._kind, name, d, self._last_dir[name] != d), d, abs(want)))
        if isinstance(self.response, NetResponse) and items:
            sents = self.response.command_axes(items, dict(out))
        else:
            sents = {name: self.response.command(key, w) for name, key, _, w in items}
        for name, key, d, _ in items:
            self._response_plan.append((name, key, d, sents[name]))
            self.last_response[name] = key
            out[name] = d * sents[name]
        return out["fwd"], out["left"]

    def _slide_request(self, forward_mm: float, left_mm: float) -> tuple[float, float]:
        """Apply the lateral response and bound the resulting vector."""
        extra = 0.0
        if self.response is not None:
            sent_f, sent_l = self._response_command(forward_mm, left_mm)
            scale = min(1.0, self.max_slide_mm / max(math.hypot(sent_f, sent_l), 1e-9))
            self.last_lateral_extra_mm = scale * (sent_l - left_mm)
            self._planned_slide = (scale * sent_f, scale * sent_l)
            return self._planned_slide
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

    def _mouse_target_xyz(
        self, forward_mm: float, left_mm: float, *, base_xyz: np.ndarray | None = None
    ) -> np.ndarray:
        """Contact-height point reached by a mouse-frame move from the current goal (or ``base_xyz``)."""
        base = self.commanded_xyz_mm() if base_xyz is None else base_xyz
        rel = base[:2] - self.pan_axis_xy_mm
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
        self._last_dir = {"fwd": 0, "left": 0}
        if isinstance(self.response, NetResponse):
            self.response.reset_history()

    def click(self, *, on_pressed: Callable[[], None] | None = None) -> None:
        if self.virtual_click:
            assert self._virtual_mouse is not None
            self._virtual_mouse.click(self._virtual_button)
            if on_pressed is not None:
                on_pressed()
            return
        started = time.perf_counter()
        if (self.gripper_ready is not None and not self.arm.dry_run
                and hasattr(self.counter, "last_down_t")):
            self._click_on_button(started, on_pressed)
            return
        self.arm.click(on_pressed=on_pressed)
        buttons = getattr(self.counter, "buttons", None)
        if buttons is None or self.arm.dry_run:
            return
        # The gripper's press reaches the button 15-32 ms after on_pressed,
        # about when arm.click returns (20261218_074954). Do not let the next
        # slide start before the mouse has reported the press: a press that
        # lands while the mouse is moving is a shot off the target.
        deadline = time.perf_counter() + self.click_wait_down_s
        while time.perf_counter() < deadline:
            if any(t >= started and e > 0 for t, e in buttons()[-4:]):
                time.sleep(self.click_after_down_s)
                return
            time.sleep(0.002)

    def _click_on_button(self, started: float, on_pressed: Callable[[], None] | None) -> None:
        """Close from the ready position until the mouse reports the press, then reopen.

        Click benchmark 2026-12-18 (outputs/click_bench/20261218_075856): from
        ready 1.65 the press came 57 ms after the command (77 ms from open
        3.0), the release ~65 ms after the press, no double or false presses,
        none while sliding at rest. ``on_pressed`` runs when the press really
        happened; the gripper reopens to ready without waiting for the release
        (a shot fires on the press).
        """
        counter = self.counter
        self.arm.set_gripper(self.gripper_closed, wait=False)
        deadline = started + self.click_wait_down_s
        while counter.last_down_t <= started and time.perf_counter() < deadline:
            time.sleep(0.001)
        if counter.last_down_t <= started:
            self.last_click_seen = False  # no press reported in time
        else:
            self.last_click_seen = True
        if on_pressed is not None:
            on_pressed()
        self.arm.set_gripper(self.gripper_ready, wait=False)
        time.sleep(self.click_after_down_s)

    def _move_to(
        self,
        xyz_mm: Sequence[float],
        *,
        relative_to_home: bool = False,
        initial_deg: Sequence[float] | None = None,
        should_stop: Callable[[], bool] | None = None,
        settle_on_counts: bool = False,
        retarget: Callable[[list[float]], Sequence[float] | None] | None = None,
    ) -> bool:
        """Stream a trajectory to a pad point and settle. True if ``should_stop`` ended it early."""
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

        largest = max(abs(float(b) - float(a)) for a, b in zip(current_arm[:4], target_active))
        limits = self.limits_short if largest < self.short_deg else self.limits
        started = time.perf_counter()
        stopped = run_joint_trajectory(
            dt_s=self.dt_s,
            current_deg=current_arm[:4],
            target_deg=target_active,
            limits=limits,
            on_sample=command,
            realtime=not self.arm.dry_run,
            synchronization=self.synchronization,
            should_stop=should_stop,
            retarget=retarget,
            decel_scale=self.decel_scale if (retarget is not None or should_stop is not None or settle_on_counts
                                             or initial_deg is not None) else 1.0,
        )
        streamed = time.perf_counter()
        if settle_on_counts and not self.arm.dry_run:
            time.sleep(max(0.0, streamed + self.count_settle_min_s - time.perf_counter()))
            self.wait_counts_quiet()
        else:
            self.arm.wait_until_settled()
        self.last_traj_s += streamed - started
        self.last_settle_s += time.perf_counter() - streamed
        measured = getattr(self.arm, "last_settled_arm", None) if not settle_on_counts else None
        if measured is not None:
            error = (
                self.kinematics.forward(measured[:4]).position_mm
                - self.kinematics.forward(self.arm.commanded_arm[:4]).position_mm
            )
            self.last_settle_error_mm = (float(error[0]), float(error[1]))
        return stopped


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
