"""Bounded lateral system identification. Planning only unless --live is explicit."""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import math
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

# Load the Windows driver stack before Pinocchio can load conflicting DLLs.
# Keep the project's existing OpenMP workaround local to the live CLI.
if __name__ == "__main__" and {"--live", "--read-pose"}.intersection(sys.argv) and sys.platform == "win32":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    import lerobot.robots.so_follower  # noqa: F401

import numpy as np

from so101_aimbot.config import REPO_ROOT, load_config
from so101_aimbot.control.arm import ARM_JOINT_NAMES, ArmController
from so101_aimbot.control.mouse import MouseController
from so101_aimbot.control.smooth import smooth_robot_config
from so101_aimbot.eval.motion_probe import RecordingArm
from so101_aimbot.eval.trial_capture import TrialCapture, wall_clock_offset
from so101_aimbot.game.aimcrane import AimCraneSession, Canvas, GameSettings, perception_overrides
from so101_aimbot.pipeline import Pipeline
from so101_aimbot.sim import virtual_mouse as vm

TARGET = Path(__file__).with_name("lateral_target.html")
# Screen right is positive. Two passes visit the same endpoints in the same order.
STEPS = (4,) * 5 + (-4,) * 10 + (4,) * 5 + (20, -20, -20, 20)
DT = 0.02
PAUSE = 0.55
JointPath = list[list[float]]


def make_plan(config: dict) -> list[JointPath]:
    """Freeze every sample before opening a port. Refuse a lift or any larger move."""
    cfg = smooth_robot_config(config)
    cfg.update(lateral_gain=1.0, lateral_deadband_mm={}, virtual_click=False, max_slide_mm=20)
    cfg["motion"]["dt_s"] = DT
    for power, key in enumerate(
        ("max_velocity_deg_s", "max_acceleration_deg_s2", "max_jerk_deg_s3"), 1
    ):
        cfg["motion"][key] = [v * 0.5**power for v in cfg["motion"][key]]
    arm = RecordingArm(cfg)
    mouse = MouseController(arm, config=cfg)
    mouse.connect()
    paths = []
    home = np.asarray(cfg["home_arm_deg"])
    prev = home
    for dx in STEPS:
        arm.clear()
        mouse.move_mouse_mm(0, -dx)
        if mouse.last_rehomed or len(arm.trajectories) != 1 or abs(mouse.last_slide_mm[1] + dx) > 1e-5:
            raise ValueError("Probe needs a single unclipped slide on every step")
        for q in arm.trajectories[0]:
            delta = mouse.kinematics.forward(q[:4]).position_mm - mouse.home_xyz_mm
            if (not np.all(np.isfinite(q)) or np.max(np.abs(q - prev)) > 0.6
                    or np.max(np.abs(q - home)) > 6 or np.linalg.norm(delta[:2]) > 21
                    or abs(delta[2]) > 0.5):
                raise ValueError("Trajectory exceeds the probe envelope")
            prev = np.asarray(q)
        paths.append(arm.trajectories[0])
    if np.max(abs(prev - home)) > 0.2:
        raise ValueError("Probe does not return to its starting pose")
    return paths


def home_path(current: list[float], goal: list[float]) -> JointPath:
    """Approach the calibrated pose slowly, only from nearby."""
    start = np.asarray(current)
    delta = np.asarray(goal) - start
    if not np.isfinite(delta).all() or max(abs(delta)) > 12:
        raise ValueError(f"Starting pose too far from home. Joint differences {delta.round(2)}")
    return [(start + delta * (t**3 * (10 - 15*t + 6*t*t))).tolist()
            for t in np.linspace(0, 1, 101)]


def write_csv(path: Path, fields: str, rows: list) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields.split())
        writer.writerows(rows)


def read_pose(cfg: dict) -> list[float]:
    """Check position and communication before the driver can configure torque."""
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    robot = SO101Follower(SO101FollowerConfig(
        port=cfg["port"], id=cfg["robot_id"], calibration_dir=Path(cfg["calibration_dir"]),
        use_degrees=True, cameras={},
    ))
    bus = robot.bus
    try:
        bus.connect()
        if not robot.is_calibrated:
            raise RuntimeError("Calibration mismatch")
        if any(bus.read("Torque_Enable", name) for name in bus.motors):
            raise RuntimeError("Motor torque already on. Check the bench before starting.")
        poses = []
        for _ in range(60):
            sample = bus.sync_read("Present_Position", num_retry=0)
            poses.append([sample[name] for name in ARM_JOINT_NAMES])
            time.sleep(.02)
        if not np.isfinite(poses).all() or np.ptp(poses, axis=0).max() > 0.5:
            raise RuntimeError("Joint readings unstable")
        return poses[-1]
    finally:
        if bus.is_connected:
            bus.disconnect(disable_torque=False)


def stream(arm: ArmController, path: JointPath, check: Callable[[], None],
           log: list, step: int, now: Callable[[], float]) -> None:
    """Sample joint feedback on the same thread as the writes. Never catch up in bursts."""
    for q in path:
        check()
        started = time.perf_counter()
        arm.move_arm(q)
        measured = arm.read_arm()
        log.append([now(), step, *q, *measured])
        if not all(math.isfinite(v) and abs(v - g) <= 4 for v, g in zip(measured, q, strict=True)):
            raise RuntimeError("Excessive joint tracking error")
        elapsed = time.perf_counter() - started
        if elapsed > 0.2:
            raise RuntimeError("Servo communication stalled")
        time.sleep(max(0, DT - elapsed))


def track_screen(canvas: Canvas, stop: threading.Event, now: Callable[[], float],
                 rows: list, errors: list) -> None:
    import mss

    cfg = {**load_config("perception"), **perception_overrides(), "detect_scale": 0.5}
    pipeline = Pipeline(perception_config=cfg)
    try:
        with mss.MSS() as capture:
            last = now()
            while not stop.is_set():
                start = now()
                frame = np.asarray(capture.grab(canvas.region()))[:, :, :3]
                _, obs = pipeline.perceive(frame)
                if obs.selected is not None and obs.cursor is not None:
                    rows.append((start, obs.selected.x-obs.cursor.x, obs.selected.y-obs.cursor.y))
                    last = start
                if now() - last > 0.5:
                    raise RuntimeError("Lost sight of the local target")
                stop.wait(max(0, 1/45 - (now() - start)))
    except Exception as exc:
        errors.append(str(exc))


def clock_offset(page) -> float:
    """Browser performance.now() seconds to Python monotonic seconds."""
    offsets = []
    for _ in range(9):
        t0 = time.perf_counter()
        js = page.evaluate("performance.now()") / 1000
        t1 = time.perf_counter()
        offsets.append((t1 - t0, (t1 + t0)/2 - js))
    return min(offsets)[1]


def run_probe(page, canvas: Canvas, cfg: dict, paths: list[JointPath], root: Path) -> None:
    recording = load_config("recording")
    spec = recording["cameras"]["overhead"]
    if not spec.get("enabled", True):
        raise RuntimeError("Overhead camera is disabled")
    capture = TrialCapture(root / "video", {
        **recording, "screen": {"enabled": False}, "cameras": {"overhead": spec},
    })
    arm = ArmController(cfg)
    user = ctypes.windll.user32
    foreground = user.GetForegroundWindow()
    t0 = time.perf_counter()
    now = lambda: time.perf_counter() - t0
    done = threading.Event()
    errors, targets, joints, steps, counts = [], [], [], [], []
    tracker = threading.Thread(target=track_screen, args=(canvas, done, now, targets, errors), daemon=True)
    meta = {"t0_unix_s": t0 + wall_clock_offset(), "canvas_width_px": canvas.width,
            "calibration_cpi": 800, "steps_mm": STEPS, "home_arm_deg": cfg["home_arm_deg"],
            "status": "interrupted", "dt_s": DT, "pause_s": PAUSE}
    offset = clock_offset(page) - t0

    def check():
        if (user.GetAsyncKeyState(0x1B) & 0x8000 or user.GetForegroundWindow() != foreground
                or not vm.cursor_hidden() or errors or now() > 100
                or (targets and now() - targets[-1][0] > 0.8)):
            raise RuntimeError(f"Probe stopped. {errors or 'Escape, focus loss or timeout'}")
        if any(proc.poll() is not None for proc in capture.procs.values()):
            raise RuntimeError("Camera stopped")

    def locked():
        if not page.evaluate("probe.state==='locked' && document.hasFocus() && !!document.pointerLockElement"):
            raise RuntimeError("Pointer lock lost")
        check()

    def rest(step: int, seconds: float):
        until = now() + seconds
        while now() < until:
            check()
            q = arm.read_arm()
            joints.append([now(), step, *arm.commanded_arm, *q])
            time.sleep(DT)
        if not np.all(np.abs(np.asarray(q) - arm.commanded_arm) < 2):
            raise RuntimeError("Joint failed to settle")
        return q

    try:
        locked()
        capture.start()
        capture.ensure_running()
        tracker.start()
        time.sleep(0.45)
        locked()
        if len(targets) < 3 or abs(targets[-1][1]) > 8:
            raise RuntimeError("Target detector preflight failed")
        print("Camera and target ready. Connecting to the arm.", flush=True)
        locked()
        home_path(read_pose(cfg), cfg["home_arm_deg"])
        locked()
        arm.connect()
        locked()
        stream(arm, home_path(arm.read_arm(), cfg["home_arm_deg"]), check, joints, 0, now)
        before = rest(0, 0.8)
        locked()
        page.evaluate("probe.active=true")
        last_frame = -1
        last_progress = now()
        for step, (dx, path) in enumerate(zip(STEPS, paths, strict=True), 1):
            locked()
            frames = capture.frames_so_far(capture.specs[0])
            if frames > last_frame:
                last_frame, last_progress = frames, now()
            elif now() - last_progress > 2:
                raise RuntimeError("Overhead frames stalled")
            page.evaluate("s=>document.querySelector('#status').textContent=s",
                          f"Slide {step} / {len(paths)}    ·    {abs(dx)} mm {'right' if dx>0 else 'left'}")
            start = now()
            stream(arm, path, check, joints, step, now)
            end = now()
            after = rest(step, PAUSE)
            steps.append([step, dx, start, end, now(), before[0], after[0], path[-1][0]])
            before = after
            print(f"Slide {step:2d}  {dx:+3d} mm  pan {after[0]:+.2f} deg  target {targets[-1][1]:+.1f} px",
                  flush=True)
        locked()
        meta["status"] = "complete"
    finally:
        done.set()
        try:
            arm.disconnect()
        finally:
            if tracker.ident is not None:
                tracker.join(timeout=2)
            try:
                counts = [[t/1000+offset, dx, dy] for t, dx, dy in page.evaluate(
                    "()=>{probe.active=false;document.exitPointerLock();return probe.samples}"
                )]
            finally:
                (root / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
                write_csv(root / "steps.csv", "step dx_mm start_s end_s rested_s pan0_deg pan1_deg goal_deg", steps)
                write_csv(root / "counts.csv", "t_s dx dy", counts)
                write_csv(root / "target.csv", "t_s dx_px dy_px", targets)
                write_csv(root / "joints.csv", "t_s step goal_pan goal_lift goal_elbow goal_flex goal_roll "
                          "pan lift elbow flex roll", joints)
                if capture.started_unix_s is not None or capture.exposure_set:
                    capture.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="Open the local target and wait for Enter")
    mode.add_argument("--read-pose", action="store_true", help="Only read the bus, without enabling torque")
    args = parser.parse_args()
    cfg = load_config("robot")
    paths = make_plan(cfg)
    print(f"Validated {len(paths)} slides, +/-20 mm, {sum(map(len, paths))*DT:.1f} s streaming, "
          f"{len(paths)*PAUSE:.1f} s paused", flush=True)
    if args.read_pose:
        pose = read_pose(cfg)
        print("Joint angles", np.round(pose, 2))
        print("Home minus current, degrees", np.round(np.subtract(cfg["home_arm_deg"], pose), 2))
        try:
            home_path(pose, cfg["home_arm_deg"])
        except ValueError as error:
            parser.error(str(error))
        print("Starting pose within range. No torque or position commands sent.")
        return
    if not args.live:
        print("Plan only. No arm, camera or browser opened.")
        return
    if sys.platform != "win32" or cfg.get("dry_run", True) or not cfg.get("port") or cfg["pid"]["enabled"]:
        parser.error("Live probe requires the configured Windows arm with software PID off")
    from playwright.sync_api import sync_playwright

    vm.make_dpi_aware()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=False, args=["--start-maximized"])
        try:
            session = AimCraneSession(GameSettings())
            page = session.page = browser.new_context(no_viewport=True).new_page()
            page.goto(TARGET.as_uri())
            if not vm.bring_window_to_front(page.title()):
                raise RuntimeError("Focus the local probe window")
            # Wait for Chrome to finish maximizing and the compositor to
            # present the outline. A stale desktop frame can miss the canvas.
            page.wait_for_timeout(750)
            for attempt in range(5):
                try:
                    canvas = session._find_canvas()
                    break
                except RuntimeError:
                    if attempt == 4:
                        raise
                    page.bring_to_front()
                    page.wait_for_timeout(500)
            print("Waiting for Enter in the local target window. Escape cancels.", flush=True)
            page.wait_for_function("['locked','stopped'].includes(probe.state)", timeout=240_000)
            if page.evaluate("probe.state") != "locked":
                raise RuntimeError("Cancelled before connecting")
            root = REPO_ROOT / "outputs" / "lateral_probe" / datetime.now().strftime("%Y%m%d_%H%M%S")
            root.mkdir(parents=True)
            print(f"Saving to {root}", flush=True)
            run_probe(page, canvas, cfg, paths, root)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
