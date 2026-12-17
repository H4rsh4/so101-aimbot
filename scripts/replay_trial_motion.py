"""Replay fresh target offsets through the real planner and a dry-run SO-101.

The simple response below describes the December 17 setup. Each target starts
from the recorded offset. Corrections use simulated feedback, so the comparison
is about motion, not a prediction of score, timing or mechanical safety.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from so101_aimbot.config import load_config
from so101_aimbot.control.mouse import MouseController
from so101_aimbot.control.smooth import smooth_robot_config
from so101_aimbot.eval.motion_probe import RecordingArm
from so101_aimbot.eval.trial_review import TargetSpan, build_spans, read_rows, resolve_run
from so101_aimbot.game.aimcrane import GameSettings, calibration_for
from so101_aimbot.pipeline import Pipeline
from so101_aimbot.planning.calibrate import (
    center_equivalent_px,
    set_calibration_override,
)
from so101_aimbot.types import CursorState, PerceptionResult, Target


@dataclass
class SlideResponse:
    """Empirical lost motion in mm, without assuming which part flexes.

    A bounded amount of command can be taken up before sliding. During
    take-up only 10% reaches the screen. Forward travel relaxes the load.
    Rounded values fitted on 003330, 003525, 003647, not servo parameters.
    """
    half_play_mm: float
    load_mm: float = 0.0

    def move(self, x: float, y: float) -> tuple[float, float]:
        total = self.load_mm + x
        bound = self.half_play_mm
        loaded = max(-bound, min(bound, total))
        moved = 1.1 * (total - loaded) + 0.1 * (loaded - self.load_mm)
        self.load_mm = loaded * math.exp(-0.05 * abs(y))
        return moved, 0.94 * y


def fresh_targets(targets: list[TargetSpan]) -> list[TargetSpan]:
    """Exclude no-motion clicks and immediate retries at the same offset."""
    fresh = []
    last = None
    for t in targets:
        if t.moves and t.radius_px > 0 and t.outcome in ("hit", "aborted"):
            if last is None or math.dist(last, t.moves[0].px) > 6:
                fresh.append(t)
        last = t.moves[-1].left if t.moves and t.outcome == "aborted" else None
    return fresh


@dataclass
class Result:
    attempts: int = 0
    moves: int = 0
    outside: int = 0
    reversals: int = 0
    rehomes: int = 0
    lateral_mm: float = 0.0
    peak_speed: float = 0.0
    peak_accel: float = 0.0
    max_z_error: float = 0.0
    stream_s: float = 0.0


def replay(run: Path, smooth: bool, half_play_mm: float = 8.0) -> Result:
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    targets = fresh_targets(build_spans(read_rows(run / "moves.csv"), read_rows(run / "targets.csv")))
    if not targets or not meta.get("aimcrane"):
        raise ValueError(f"{run} needs an AimCrane run with signed moves")
    game = GameSettings.from_config(meta["aimcrane"]["settings"])
    if meta.get("smooth"):
        game = replace(game, sensitivity=game.sensitivity * 2)
    robot = load_config("robot")
    if smooth:
        robot = smooth_robot_config(robot)
        game = game.smooth()
    robot.update(dry_run=True, port=None, virtual_click=False)
    cal = calibration_for(game, meta["aimcrane"]["canvas"]["width"], meta["mouse_cpi"])
    f = cal.focal_px
    assert f is not None
    arm = RecordingArm(robot)
    mouse = MouseController(arm, config=robot)
    mouse.connect()
    perception = load_config("perception")
    pipeline = Pipeline(robot_config=robot, perception_config=perception)
    response = SlideResponse(half_play_mm)
    result = Result(attempts=len(targets))
    previous = 0
    set_calibration_override(cal)
    try:
        for t in targets:
            # Work in yaw/pitch at the centre. Project back to pixels for
            # the same click gate and mouse command used during a trial.
            x, y = center_equivalent_px(*t.moves[0].px, f)
            for step in range(int(perception["max_corrections"]) + 2):
                dx = f * math.tan(x / f)
                dy = math.hypot(f, dx) * math.tan(y / f)
                target = Target(dx, dy, radius_px=t.radius_px)
                cmd = pipeline.plan_perception(PerceptionResult([target], CursorState(0, 0), target))
                assert cmd is not None
                if cmd.click:
                    break
                if step > perception["max_corrections"]:
                    result.outside += 1
                    break
                q0 = arm.commanded_arm[:4]
                arm.clear()
                mouse.move_mouse_mm(-cmd.dy, -cmd.dx)
                if mouse.last_rehomed:
                    result.rehomes += 1
                    previous = 0
                    response.load_mm = 0
                forward, left = mouse.last_slide_mm
                result.moves += 1
                result.lateral_mm += abs(left)
                if abs(left) > mouse.position_tolerance_mm:
                    result.reversals += int(left * previous < 0)
                    previous = 1 if left > 0 else -1
                u, v = response.move(-left, -forward)
                x -= u * cal.px_per_mm_x
                y -= v * cal.px_per_mm_y
                for trajectory in arm.trajectories:
                    q = np.asarray(trajectory)[:, :4]
                    speeds = np.diff(np.vstack([q0, q, q[-1]]), axis=0) / mouse.dt_s
                    accel = np.diff(np.vstack([np.zeros(4), speeds]), axis=0) / mouse.dt_s
                    result.peak_speed = max(result.peak_speed, float(np.max(np.abs(speeds))))
                    result.peak_accel = max(result.peak_accel, float(np.max(np.abs(accel))))
                    result.stream_s += len(q) * mouse.dt_s
                    q0 = q[-1]
                if arm.trajectories:
                    for sample in arm.trajectories[-1]:
                        z = mouse.kinematics.forward(sample[:4]).position_mm[2]
                        result.max_z_error = max(result.max_z_error, abs(z - mouse.contact_z_mm))
    finally:
        set_calibration_override(None)
        arm.disconnect()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="AimCrane run IDs or directories")
    parser.add_argument("--half-play-mm", type=float, default=8.0,
                        help="Assumed lateral take-up each side. Try 0, 5 or 8.")
    args = parser.parse_args()
    if not math.isfinite(args.half_play_mm) or args.half_play_mm < 0:
        parser.error("--half-play-mm must be finite and nonnegative")
    print("Dry run. Simulated corrections and click gate. No hardware, browser or score.")
    print("run              profile   goals  moves outside reversals  X mm  deg/s  deg/s^2  |Z|mm  stream s  homes")
    for arg in args.runs:
        run = resolve_run(arg)
        for smooth in (False, True):
            r = replay(run, smooth, args.half_play_mm)
            print(f"{run.name:16} {'smooth' if smooth else 'default':8} {r.attempts:5} {r.moves:6} "
                  f"{r.outside:7} {r.reversals:9} {r.lateral_mm:5.0f} {r.peak_speed:6.1f} "
                  f"{r.peak_accel:8.0f} {r.max_z_error:6.2f} {r.stream_s:9.2f} {r.rehomes:6}")


if __name__ == "__main__":
    main()
