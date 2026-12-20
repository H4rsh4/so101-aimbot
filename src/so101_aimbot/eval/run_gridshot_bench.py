"""Run a timed Gridshot session and record pipeline performance.

Writes ``outputs/bench/<run_id>/`` with per-frame, per-move and per-target
CSVs, ``summary.json``, ``report.md`` and figures, and appends one row to
``outputs/bench/runs_summary.csv`` for comparing runs.

``--game aimcrane`` (``pixi run play``) also opens AimCrane, sets it up from
``configs/aimcrane.yaml``, captures only the game canvas, works out the
planner's scales from the game settings, the canvas size and the arm's mouse
CPI, starts the round and saves the official result in ``game.json``.

``--record`` (``pixi run trial``) also records the game screen and the
cameras in ``configs/recording.yaml`` into ``<run_id>/video/`` from Enter to
the results page, then cuts a synchronized review
(:mod:`so101_aimbot.eval.trial_review`). Every run's ``meta.json`` stores the
wall clock of the logs' ``t_s = 0`` (``clock.t0_unix_s``).
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from pynput import keyboard

from so101_aimbot.config import load_config
from so101_aimbot.control import ArmController, MouseController
from so101_aimbot.control.smooth import smooth_robot_config
from so101_aimbot.eval.recorder import DEFAULT_BENCH_DIR, BenchRecorder
from so101_aimbot.eval.report import build_report, format_console
from so101_aimbot.eval.trial_capture import wall_clock_offset
from so101_aimbot.perception import Camera
from so101_aimbot.pipeline import Pipeline

# Config values that change benchmark results; saved with each run.
TRACKED_PERCEPTION_KEYS = [
    "frame_delay_s", "max_corrections", "stable_tol_px", "max_stable_frames",
    "respawn_wait_s", "click_radius_ratio", "detect_scale", "cursor_mode", "frame_chain", "target_choice",
]
TRACKED_ROBOT_KEYS = [
    "click_within_px", "short_move_px", "short_move_gain", "motion", "virtual_click",
    "lateral_deadband_mm", "lateral_gain", "lateral_ignore_radius_ratio", "max_slide_mm",
    "lateral_slack", "forward_slack", "count_feedback", "response_model",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark the live aimbot pipeline on a Gridshot run.",
    )
    parser.add_argument("--duration", type=float, default=30.0,
                        help="Seconds to record (default: 30).")
    parser.add_argument("--countdown", type=float, default=0.0,
                        help="Seconds between Enter and the start of play (default: 0, like main.py).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_BENCH_DIR,
                        help=f"Parent directory for run folders (default: {DEFAULT_BENCH_DIR}).")
    parser.add_argument("--note", default="", help="Free-text note saved with the run.")
    parser.add_argument("--game", choices=["manual", "aimcrane"], default="manual",
                        help="manual: you set up the game and configs/camera.yaml (default). "
                             "aimcrane: open and start AimCrane from configs/aimcrane.yaml.")
    parser.add_argument("--mouse-cpi", type=float, default=800.0,
                        help="Counts per inch of the mouse the arm holds, for --game aimcrane "
                             "(default 800: the SteelSeries mouse on the arm; forward slides on "
                             "the arm read 740-791 counts per inch).")
    parser.add_argument("--mouse-cpi-x", type=float, default=None,
                        help="Counts per inch the game actually sees on sideways (cursor x) "
                             "slides, if the mouse loses counts on them (default: --mouse-cpi).")
    parser.add_argument("--mouse-cpi-y", type=float, default=None,
                        help="The same for forward/back (cursor y) slides (default: --mouse-cpi).")
    parser.add_argument("--record", action="store_true",
                        help="Record the game screen and the cameras in configs/recording.yaml "
                             "into <run>/video/, then cut a synchronized review.")
    parser.add_argument("--no-review", action="store_true",
                        help="With --record, skip the review (run pixi run trial-review later).")
    parser.add_argument("--sensitivity", type=float, default=None,
                        help="AimCrane only. Game sensitivity for this round instead of "
                             "configs/aimcrane.yaml (the planner scales follow it).")
    parser.add_argument("--canvas-width", type=int, default=None,
                        help="AimCrane only. Game canvas width in physical pixels (16:9) instead "
                             "of canvas_width in configs/aimcrane.yaml; capped to fit the window.")
    parser.add_argument("--yes", action="store_true",
                        help="Start without waiting for Enter (the arm homes and the game "
                             "opens straight away).")
    parser.add_argument("--robot", action="append", default=[], metavar="KEY=VALUE",
                        help="Override configs/robot.yaml for this round, e.g. "
                             "count_feedback.verify_radius_ratio=0.7.")
    parser.add_argument("--perception", action="append", default=[], metavar="KEY=VALUE",
                        help="Override configs/perception.yaml for this round.")
    parser.add_argument("--response-net", default=None,
                        help="Travel net file for this round instead of response_model.net.")
    parser.add_argument("--no-net", action="store_true",
                        help="Choose slides with the response model's lines, not its net "
                             "(response_model.net in configs/robot.yaml).")
    counts = parser.add_mutually_exclusive_group()
    counts.add_argument("--counts", action="store_true",
                        help="Also steer each slide on the arm mouse's own counts with a creep "
                             "(count_feedback.creep in configs/robot.yaml).")
    counts.add_argument("--no-counts", action="store_true",
                        help="Do not read the arm mouse at all: screen-only clicks and corrections.")
    parser.add_argument("--smooth", action="store_true",
                        help="AimCrane only. Halve game sensitivity, slow the trajectory and "
                             "limit lateral corrections for this round.")
    args = parser.parse_args()
    if (args.smooth or args.sensitivity or args.canvas_width) and args.game != "aimcrane":
        parser.error("--smooth, --sensitivity and --canvas-width need --game aimcrane "
                     "(pixi run play or trial)")
    return args


def wait_for_enter(prompt: str, *, skip: bool = False) -> None:
    print(prompt)
    if skip:
        return

    def on_press(key: keyboard.Key | keyboard.KeyCode | None) -> bool | None:
        return False if key == keyboard.Key.enter else None

    with keyboard.Listener(on_press=on_press) as listener:
        listener.join()


def countdown(seconds: float) -> None:
    for remaining in range(max(0, int(round(seconds))), 0, -1):
        print(f"Starting in {remaining}...")
        time.sleep(1.0)


def main() -> None:
    args = parse_args()
    started = datetime.now()
    run_id = started.strftime("%Y%m%d_%H%M%S")
    run_dir = args.output_dir.resolve() / run_id
    web = args.game == "aimcrane"

    from so101_aimbot.sim.run import apply_overrides

    perception_config = apply_overrides(dict(load_config("perception")), args.perception)
    robot_config = apply_overrides(dict(load_config("robot")), args.robot)
    if args.robot or args.perception:
        print(f"Overrides: {', '.join(args.robot + args.perception)}")
    if args.smooth:
        robot_config = smooth_robot_config(robot_config)
    if args.response_net and robot_config.get("response_model"):
        robot_config = {**robot_config,
                        "response_model": {**robot_config["response_model"], "net": args.response_net}}
    if args.no_net and robot_config.get("response_model"):
        robot_config = {**robot_config, "response_model": {**robot_config["response_model"], "net": None}}
    if args.no_counts:
        robot_config = {**robot_config, "count_feedback": None}
    elif args.counts:
        robot_config = {**robot_config, "count_feedback": {
            **(robot_config.get("count_feedback") or {}), "enabled": True, "creep": True}}
    if web:
        from so101_aimbot.game.aimcrane import GameSettings

        settings = GameSettings.from_config()
        if args.smooth:
            settings = settings.smooth()
            print(f"Smooth trial, game sensitivity {settings.sensitivity:g}, "
                  f"maximum slide {robot_config['max_slide_mm']:g} mm")
        if args.sensitivity:
            settings = replace(settings, sensitivity=float(args.sensitivity))
            print(f"Game sensitivity {settings.sensitivity:g} for this round")
        if args.canvas_width:
            settings = replace(settings, canvas_width=int(args.canvas_width))
        args.duration = float(settings.length_s) + 10.0
    recorder = BenchRecorder()
    arm = ArmController(config=robot_config)
    mouse = MouseController(arm, config=robot_config)
    pipeline: Pipeline | None = None
    session: Any = None
    calibration: Any = None
    page_result: dict[str, Any] = {}
    camera_factory: Callable[[], Any] = Camera
    capture: Any = None
    t0_unix_s: float | None = None

    try:
        mouse.connect()
        arm.home()

        def start_capture() -> None:
            nonlocal capture
            if args.record:
                from so101_aimbot.eval.trial_capture import TrialCapture

                capture = TrialCapture(run_dir / "video")
                capture.start()

        if web:
            from so101_aimbot.game.aimcrane import (
                AimCraneSession,
                calibration_for,
                perception_overrides,
            )
            from so101_aimbot.planning.calibrate import set_calibration_override

            wait_for_enter(
                "Robot homed. Press Enter to open AimCrane and play one round.\n"
                "Hands off the mouse and touchpad once the game opens; "
                "Escape or q stops the robot.",
                skip=args.yes,
            )
            start_capture()
            session = AimCraneSession(settings)
            canvas = session.open()
            calibration = calibration_for(settings, canvas.width, args.mouse_cpi)
            cpi_x = args.mouse_cpi_x or args.mouse_cpi
            cpi_y = args.mouse_cpi_y or args.mouse_cpi
            calibration = replace(
                calibration,
                px_per_mm_x=calibration.px_per_mm_x * cpi_x / args.mouse_cpi,
                px_per_mm_y=calibration.px_per_mm_y * cpi_y / args.mouse_cpi,
            )
            set_calibration_override(calibration)
            perception_config = {**perception_config, **perception_overrides()}
            region = canvas.region()
            camera_factory = lambda: Camera(  # noqa: E731
                source="display", config={"index": 0}, region=region
            )
            print(
                f"Canvas {canvas.width}x{canvas.height} at ({canvas.left}, {canvas.top}); "
                f"{calibration.px_per_mm_x:.2f} px/mm sideways ({cpi_x:g} CPI), "
                f"{calibration.px_per_mm_y:.2f} px/mm forward ({cpi_y:g} CPI)"
            )
        else:
            wait_for_enter("Robot homed. Press Enter to start (same as main.py).", skip=args.yes)
            start_capture()
            countdown(args.countdown)

        pipeline = Pipeline(
            mouse=mouse,
            perception_config=perception_config,
            robot_config=robot_config,
            actuate=True,
            event_callback=recorder.callback,
        )
        if capture is not None:
            capture.ensure_running()  # no trial without its videos
        if session is not None:
            session.arm()  # Start, then a click on the canvas for pointer lock
        recorder.started_at = time.perf_counter()
        t0_unix_s = recorder.started_at + wall_clock_offset()
        pipeline.start(camera_factory=camera_factory)
        deadline = recorder.started_at + max(args.duration, 0.1)

        quit_event = threading.Event()

        def on_quit_press(key: keyboard.Key | keyboard.KeyCode | None) -> None:
            if isinstance(key, keyboard.KeyCode) and key.char == "q":
                quit_event.set()

        listener = keyboard.Listener(on_press=on_quit_press)
        listener.start()
        if web:
            print("Playing. Escape or q stops the robot.")
        else:
            print(f"Recording {args.duration:.0f}s. Press q to stop the robot.")
        announced = False
        next_page_check = 0.0
        # Keep playing past the recording window, as main.py does, so the
        # benchmark never cuts the game short.
        while pipeline.running and not quit_event.is_set():
            now = time.perf_counter()
            if session is not None:
                # Pointer lock goes when the round ends or on Escape. Stop at
                # once so the arm does not click around the results page.
                if now >= next_page_check:
                    next_page_check = now + 0.1
                    if session.finished():
                        break
                if now >= deadline:
                    break
            elif not announced and now >= deadline:
                print(f"Recording done ({args.duration:.0f}s). Robot keeps playing; press q to stop.")
                announced = True
            time.sleep(0.02)
        listener.stop()
        pipeline.raise_if_failed()
    except KeyboardInterrupt:
        pass
    finally:
        duration_s = min(args.duration, recorder.elapsed_s())
        if pipeline is not None:
            pipeline.stop()
            pipeline.join(timeout=15.0)
        mouse.disconnect()
        arm.disconnect()
        if session is not None:
            try:
                run_dir.mkdir(parents=True, exist_ok=True)
                page_result = session.results(screenshot=str(run_dir / "aimcrane_result.png"))
            finally:
                session.close()
                from so101_aimbot.planning.calibrate import set_calibration_override

                set_calibration_override(None)
        if capture is not None:
            try:
                capture.stop()
            except Exception as exc:  # keep the run's logs even if a recorder misbehaves
                print(f"[capture] stopping failed: {exc}")

    # Only the first --duration seconds count toward the report.
    recorder.write_csvs(run_dir, until_s=duration_s)
    counter = getattr(mouse, "counter", None) or getattr(mouse, "last_counter", None)
    if counter is not None and hasattr(counter, "history"):
        # The arm mouse's raw counts and button events, on the perf_counter
        # clock the frame and click logs use (eval/miss_check.py).
        import csv as _csv

        with (run_dir / "counts.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = _csv.writer(handle)
            writer.writerow(["t_pc", "x", "y"])
            writer.writerows(counter.history())
        with (run_dir / "buttons.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = _csv.writer(handle)
            writer.writerow(["t_pc", "left"])
            writer.writerows(counter.buttons())
    meta: dict[str, Any] = {
        "run_id": run_id,
        "started": started.isoformat(timespec="seconds"),
        "duration_s": duration_s,
        "note": args.note,
        "source": "arm+aimcrane" if web else "arm",
        "smooth": args.smooth,
        "perception_config": {k: perception_config.get(k) for k in TRACKED_PERCEPTION_KEYS},
        "robot_config": {k: robot_config.get(k) for k in TRACKED_ROBOT_KEYS},
        "clock": {"t0_unix_s": t0_unix_s},
    }
    if getattr(mouse, "slack_enabled", False):
        # Where the slack model's learning ended: a starting point for robot.yaml.
        meta["slack_learned"] = {"width_mm": mouse.slack_width_mm, "gain": mouse.slack_gain,
                                 "relax_mm": mouse.slack.relax_mm}
        print(f"Slack model ended at width {mouse.slack_width_mm:.2f} mm, gain {mouse.slack_gain:.3f}")
    response = getattr(mouse, "response", None)
    if response is not None and hasattr(response, "fallbacks"):
        meta["response_net"] = {"solved": response.solved, "fallbacks": response.fallbacks}
        print(f"Travel net chose {response.solved} slides, lines {response.fallbacks}")
    if getattr(mouse, "count_device", ""):
        meta["count_feedback_learned"] = {"scale_x": mouse.count_scale_x, "lag_s": mouse.creep_lag_s,
                                          "stop_lag_s": mouse.stop_lag_s}
        meta["slack_learned_forward"] = (
            {"width_mm": mouse.forward_slack.width_mm, "gain": mouse.forward_slack.gain,
             "relax_mm": mouse.forward_slack.relax_mm}
            if mouse.forward_slack is not None else None
        )
        print(f"Count feedback ended at scale {mouse.count_scale_x:.3f}, coast lag "
              f"{1e3 * mouse.creep_lag_s:.0f} ms (creep) / {1e3 * mouse.stop_lag_s:.0f} ms (stop)")
    if capture is not None:
        meta["video"] = {
            name: {k: info.get(k) for k in ("device", "frames", "fps", "max_gap_ms")}
            for name, info in capture.summary.get("streams", {}).items()
        }
    if session is not None:
        meta["aimcrane"] = session.describe()
        meta["mouse_cpi"] = args.mouse_cpi
        meta["mouse_cpi_x"] = args.mouse_cpi_x or args.mouse_cpi
        meta["mouse_cpi_y"] = args.mouse_cpi_y or args.mouse_cpi
        if calibration is not None:
            meta["calibration"] = asdict(calibration)
        raw_text = page_result.pop("raw_text", "")
        game_result: dict[str, Any] = {
            "source": "aimcrane page",
            "duration_s": duration_s,
            **page_result,
            "hits_per_min": 60.0 * page_result.get("hits", 0.0) / max(duration_s, 1e-9),
            "results_text": raw_text,
        }
        if "accuracy_pct" in page_result:
            game_result["accuracy"] = page_result["accuracy_pct"] / 100.0
        (run_dir / "game.json").write_text(json.dumps(game_result, indent=2), encoding="utf-8")
        print(f"AimCrane result: {page_result or 'not found on the page'}")
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    summary, paths = build_report(run_dir)
    print()
    print(format_console(summary))
    print()
    for path in paths:
        print(f"Wrote {path}")
    print(f"Updated {run_dir.parent / 'runs_summary.csv'}")

    if capture is not None and not args.no_review:
        from so101_aimbot.eval.trial_review import build_review

        print()
        try:
            index = build_review(run_dir)
            print(f"Video review: {index}")
        except Exception as exc:  # the run and its videos are saved either way
            print(f"Review failed ({exc}); retry with: pixi run trial-review {run_dir}")


if __name__ == "__main__":
    main()
