"""Run a timed Gridshot session and record pipeline performance.

Writes ``outputs/bench/<run_id>/`` with per-frame, per-move and per-target
CSVs, ``summary.json``, ``report.md`` and figures, and appends one row to
``outputs/bench/runs_summary.csv`` for comparing runs.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from pynput import keyboard

from so101_aimbot.config import load_config
from so101_aimbot.control import ArmController, MouseController
from so101_aimbot.eval.recorder import DEFAULT_BENCH_DIR, BenchRecorder
from so101_aimbot.eval.report import build_report, format_console
from so101_aimbot.perception import Camera
from so101_aimbot.pipeline import Pipeline

# Config values that change benchmark results; saved with each run.
TRACKED_PERCEPTION_KEYS = [
    "frame_delay_s", "max_corrections", "stable_tol_px", "max_stable_frames",
    "respawn_wait_s", "click_radius_ratio", "detect_scale", "cursor_mode",
]
TRACKED_ROBOT_KEYS = ["click_within_px", "short_move_px", "short_move_gain", "motion", "virtual_click"]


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
    return parser.parse_args()


def wait_for_enter(prompt: str) -> None:
    print(prompt)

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

    perception_config = load_config("perception")
    robot_config = load_config("robot")
    recorder = BenchRecorder()
    arm = ArmController(config=robot_config)
    mouse = MouseController(arm, config=robot_config)
    pipeline: Pipeline | None = None

    try:
        mouse.connect()
        arm.home()
        wait_for_enter("Robot homed. Press Enter to start (same as main.py).")
        countdown(args.countdown)

        pipeline = Pipeline(
            mouse=mouse,
            perception_config=perception_config,
            robot_config=robot_config,
            actuate=True,
            event_callback=recorder.callback,
        )
        recorder.started_at = time.perf_counter()
        pipeline.start(camera_factory=Camera)
        deadline = recorder.started_at + max(args.duration, 0.1)

        quit_event = threading.Event()

        def on_quit_press(key: keyboard.Key | keyboard.KeyCode | None) -> None:
            if isinstance(key, keyboard.KeyCode) and key.char == "q":
                quit_event.set()

        listener = keyboard.Listener(on_press=on_quit_press)
        listener.start()
        print(f"Recording {args.duration:.0f}s. Press q to stop the robot.")
        announced = False
        # Keep playing past the recording window, as main.py does, so the
        # benchmark never cuts the game short.
        while pipeline.running and not quit_event.is_set():
            if not announced and time.perf_counter() >= deadline:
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
        arm.disconnect()

    # Only the first --duration seconds count toward the report.
    recorder.write_csvs(run_dir, until_s=duration_s)
    meta = {
        "run_id": run_id,
        "started": started.isoformat(timespec="seconds"),
        "duration_s": duration_s,
        "note": args.note,
        "perception_config": {k: perception_config.get(k) for k in TRACKED_PERCEPTION_KEYS},
        "robot_config": {k: robot_config.get(k) for k in TRACKED_ROBOT_KEYS},
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    summary, paths = build_report(run_dir)
    print()
    print(format_console(summary))
    print()
    for path in paths:
        print(f"Wrote {path}")
    print(f"Updated {run_dir.parent / 'runs_summary.csv'}")


if __name__ == "__main__":
    main()
