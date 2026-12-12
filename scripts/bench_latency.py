"""End-to-end latency: from a target appearing on screen to perception reporting it.

bench-perception times each call (how long the grab takes, how long detection
takes). It cannot see how old a frame already is when the grab returns: a
webcam frame was exposed, encoded, sent over USB and queued before OpenCV hands
it over. This script measures the whole chain with a flash test:

  1. A full-screen window on --screen shows a Gridshot-like scene with no target.
  2. It switches to the same scene with one target and notes the time t0.
  3. The loop runs read_latest + Pipeline.perceive, as main.py does, until a
     target is reported at time t1. Latency = t1 - t0.

Latency is split into the last capture call, the last perceive call, and
"waiting": everything before that capture started (display refresh, camera
exposure and buffering, frames that came back without the target).

t0 is taken after imshow + waitKey return, so the screen's own refresh (up to
one frame plus compositor) is included in the measured latency.

    pixi run bench-latency                                   # screen capture
    pixi run bench-latency --source webcam --drain 0 1 8     # camera aimed at the screen

--capture-only skips the flash test and the screen: it times one read_latest
call per configuration after a pause the length of an arm move, for the screen
grab and for the webcam at each --drain. It runs with the screen locked.

    pixi run bench-latency --capture-only --drain 0 1 8
"""

from __future__ import annotations

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import cv2
import mss
import numpy as np

from so101_aimbot.config import REPO_ROOT, load_config
from so101_aimbot.eval.synthetic import render_gridshot_frame
from so101_aimbot.eval.timing import format_stats_table, summarize, write_rows_csv
from so101_aimbot.perception.camera import Camera
from so101_aimbot.pipeline import Pipeline

WINDOW = "bench-latency stimulus"


def main() -> None:
    args = _parse_args()
    if args.capture_only:
        _capture_only(args)
        return
    monitor = _monitor(args.screen)
    width, height = monitor["width"], monitor["height"]
    rng = np.random.default_rng(args.seed)
    # Detection sizes scale with frame height (reference 1080 p); so does the game.
    size = height / 1080.0
    blank = render_gridshot_frame(rng, width=width, height=height, n_targets=0).image
    stimuli = [
        render_gridshot_frame(rng, width=width, height=height, n_targets=1,
                              cursor_on_target_prob=0.0,
                              radius_range_px=(20.0 * size, 30.0 * size)).image
        for _ in range(8)
    ]

    perception_cfg = load_config("perception")
    if args.source == "display":
        # Detection on a straight screen grab, as with source: display.
        perception_cfg = {**perception_cfg, "perspective_warp": False}
    pipeline = Pipeline(perception_config=perception_cfg, robot_config={}, actuate=False)
    cam_cfg = load_config("camera")
    camera = Camera(
        source=args.source,
        index=args.index if args.index is not None else (
            args.screen if args.source == "display" else int(cam_cfg.get("index", 0))),
        config=cam_cfg,
    )
    drains = args.drain if args.source == "webcam" else [0]

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.moveWindow(WINDOW, monitor["left"], monitor["top"])
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    _show(blank, 1.0)

    rows: list[dict[str, Any]] = []
    try:
        if not _wait_until(camera, pipeline, drains[0], want_target=False, timeout_s=3.0):
            raise SystemExit(
                "the blank scene still reports a target: check that the capture sees "
                f"monitor {args.screen} and nothing else purple is in view")
        for trial in range(args.trials * len(drains)):
            drain = drains[trial % len(drains)]
            _show(blank, random.uniform(args.gap_s * 0.6, args.gap_s * 1.4))
            if not _wait_until(camera, pipeline, drain, want_target=False, timeout_s=2.0):
                print(f"trial {trial}: blank scene not seen, skipped")
                continue
            _show(stimuli[trial % len(stimuli)], 0.0)
            t0 = time.perf_counter()
            row = _poll_for_target(camera, pipeline, drain, t0, args.timeout_s)
            row.update(trial=trial, drain=drain)
            rows.append(row)
            if "latency" in row:
                print(f"trial {trial:3d} drain={drain}: {row['latency']:6.1f} ms "
                      f"({row['polls']} frame(s))")
            else:
                print(f"trial {trial:3d} drain={drain}: missed")
    finally:
        camera.release()
        cv2.destroyWindow(WINDOW)

    _report(args, rows, drains, width, height)


def _capture_only(args: argparse.Namespace) -> None:
    """Time read_latest alone, after a pause like the blocking move + click."""
    cam_cfg = load_config("camera")
    configs: dict[str, Any] = {}
    sources = [("display", [0]), ("webcam", args.drain)]
    for source, drains in sources:
        index = args.index if args.index is not None else (
            _primary_index() if source == "display" else int(cam_cfg.get("index", 0)))
        try:
            camera = Camera(source=source, index=index, config=cam_cfg)
        except RuntimeError as exc:
            print(f"{source}: skipped ({exc})")
            continue
        try:
            for _ in range(10):
                camera.read()
            for drain in drains:
                times = []
                for _ in range(args.trials):
                    time.sleep(args.pause_s)
                    start = time.perf_counter()
                    camera.read_latest(drain=drain)
                    times.append((time.perf_counter() - start) * 1000.0)
                label = "display" if source == "display" else f"webcam drain={drain}"
                stats = summarize(label, times)
                configs[label] = {"source": source, "drain": drain,
                                  "frame_size": [camera.width, camera.height],
                                  **stats.as_dict()}
                print(format_stats_table([stats]).splitlines()[-1])
        finally:
            camera.release()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "capture_cost.json"
    path.write_text(json.dumps({
        "created": time.strftime("%Y%m%d_%H%M%S"),
        "pause_s": args.pause_s,
        "trials": args.trials,
        "configs": configs,
    }, indent=2))
    print(f"summary: {path}")


def _primary_index() -> int:
    with mss.MSS() as sct:
        for i, mon in enumerate(sct.monitors[1:]):
            if mon.get("is_primary"):
                return i
    return 0


def _poll_for_target(camera: Camera, pipeline: Pipeline, drain: int, t0: float,
                     timeout_s: float) -> dict[str, Any]:
    polls = 0
    while time.perf_counter() - t0 < timeout_s:
        c0 = time.perf_counter()
        frame = camera.read_latest(drain=drain)
        c1 = time.perf_counter()
        _, result = pipeline.perceive(frame)
        c2 = time.perf_counter()
        polls += 1
        if result.targets:
            latency = (c2 - t0) * 1000.0
            capture = (c1 - c0) * 1000.0
            perceive = (c2 - c1) * 1000.0
            return {"latency": latency, "capture": capture, "perceive": perceive,
                    "waiting": latency - capture - perceive, "polls": polls}
    return {"polls": polls, "missed": True}


def _wait_until(camera: Camera, pipeline: Pipeline, drain: int, *, want_target: bool,
                timeout_s: float) -> bool:
    end = time.perf_counter() + timeout_s
    while time.perf_counter() < end:
        _, result = pipeline.perceive(camera.read_latest(drain=drain))
        if bool(result.targets) == want_target:
            return True
        cv2.waitKey(1)
    return False


def _show(image: np.ndarray, hold_s: float) -> None:
    cv2.imshow(WINDOW, image)
    cv2.waitKey(1)
    end = time.perf_counter() + hold_s
    while time.perf_counter() < end:
        cv2.waitKey(5)


def _monitor(index: int) -> dict[str, int]:
    with mss.MSS() as sct:
        physical = sct.monitors[1:]
        if not 0 <= index < len(physical):
            raise SystemExit(f"--screen {index} out of range ({len(physical)} monitor(s))")
        return dict(physical[index])


def _report(args: argparse.Namespace, rows: list[dict[str, Any]], drains: list[int],
            width: int, height: int) -> None:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"\nsource={args.source} stimulus={width}x{height} trials/config={args.trials}")
    configs: dict[str, Any] = {}
    for drain in drains:
        hit = [r for r in rows if r["drain"] == drain and "latency" in r]
        missed = sum(1 for r in rows if r["drain"] == drain and r.get("missed"))
        label = args.source if args.source == "display" else f"{args.source} drain={drain}"
        stats = [summarize(n, [r[n] for r in hit])
                 for n in ("waiting", "capture", "perceive", "latency")]
        print(f"\n--- {label} ({len(hit)} hits, {missed} missed) ---")
        print(format_stats_table(stats))
        configs[label] = {
            "source": args.source,
            "drain": drain,
            "hits": len(hit),
            "missed": missed,
            "polls_mean": (sum(r["polls"] for r in hit) / len(hit)) if hit else math.nan,
            "stages": [s.as_dict() for s in stats],
        }
    csv_path = write_rows_csv(args.out / f"latency_{args.source}_{stamp}.csv", rows)
    json_path = args.out / f"latency_{args.source}.json"
    json_path.write_text(json.dumps({
        "created": stamp,
        "source": args.source,
        "stimulus_size": [width, height],
        "opencv": cv2.__version__,
        "configs": configs,
    }, indent=2))
    print(f"\nper-trial rows: {csv_path}\nsummary: {json_path}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default="display", choices=["display", "webcam"])
    parser.add_argument("--screen", type=int, default=None,
                        help="monitor that shows the stimulus (default: the primary one)")
    parser.add_argument("--index", type=int, default=None,
                        help="capture index (default: --screen for display, camera.yaml for webcam)")
    parser.add_argument("--drain", type=int, nargs="+", default=[8],
                        help="webcam frames discarded by read_latest; compare e.g. 0 8")
    parser.add_argument("--trials", type=int, default=30, help="trials per configuration")
    parser.add_argument("--gap-s", type=float, default=0.5,
                        help="mean blank time between trials (randomised to spread the frame phase)")
    parser.add_argument("--timeout-s", type=float, default=2.0)
    parser.add_argument("--capture-only", action="store_true",
                        help="only time read_latest for the screen and the webcam (no stimulus)")
    parser.add_argument("--pause-s", type=float, default=0.3,
                        help="--capture-only: pause before each read, like a blocking move")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "outputs" / "bench")
    args = parser.parse_args()
    if args.screen is None:
        args.screen = _primary_index()
    return args


if __name__ == "__main__":
    main()
