"""Time each perception stage, without the arm.

Sources:
  synthetic   generated Gridshot-like frames with known answers (default;
              no game, camera or arm needed); also scores detection
  display     capture a monitor, as main.py does with source: display. Open
              Gridshot on that monitor and start a round during the countdown
  webcam      the screen camera (read_latest drains the driver queue, as main.py)
  clip        a recording (configs/camera.yaml clip_path, or --clip)
  frames      a folder of PNGs saved earlier with --save-frames

Stages match Pipeline.perceive + plan: capture, (resize), (warp),
detect_targets, detect_cursor, select, plan. --scales runs detection on
downscaled frames too and compares the answers with full resolution.

    pixi run bench-perception
    pixi run bench-perception --source display --delay 5 --save-frames 20
    pixi run bench-perception --source frames --frames-dir outputs/bench/frames_<stamp> --scales 1 0.5
"""

from __future__ import annotations

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import json
import math
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from so101_aimbot.config import REPO_ROOT, load_config
from so101_aimbot.eval.synthetic import SyntheticFrame, render_gridshot_frame
from so101_aimbot.eval.timing import (
    StageTimer,
    format_stats_table,
    percentile,
    summarize,
    write_rows_csv,
)
from so101_aimbot.perception.detect import _scene_is_game, detect_cursor, detect_targets
from so101_aimbot.perception.preprocess import find_game_corners, warp_game_region
from so101_aimbot.perception.select import select_nearest_target
from so101_aimbot.pipeline import Pipeline
from so101_aimbot.planning.trajectory import plan_mouse_command
from so101_aimbot.types import CursorState, Target


def main() -> None:
    args = _parse_args()
    perception_cfg = load_config("perception")
    if args.source in ("synthetic", "frames"):
        perception_cfg = {**perception_cfg, "perspective_warp": False}
    warp = bool(perception_cfg.get("perspective_warp", True))
    scales = sorted(set(args.scales), reverse=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    args.out.mkdir(parents=True, exist_ok=True)
    save_dir = args.out / f"frames_{stamp}" if args.save_frames else None

    if args.delay > 0:
        for remaining in range(int(args.delay), 0, -1):
            print(f"capturing in {remaining}s - switch to the game now", flush=True)
            time.sleep(1.0)

    timers = {scale: StageTimer() for scale in scales}
    reference = StageTimer()
    pipeline = Pipeline(perception_config=perception_cfg, robot_config={}, actuate=False)
    quality: dict[float, list[dict[str, float]]] = {scale: [] for scale in scales}
    move_mm: list[float] = []
    game_frames = 0
    corners = None
    frame_shape: tuple[int, ...] | None = None
    total = args.warmup + args.frames

    frames = _frames(args)
    for index in range(total):
        try:
            capture_ms, frame, truth = next(frames)
        except StopIteration:
            break
        measuring = index >= args.warmup
        frame_shape = frame.shape
        # Spread saved frames over the whole run, not just its first seconds.
        save_step = max(1, args.frames // max(1, args.save_frames))
        n = index - args.warmup
        if save_dir is not None and measuring and n % save_step == 0 and n // save_step < args.save_frames:
            save_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(save_dir / f"{n:04d}.png"), frame)

        is_game = _scene_is_game(frame, perception_cfg)
        if warp and corners is None:
            corners = find_game_corners(frame, config=perception_cfg)

        full_answer: tuple[list[Target], CursorState | None] | None = None
        for scale in scales:
            timer = timers[scale]
            if capture_ms is not None:
                timer.add("capture", capture_ms)
            work = frame
            if warp and corners is not None:
                with timer.stage("warp"):
                    size = (
                        int(perception_cfg.get("warp_width", 960)),
                        int(perception_cfg.get("warp_height", 540)),
                    )
                    work = warp_game_region(frame, corners, size=size)
            if scale != 1.0:
                with timer.stage("resize"):
                    work = cv2.resize(work, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            with timer.stage("detect_targets"):
                targets = detect_targets(work, config=perception_cfg)
            with timer.stage("detect_cursor"):
                cursor = detect_cursor(work, config=perception_cfg)
            # Back to full-resolution pixels, which is what the planner expects.
            targets = [
                Target(t.x / scale, t.y / scale, t.confidence, t.radius_px / scale)
                for t in targets
            ]
            if cursor is not None:
                cursor = CursorState(cursor.x / scale, cursor.y / scale)
            with timer.stage("select"):
                selected = select_nearest_target(targets, cursor)
            with timer.stage("plan"):
                command = plan_mouse_command(cursor, selected)

            row_extra = {"frame": index, "game_scene": is_game, "targets": len(targets),
                          "cursor_found": cursor is not None}
            if measuring:
                timer.lap(row_extra)
                if full_answer is None:
                    full_answer = (targets, cursor)
                    if command is not None:
                        move_mm.append(math.hypot(command.dx, command.dy))
                # Without ground truth, only compare scales on frames that show
                # targets: on other dark screens the crosshair search latches
                # onto arbitrary features and the comparison means nothing.
                if truth is not None or full_answer[0]:
                    quality[scale].append(_score(targets, cursor, truth, full_answer))
            else:
                timer.lap()  # discard warm-up below

        if measuring:
            game_frames += int(is_game)
            with reference.stage("Pipeline.perceive+plan"):
                _, result = pipeline.perceive(frame)
                pipeline.plan_perception(result)
            reference.lap()

    for scale in scales:
        timers[scale].rows = [r for r in timers[scale].rows if "frame" in r]

    measured = len(reference.rows)
    if measured == 0:
        raise SystemExit("no frames were measured")
    _report(args, scales, timers, reference, quality, move_mm, game_frames, measured,
            frame_shape, warp, stamp, save_dir)


def _frames(args: argparse.Namespace) -> Iterator[tuple[float | None, np.ndarray, SyntheticFrame | None]]:
    """Yield (capture_ms or None, frame, ground truth or None)."""
    if args.source == "synthetic":
        rng = np.random.default_rng(args.seed)
        while True:
            synth = render_gridshot_frame(rng)
            yield None, synth.image, synth
    elif args.source == "frames":
        if args.frames_dir is None:
            raise SystemExit("--source frames needs --frames-dir")
        paths = sorted(Path(args.frames_dir).glob("*.png"))
        if not paths:
            raise SystemExit(f"no PNGs in {args.frames_dir}")
        images = [cv2.imread(str(p)) for p in paths]
        while True:
            for image in images:
                yield None, image, None
    else:
        from so101_aimbot.perception.camera import Camera

        cam_cfg = load_config("camera")
        camera = Camera(
            source=args.source,
            index=args.index if args.index is not None else int(cam_cfg.get("index", 0)),
            clip_path=args.clip,
            config=cam_cfg,
        )
        try:
            while True:
                start = time.perf_counter()
                frame = camera.read_latest()
                yield (time.perf_counter() - start) * 1000.0, frame, None
        finally:
            camera.release()


def _score(
    targets: list[Target],
    cursor: CursorState | None,
    truth: SyntheticFrame | None,
    full: tuple[list[Target], CursorState | None],
) -> dict[str, float]:
    """Detection quality against ground truth, or agreement with full resolution."""
    if truth is not None:
        ref_targets = [(t.x, t.y, t.radius_px) for t in truth.targets]
        ref_cursor: tuple[float, float] | None = truth.cursor
    else:
        ref_targets = [(t.x, t.y, max(t.radius_px, 8.0)) for t in full[0]]
        ref_cursor = (full[1].x, full[1].y) if full[1] is not None else None

    used: set[int] = set()
    errors: list[float] = []
    for rx, ry, rr in ref_targets:
        best: tuple[float, int] | None = None
        for j, t in enumerate(targets):
            err = math.hypot(t.x - rx, t.y - ry)
            if j not in used and err <= rr and (best is None or err < best[0]):
                best = (err, j)
        if best is not None:
            used.add(best[1])
            errors.append(best[0])
    cursor_err = math.nan
    if cursor is not None and ref_cursor is not None:
        cursor_err = math.hypot(cursor.x - ref_cursor[0], cursor.y - ref_cursor[1])
    return {
        "ref_targets": len(ref_targets),
        "matched": len(errors),
        "extra": len(targets) - len(used),
        "pos_err_px": float(np.mean(errors)) if errors else math.nan,
        "cursor_ref": ref_cursor is not None,
        "cursor_found": cursor is not None,
        "cursor_err_px": cursor_err,
    }


def _report(
    args: argparse.Namespace,
    scales: list[float],
    timers: dict[float, StageTimer],
    reference: StageTimer,
    quality: dict[float, list[dict[str, float]]],
    move_mm: list[float],
    game_frames: int,
    measured: int,
    frame_shape: tuple[int, ...] | None,
    warp: bool,
    stamp: str,
    save_dir: Path | None,
) -> None:
    height, width = (frame_shape or (0, 0))[:2]
    print(
        f"\nsource={args.source}  frame={width}x{height}  frames={measured} "
        f"(+{args.warmup} warm-up)  perspective_warp={warp}  "
        f"opencv={cv2.__version__} threads={cv2.getNumThreads()}"
    )
    if game_frames < 0.5 * measured:
        print(
            f"WARNING: only {game_frames}/{measured} frames looked like the game. "
            "Detection exits early on other scenes, so these times are too low. "
            "Put Gridshot on that screen mid-round and rerun."
        )

    summary: dict[str, Any] = {
        "created": stamp,
        "source": args.source,
        "frame_size": [width, height],
        "frames": measured,
        "game_frames": game_frames,
        "perspective_warp": warp,
        "opencv": cv2.__version__,
        "cpu_count": os.cpu_count(),
        "scales": {},
    }
    rows: list[dict[str, Any]] = []
    for scale in scales:
        timer = timers[scale]
        for row in timer.rows:
            row["total"] = sum(row[name] for name in timer.stage_names if name in row)
        stats = [*timer.summary(), summarize("total", [r["total"] for r in timer.rows])]
        q = _quality_summary(quality[scale])
        print(f"\n--- scale {scale:g} ({int(width * scale)}x{int(height * scale)}) ---")
        print(format_stats_table(stats))
        print(_quality_line(q, args.source == "synthetic", scale))
        summary["scales"][str(scale)] = {
            "stages": [s.as_dict() for s in stats],
            "total_p50_ms": stats[-1].p50_ms,
            "total_p95_ms": stats[-1].p95_ms,
            "quality": q,
        }
        rows += [{"scale": scale, **r} for r in timer.rows]

    ref = reference.summary()[0]
    print(
        f"\nreference: Pipeline.perceive + plan on the full frame, "
        f"p50 {ref.p50_ms:.1f} ms (stage sum excluding capture should be close)"
    )
    summary["reference_pipeline_p50_ms"] = ref.p50_ms
    if move_mm:
        summary["move_mm"] = {
            "n": len(move_mm),
            "p50": percentile(move_mm, 50),
            "p90": percentile(move_mm, 90),
        }
        print(
            f"planned pad move to the nearest target: p50 {percentile(move_mm, 50):.1f} mm, "
            f"p90 {percentile(move_mm, 90):.1f} mm (n={len(move_mm)})"
        )
    csv_path = write_rows_csv(args.out / f"perception_{stamp}.csv", rows)
    json_path = args.out / "perception_summary.json"
    json_path.write_text(json.dumps(summary, indent=2))
    print(f"\nper-frame rows: {csv_path}")
    print(f"summary for bench-budget: {json_path}")
    if save_dir is not None:
        print(f"saved frames: {save_dir}")


def _quality_summary(rows: list[dict[str, float]]) -> dict[str, float]:
    ref_targets = sum(r["ref_targets"] for r in rows)
    matched = sum(r["matched"] for r in rows)
    pos = [r["pos_err_px"] for r in rows if not math.isnan(r["pos_err_px"])]
    cursor_rows = [r for r in rows if r["cursor_ref"]]
    cursor_err = [r["cursor_err_px"] for r in cursor_rows if not math.isnan(r["cursor_err_px"])]
    return {
        "target_recall": matched / ref_targets if ref_targets else math.nan,
        "extra_targets_per_frame": sum(r["extra"] for r in rows) / len(rows) if rows else math.nan,
        "target_pos_err_px_p50": percentile(pos, 50),
        "cursor_found_rate": (
            sum(r["cursor_found"] for r in cursor_rows) / len(cursor_rows)
            if cursor_rows else math.nan
        ),
        "cursor_err_px_p50": percentile(cursor_err, 50),
    }


def _quality_line(q: dict[str, float], has_truth: bool, scale: float) -> str:
    if not has_truth and scale == 1.0:
        return "(no ground truth for this source; lower scales are compared with this one)"
    against = "vs ground truth" if has_truth else "vs full resolution"
    return (
        f"{against}: targets found {q['target_recall']:.0%}, "
        f"extra {q['extra_targets_per_frame']:.2f}/frame, "
        f"centre error p50 {q['target_pos_err_px_p50']:.1f} px; "
        f"crosshair found {q['cursor_found_rate']:.0%}, error p50 {q['cursor_err_px_p50']:.1f} px"
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--source", default="synthetic",
                        choices=["synthetic", "display", "webcam", "clip", "frames"])
    parser.add_argument("--index", type=int, default=None, help="monitor or webcam index")
    parser.add_argument("--clip", type=Path, default=None)
    parser.add_argument("--frames-dir", type=Path, default=None)
    parser.add_argument("--frames", type=int, default=150, help="frames to measure")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--scales", type=float, nargs="+", default=[1.0],
                        help="detection scales to compare, e.g. 1 0.5")
    parser.add_argument("--delay", type=float, default=None,
                        help="seconds before capture (default 5 for display/webcam)")
    parser.add_argument("--save-frames", type=int, default=0,
                        help="save N measured frames, evenly spaced over the run, as PNG")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "outputs" / "bench")
    args = parser.parse_args()
    if args.delay is None:
        args.delay = 5.0 if args.source in ("display", "webcam") else 0.0
    if 1.0 not in args.scales:
        args.scales = [1.0, *args.scales]
    return args


if __name__ == "__main__":
    main()
