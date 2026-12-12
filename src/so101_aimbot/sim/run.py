"""Play a timed Gridshot game in the simulator through the real pipeline.

Writes the same run folder as ``run_gridshot_bench`` (CSVs, ``meta.json``,
``summary.json``, ``report.md``, figures) under ``outputs/sim/`` plus
``game.json`` with the game's own count of hits and misses, which the arm
bench cannot see.

    pixi run sim --duration 30
    pixi run sim --show                      # live window (q stops early)
    pixi run sim --video                     # also save sim.mp4 in the run folder
    pixi run sim --gain-scale-x 1.2 --note "x gain 20% high"
    pixi run sim --robot motion.synchronization=time --perception respawn_wait_s=0.0
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from dataclasses import fields
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from so101_aimbot.config import REPO_ROOT, load_config
from so101_aimbot.control import ArmController, MouseController
from so101_aimbot.eval.recorder import BenchRecorder
from so101_aimbot.eval.report import build_report, format_console
from so101_aimbot.eval.run_gridshot_bench import TRACKED_PERCEPTION_KEYS, TRACKED_ROBOT_KEYS
from so101_aimbot.pipeline import Pipeline
from so101_aimbot.sim.robot import SimDisplay, SimRobot
from so101_aimbot.sim.viewer import SimViewer
from so101_aimbot.sim.world import SimConfig, SimWorld

DEFAULT_SIM_DIR = REPO_ROOT / "outputs" / "sim"


def apply_overrides(config: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Return a copy with ``dotted.key=value`` overrides; values parse as YAML."""
    result = copy.deepcopy(config)
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"override must look like key=value, got {item!r}")
        node = result
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simulated Gridshot run through the real pipeline.")
    parser.add_argument("--duration", type=float, default=30.0, help="Seconds to play (default 30).")
    parser.add_argument("--note", default="", help="Free-text note saved with the run.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_SIM_DIR)
    parser.add_argument("--robot", action="append", default=[], metavar="KEY=VALUE",
                        help="Override configs/robot.yaml, e.g. motion.synchronization=time.")
    parser.add_argument("--perception", action="append", default=[], metavar="KEY=VALUE",
                        help="Override configs/perception.yaml, e.g. respawn_wait_s=0.")
    parser.add_argument("--no-report", action="store_true", help="Skip figures and report.md.")
    parser.add_argument("--show", action="store_true",
                        help="Open a live window of the game, pad and arm (q stops early).")
    parser.add_argument("--video", action="store_true", help="Save sim.mp4 in the run folder.")
    parser.add_argument("--view-fps", type=float, default=30.0, help="Viewer frame rate (default 30).")
    sim = parser.add_argument_group("simulator (see so101_aimbot/sim/world.py)")
    for f in fields(SimConfig):
        flag = "--" + f.name.replace("_", "-")
        kind = {"int": int, "float": float}.get(str(f.type).split(" ")[0], float)
        sim.add_argument(flag, dest=f"sim_{f.name}", type=kind, default=None)
    return parser.parse_args(argv)


def sim_config_from_args(args: argparse.Namespace) -> SimConfig:
    cfg = SimConfig()
    for f in fields(SimConfig):
        value = getattr(args, f"sim_{f.name}")
        if value is not None:
            setattr(cfg, f.name, value)
    return cfg


def run(
    *,
    duration_s: float,
    sim_config: SimConfig,
    robot_config: dict[str, Any],
    perception_config: dict[str, Any],
    run_dir: Path | None,
    note: str = "",
    report: bool = True,
    show: bool = False,
    video: bool = False,
    view_fps: float = 30.0,
) -> dict[str, Any]:
    """Play for ``duration_s`` and return the game result (and write the run)."""
    world = SimWorld(sim_config, robot_config)
    arm = ArmController(robot_config, robot=SimRobot(world))
    mouse = MouseController(arm, config=robot_config)
    mouse.connect()
    arm.home()
    world.game.stats.hits = world.game.stats.misses = 0
    world.game.stats.clicks.clear()

    recorder = BenchRecorder()
    pipeline = Pipeline(
        mouse=mouse,
        perception_config=perception_config,
        robot_config=robot_config,
        actuate=True,
        event_callback=recorder.callback,
    )
    viewer: SimViewer | None = None
    if show or video:
        if video and run_dir is not None:
            run_dir.mkdir(parents=True, exist_ok=True)
        viewer = SimViewer(
            world,
            pipeline,
            robot_config,
            show=show,
            video_path=run_dir / "sim.mp4" if video and run_dir is not None else None,
            fps=view_fps,
        )
    started = datetime.now()
    recorder.started_at = time.perf_counter()
    pipeline.start(camera_factory=lambda: SimDisplay(world))
    deadline = recorder.started_at + duration_s
    try:
        while pipeline.running and time.perf_counter() < deadline:
            if viewer is None:
                time.sleep(0.02)
                continue
            viewer.tick()
            if viewer.quit_requested:
                duration_s = time.perf_counter() - recorder.started_at
                break
            time.sleep(0.003)
        pipeline.raise_if_failed()
    finally:
        pipeline.stop()
        pipeline.join(timeout=15.0)
        arm.disconnect()
        if viewer is not None:
            viewer.close()

    stats = world.game.stats
    in_window = [hit for t, hit in stats.clicks if t - recorder.started_at <= duration_s]
    game = {
        "duration_s": duration_s,
        "hits": sum(in_window),
        "misses": len(in_window) - sum(in_window),
        "accuracy": (sum(in_window) / len(in_window)) if in_window else 0.0,
        "hits_per_min": 60.0 * sum(in_window) / duration_s,
        "lifted_ms": world.lifted_steps * sim_config.step_s * 1e3,
        "viewer": "window" if show else ("video" if video else "off"),
    }
    if run_dir is None:
        return game

    recorder.write_csvs(run_dir, until_s=duration_s)
    meta = {
        "run_id": run_dir.name,
        "started": started.isoformat(timespec="seconds"),
        "duration_s": duration_s,
        "note": note,
        "source": "sim",
        "sim_config": sim_config.as_dict(),
        "perception_config": {k: perception_config.get(k) for k in TRACKED_PERCEPTION_KEYS},
        "robot_config": {k: robot_config.get(k) for k in TRACKED_ROBOT_KEYS},
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (run_dir / "game.json").write_text(json.dumps(game, indent=2), encoding="utf-8")
    if report:
        summary, _ = build_report(run_dir)
        print(format_console(summary))
    return game


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    robot_config = apply_overrides(dict(load_config("robot")), args.robot)
    perception_config = apply_overrides(dict(load_config("perception")), args.perception)
    run_dir = args.output_dir.resolve() / datetime.now().strftime("%Y%m%d_%H%M%S")
    game = run(
        duration_s=args.duration,
        sim_config=sim_config_from_args(args),
        robot_config=robot_config,
        perception_config=perception_config,
        run_dir=run_dir,
        note=args.note,
        report=not args.no_report,
        show=args.show,
        video=args.video,
        view_fps=args.view_fps,
    )
    print()
    print(
        f"Game (simulator's own count): {game['hits']} hits, {game['misses']} misses, "
        f"{100 * game['accuracy']:.0f}% accuracy, {game['hits_per_min']:.0f} hits/min"
    )
    print(f"Wrote {run_dir}")
    if args.video:
        print(f"Video: {run_dir / 'sim.mp4'}")


if __name__ == "__main__":
    main()
