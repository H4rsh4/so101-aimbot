"""Play a timed Gridshot game in the simulator through the real pipeline.

Writes the same run folder as ``run_gridshot_bench`` (CSVs, ``meta.json``,
``summary.json``, ``report.md``, figures) under ``outputs/sim/`` plus
``game.json`` with the game's own count of hits and misses, which the arm
bench cannot see.

    pixi run sim --duration 30
    pixi run sim --show                      # live window (q stops early)
    pixi run sim --video                     # also save sim.mp4 in the run folder
    pixi run sim --game aimcrane --video     # the real AimCrane page, one round
    pixi run sim --gain-scale-x 1.2 --note "x gain 20% high"
    pixi run sim --robot motion.synchronization=time --perception respawn_wait_s=0.0
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import threading
import time
from dataclasses import asdict, fields, replace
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
from so101_aimbot.game.aimcrane import (
    TITLE,
    AimCraneSession,
    GameSettings,
    calibration_for,
    perception_overrides,
)
from so101_aimbot.perception import Camera
from so101_aimbot.pipeline import Pipeline
from so101_aimbot.planning.calibrate import set_calibration_override
from so101_aimbot.sim import virtual_mouse as vm
from so101_aimbot.sim.robot import SimDisplay, SimRobot
from so101_aimbot.sim.virtual_mouse import VirtualMouse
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
    parser.add_argument("--game", choices=["builtin", "aimcrane"], default="builtin",
                        help="builtin: the simulator's Gridshot. aimcrane: open the real page "
                             "(configs/aimcrane.yaml) and play one round with OS mouse input.")
    parser.add_argument("--mouse-cpi", type=float, default=800.0,
                        help="Counts per inch of the simulated mouse in --game aimcrane (default 800).")
    parser.add_argument("--canvas-width", type=int, default=None,
                        help="Game canvas width in physical pixels for --game aimcrane "
                             "(default: canvas_width in configs/aimcrane.yaml).")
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


class _Ticker(threading.Thread):
    """Advances the world every few ms so mouse output flows between serial calls."""

    def __init__(self, world: SimWorld, period_s: float = 0.002) -> None:
        super().__init__(name="sim-ticker", daemon=True)
        self.world = world
        self.period_s = period_s
        self.stop_event = threading.Event()

    def run(self) -> None:
        while not self.stop_event.wait(self.period_s):
            self.world.advance()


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
    game: str = "builtin",
    game_settings: GameSettings | None = None,
    mouse_cpi: float = 800.0,
) -> dict[str, Any]:
    """Play and return the game result (and write the run folder).

    ``game="builtin"`` plays the simulator's own Gridshot for ``duration_s``.
    ``game="aimcrane"`` opens the real page, sets it up from
    ``configs/aimcrane.yaml``, computes the planner's scales, and plays one
    round with the simulated arm's mouse sent as OS input; ``duration_s`` is
    then only a safety limit and the official score is read from the page.
    """
    if game not in ("builtin", "aimcrane"):
        raise ValueError(f"unknown game {game!r}")
    web = game == "aimcrane"
    if web and show:
        raise ValueError("--show would take focus from the game; use --video with --game aimcrane")

    session: AimCraneSession | None = None
    virtual: VirtualMouse | None = None
    calibration = None
    camera_factory: Any
    if web:
        settings = game_settings or GameSettings.from_config()
        session = AimCraneSession(settings)
        canvas = session.open()
        calibration = calibration_for(settings, canvas.width, mouse_cpi)
        set_calibration_override(calibration)
        perception_config = {**perception_config, **perception_overrides()}
        virtual = VirtualMouse(mouse_cpi)
        region = canvas.region()
        camera_factory = lambda: Camera(source="display", config={"index": 0}, region=region)  # noqa: E731

    world = SimWorld(sim_config, robot_config, mouse=virtual)
    arm = ArmController(robot_config, robot=SimRobot(world))
    mouse = MouseController(arm, config=robot_config)
    ticker = _Ticker(world) if web else None
    recorder = BenchRecorder()
    pipeline: Pipeline | None = None
    viewer: SimViewer | None = None
    page_result: dict[str, Any] = {}
    started = datetime.now()
    try:
        mouse.connect()
        arm.home()
        world.game.stats.hits = world.game.stats.misses = 0
        world.game.stats.clicks.clear()
        if not web:
            camera_factory = lambda: SimDisplay(world)  # noqa: E731
        pipeline = Pipeline(
            mouse=mouse,
            perception_config=perception_config,
            robot_config=robot_config,
            actuate=True,
            event_callback=recorder.callback,
        )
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
        if session is not None:
            session.arm()
        if ticker is not None:
            ticker.start()
        recorder.started_at = time.perf_counter()
        pipeline.start(camera_factory=camera_factory)
        deadline = recorder.started_at + duration_s
        next_page_check = 0.0
        while pipeline.running and time.perf_counter() < deadline:
            if viewer is not None:
                viewer.tick()
                if viewer.quit_requested:
                    break
            if session is not None and time.perf_counter() >= next_page_check:
                next_page_check = time.perf_counter() + 0.1
                if virtual is not None and not virtual.enabled:
                    break  # the cursor showed: the round ended or focus moved
                if session.finished():
                    break
            time.sleep(0.003 if viewer is not None else 0.01)
        duration_s = time.perf_counter() - recorder.started_at if web else min(
            duration_s, time.perf_counter() - recorder.started_at
        )
        pipeline.raise_if_failed()
    finally:
        if virtual is not None:
            virtual.disable()
        if pipeline is not None:
            pipeline.stop()
            pipeline.join(timeout=15.0)
        if ticker is not None:
            ticker.stop_event.set()
        arm.disconnect()
        if viewer is not None:
            viewer.close()
        if session is not None:
            try:
                shot = None
                if run_dir is not None:
                    run_dir.mkdir(parents=True, exist_ok=True)
                    shot = str(run_dir / "aimcrane_result.png")
                page_result = session.results(screenshot=shot)
                if session.locked():
                    vm.bring_window_to_front(TITLE)
                    vm.press_escape()
            finally:
                session.close()
                set_calibration_override(None)

    if web:
        raw_text = page_result.pop("raw_text", "")
        game_result: dict[str, Any] = {
            "source": "aimcrane page",
            "duration_s": duration_s,
            **page_result,
            "clicks_sent": virtual.clicks if virtual else 0,
            "hits_per_min": 60.0 * page_result.get("hits", 0.0) / max(duration_s, 1e-9),
            "lifted_ms": world.lifted_steps * sim_config.step_s * 1e3,
            "viewer": "video" if video else "off",
            "results_text": raw_text,
        }
        if "accuracy_pct" in page_result:
            game_result["accuracy"] = page_result["accuracy_pct"] / 100.0
    else:
        stats = world.game.stats
        in_window = [hit for t, hit in stats.clicks if t - recorder.started_at <= duration_s]
        game_result = {
            "source": "simulator",
            "duration_s": duration_s,
            "hits": sum(in_window),
            "misses": len(in_window) - sum(in_window),
            "accuracy": (sum(in_window) / len(in_window)) if in_window else 0.0,
            "hits_per_min": 60.0 * sum(in_window) / duration_s,
            "lifted_ms": world.lifted_steps * sim_config.step_s * 1e3,
            "viewer": "window" if show else ("video" if video else "off"),
        }
    if run_dir is None:
        return game_result

    recorder.write_csvs(run_dir, until_s=duration_s)
    meta = {
        "run_id": run_dir.name,
        "started": started.isoformat(timespec="seconds"),
        "duration_s": duration_s,
        "note": note,
        "source": "sim" if not web else "sim+aimcrane",
        "game": game,
        "sim_config": sim_config.as_dict(),
        "perception_config": {k: perception_config.get(k) for k in TRACKED_PERCEPTION_KEYS},
        "robot_config": {k: robot_config.get(k) for k in TRACKED_ROBOT_KEYS},
    }
    if session is not None and calibration is not None:
        meta["aimcrane"] = session.describe()
        meta["mouse_cpi"] = mouse_cpi
        meta["calibration"] = asdict(calibration)
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (run_dir / "game.json").write_text(json.dumps(game_result, indent=2), encoding="utf-8")
    if report:
        summary, _ = build_report(run_dir)
        print(format_console(summary))
    return game_result


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    # The simulated arm has no sideways slack unless --lateral-slack-mm adds
    # it, so the real rig's compensation is off unless --robot sets it, e.g.
    # --robot lateral_slack.width_mm=6 or --robot lateral_deadband_mm.reverse=9.
    robot_config = {
        **load_config("robot"),
        "lateral_deadband_mm": {"same": 0.0, "reverse": 0.0},
        "lateral_slack": {},
        "forward_slack": None,
        "response_model": None,
        # The simulated arm's mouse is not a Windows device.
        "count_feedback": None,
    }
    robot_config = apply_overrides(robot_config, args.robot)
    perception_config = apply_overrides(dict(load_config("perception")), args.perception)
    run_dir = args.output_dir.resolve() / datetime.now().strftime("%Y%m%d_%H%M%S")
    web = args.game == "aimcrane"
    game = run(
        duration_s=args.duration if not web else max(args.duration, 75.0),
        sim_config=sim_config_from_args(args),
        robot_config=robot_config,
        perception_config=perception_config,
        run_dir=run_dir,
        note=args.note,
        report=not args.no_report,
        show=args.show,
        video=args.video,
        view_fps=args.view_fps,
        game=args.game,
        game_settings=(
            replace(GameSettings.from_config(), canvas_width=args.canvas_width)
            if web and args.canvas_width else None
        ),
        mouse_cpi=args.mouse_cpi,
    )
    print()
    if web:
        print(
            f"AimCrane result: score {game.get('score', float('nan')):.0f}, "
            f"{game.get('hits', 0):.0f} hits, {game.get('misses', 0):.0f} misses, "
            f"accuracy {game.get('accuracy_pct', float('nan')):.0f}%, "
            f"per hit {game.get('per_hit_ms', float('nan')):.0f} ms"
        )
    else:
        print(
            f"Game (simulator's own count): {game['hits']} hits, {game['misses']} misses, "
            f"{100 * game['accuracy']:.0f}% accuracy, {game['hits_per_min']:.0f} hits/min"
        )
    print(f"Wrote {run_dir}")
    if args.video:
        print(f"Video: {run_dir / 'sim.mp4'}")


if __name__ == "__main__":
    main()
