from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest

from so101_aimbot.config import load_config
from so101_aimbot.control.arm import ArmController
from so101_aimbot.control.mouse import MouseController
from so101_aimbot.pipeline import Pipeline
from so101_aimbot.planning.calibrate import center_equivalent_px, load_mouse_calibration
from so101_aimbot.sim.robot import SimDisplay, SimRobot
from so101_aimbot.sim.run import apply_overrides, run
from so101_aimbot.sim.world import GridshotGame, SimConfig, SimWorld


def _robot_config() -> dict[str, object]:
    return {**load_config("robot"), "lateral_deadband_mm": {"same": 0.0, "reverse": 0.0}, "lateral_slack": {},
            "forward_slack": None, "count_feedback": None, "response_model": None}


def test_planner_perspective_model_centres_any_grid_target() -> None:
    cfg = SimConfig()
    game = GridshotGame(cfg, np.random.default_rng(0))
    centre = np.array([cfg.width / 2.0, cfg.height / 2.0])
    for cell in range(len(game.cells)):
        game.yaw = game.pitch = 0.0
        (x, y, radius), = game.project(0.0, 0.0, [cell])
        yaw_px, pitch_px = center_equivalent_px(x - centre[0], y - centre[1], game.focal_px)
        game.turn(yaw_px / game.focal_px, pitch_px / game.focal_px)
        (x2, y2, _), = game.project(game.yaw, game.pitch, [cell])
        assert (x2, y2) == pytest.approx(tuple(centre), abs=1e-6)
        assert radius == pytest.approx(cfg.target_radius_px, rel=0.1)


def test_click_hits_only_under_the_crosshair_and_respawns_later() -> None:
    cfg = SimConfig(respawn_delay_s=0.05)
    game = GridshotGame(cfg, np.random.default_rng(1))
    assert not game.click(0.0)  # starts between targets
    cell = game.active[0]
    (x, y, _), = game.project(0.0, 0.0, [cell])
    yaw_px, pitch_px = center_equivalent_px(x - cfg.width / 2, y - cfg.height / 2, game.focal_px)
    game.turn(yaw_px / game.focal_px, pitch_px / game.focal_px)

    assert game.click(1.0)
    assert cell not in game.active and len(game.active) == cfg.n_targets - 1
    assert not game.spawn_due(1.04)
    assert game.spawn_due(1.05) and len(game.active) == cfg.n_targets
    assert (game.stats.hits, game.stats.misses) == (1, 1)


@pytest.mark.parametrize(("forward_mm", "left_mm"), [(0.0, -10.0), (-12.0, 0.0)])
def test_mouse_moves_turn_the_view_as_the_planner_expects(forward_mm: float, left_mm: float) -> None:
    world = SimWorld(SimConfig(lift_off_mm=None, servo_deadband_deg=0.0), _robot_config())
    arm = ArmController(_robot_config(), robot=SimRobot(world))
    mouse = MouseController(arm, config=_robot_config())
    mouse.connect()

    mouse.move_mouse_mm(forward_mm, left_mm)
    world.advance()

    cal = load_mouse_calibration()
    turned = np.array([world.game.yaw, world.game.pitch]) * world.game.focal_px
    expected = np.array([-left_mm * cal.px_per_mm_x, -forward_mm * cal.px_per_mm_y])
    assert np.linalg.norm(turned - expected) <= 0.05 * np.linalg.norm(expected)
    assert mouse.last_settle_error_mm is not None


def test_real_perception_finds_simulated_targets() -> None:
    world = SimWorld(SimConfig(), _robot_config())
    frame = SimDisplay(world).render(world.t)
    _, perception = Pipeline(perception_config=dict(load_config("perception")), robot_config={}).perceive(frame)
    truth = world.seen_at(world.t)
    assert len(perception.targets) == len(truth)
    for x, y, _ in truth:
        nearest = min(math.hypot(t.x - x, t.y - y) for t in perception.targets)
        assert nearest < 5.0


def test_overrides_set_nested_keys_without_touching_the_original() -> None:
    base = {"motion": {"synchronization": "phase", "dt_s": 0.01}, "port": "COM8"}
    out = apply_overrides(base, ["motion.synchronization=time", "short_move_gain=1.0"])
    assert out["motion"] == {"synchronization": "time", "dt_s": 0.01}
    assert out["short_move_gain"] == 1.0
    assert base["motion"]["synchronization"] == "phase"
    with pytest.raises(ValueError):
        apply_overrides(base, ["no_equals_sign"])


def test_short_simulated_game_hits_targets_and_logs_signed_moves(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    game = run(
        duration_s=4.0,
        sim_config=SimConfig(seed=2),
        robot_config=_robot_config(),
        perception_config=dict(load_config("perception")),
        run_dir=run_dir,
        report=False,
    )

    assert game["hits"] >= 3
    assert game["misses"] == 0
    with (run_dir / "moves.csv").open(encoding="utf-8") as handle:
        moves = list(csv.DictReader(handle))
    assert moves and all(m["px_dx"] and m["cmd_dx_mm"] and m["target_id"] for m in moves)
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["source"] == "sim" and meta["sim_config"]["seed"] == 2


def test_slack_model_learns_the_simulated_slack_from_the_screen(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    robot = {**_robot_config(), "lateral_slack": {"width_mm": 2.0, "adapt_rate": 0.5}}
    game = run(
        duration_s=6.0,
        sim_config=SimConfig(seed=3, lateral_slack_mm=6.75, target_radius_px=31.0),
        robot_config=robot,
        perception_config=dict(load_config("perception")),
        run_dir=run_dir,
        report=False,
    )

    assert game["misses"] == 0
    with (run_dir / "moves.csv").open(encoding="utf-8") as handle:
        widths = [float(m["slack_width_mm"]) for m in csv.DictReader(handle) if m["slack_width_mm"]]
    # The effective width is the slack plus the servo deadband at the mouse
    # (~7.2 mm). A few seconds of play close most of the gap without overshooting it.
    assert widths[0] == 2.0 and 5.0 < widths[-1] < 8.5


def test_viewer_composes_before_the_first_frame() -> None:
    from so101_aimbot.sim.viewer import CANVAS, SimViewer

    world = SimWorld(SimConfig(), _robot_config())
    pipeline = Pipeline(perception_config=dict(load_config("perception")), robot_config={})
    image = SimViewer(world, pipeline, _robot_config()).compose()
    assert image.shape == (*CANVAS, 3)


def test_short_game_can_be_recorded_to_video(tmp_path: Path) -> None:
    import cv2

    run_dir = tmp_path / "run"
    run(
        duration_s=2.0,
        sim_config=SimConfig(seed=4),
        robot_config=_robot_config(),
        perception_config=dict(load_config("perception")),
        run_dir=run_dir,
        report=False,
        video=True,
        view_fps=15.0,
    )
    capture = cv2.VideoCapture(str(run_dir / "sim.mp4"))
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    assert frames >= 20  # ~2 s at 15 fps
