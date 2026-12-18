import copy
import math

import pytest

from so101_aimbot.config import load_config
from so101_aimbot.control import MouseController
from so101_aimbot.control.smooth import smooth_robot_config
from so101_aimbot.eval.motion_probe import RecordingArm
from so101_aimbot.game.aimcrane import GameSettings, calibration_for
from so101_aimbot.pipeline import Pipeline
from so101_aimbot.types import CursorState, PerceptionResult, Target


def test_profile_scales_motion_and_game_for_one_run():
    original = load_config("robot")
    before = copy.deepcopy(original)
    cfg = smooth_robot_config(original)
    assert original == before
    assert cfg["motion"]["dt_s"] == original["motion"]["dt_s"]
    for order, key in enumerate(
        ("max_velocity_deg_s", "max_acceleration_deg_s2", "max_jerk_deg_s3"), start=1
    ):
        assert cfg["motion"][key] == pytest.approx([v * 0.55**order for v in original["motion"][key]])
    game = GameSettings()
    old = calibration_for(game, 1820, 800)
    new = calibration_for(game.smooth(), 1820, 800)
    assert game.sensitivity == 5.0
    assert new.px_per_mm_x == pytest.approx(old.px_per_mm_x / 2)
    assert new.px_per_mm_y == pytest.approx(old.px_per_mm_y / 2)
    assert new.focal_px == old.focal_px
    with pytest.raises(ValueError):
        GameSettings(match_game=None).smooth()


def test_vertical_move_does_not_chase_horizontal_noise_or_widen_click_gate():
    pipeline = Pipeline(robot_config=smooth_robot_config(load_config("robot")))

    def plan(x, y):
        t = Target(x, y, radius_px=32)
        return pipeline.plan_perception(PerceptionResult([t], CursorState(0, 0), t))

    move = plan(7, 157)  # 010217, target 21
    assert not move.click and move.dx == 0 and move.dy > 0
    assert plan(-17, 157).dx < 0
    assert plan(30, 0).dx > 0
    assert not plan(16, 22).click
    assert plan(5, 7).click


def test_small_reversal_is_bounded_and_large_slide_is_clipped():
    cfg = smooth_robot_config(load_config("robot"))
    mouse = MouseController(RecordingArm(cfg), config=cfg)
    mouse.connect()
    mouse.move_mouse_mm(0, 10)
    assert mouse.last_slide_mm == pytest.approx((0, 9.5))
    mouse.move_mouse_mm(3, 0)
    mouse.move_mouse_mm(0, -0.8)
    assert mouse.last_lateral_extra_mm == pytest.approx(-0.4)
    assert mouse.last_slide_mm == pytest.approx((0, -1.08))
    mouse.move_mouse_mm(10, 56)
    assert math.hypot(*mouse.last_slide_mm) == pytest.approx(36)
    assert mouse.last_slide_mm[1] / mouse.last_slide_mm[0] == pytest.approx((56 * 0.85 + 6) / 10)
    mouse.move_mouse_mm(0, 0.01)
    assert mouse.last_slide_mm == (0, 0)
    assert mouse.last_settle_error_mm is None


def test_rehome_recomputes_lateral_allowance_and_logs_clipped_slide():
    cfg = {**load_config("robot"), "max_radius_mm": 12.0,
           "lateral_deadband_mm": {"same": 1.0, "reverse": 6.0}, "lateral_slack": {},
           "response_model": None}
    mouse = MouseController(RecordingArm(cfg), config=cfg)
    mouse.connect()
    mouse.move_mouse_mm(0, 2)
    mouse.move_mouse_mm(0, -11)
    assert mouse.last_rehomed
    assert mouse.last_lateral_extra_mm == -1.0
    assert mouse.last_slide_mm == pytest.approx((0, -12), abs=0.02)
    mouse.move_mouse_mm(0, -20)
    assert mouse.last_rehomed
    assert mouse.last_slide_mm == pytest.approx((0, -12), abs=0.02)
