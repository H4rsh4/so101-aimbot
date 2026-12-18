"""The sideways slack model: its inverse, its state, and learning its size."""

from __future__ import annotations

import math

import pytest

from so101_aimbot.config import load_config
from so101_aimbot.control import MouseController
from so101_aimbot.eval.motion_probe import RecordingArm


class Play:
    """The plant the model assumes: slack of ``width`` mm, then ``gain`` x the rest."""

    def __init__(self, width: float, gain: float, s: float = 0.0) -> None:
        self.half, self.gain, self.s = width / 2, gain, s

    def __call__(self, x: float) -> float:
        s1 = min(max(self.s + x, -self.half), self.half)
        travel = self.gain * (x + self.s - s1)
        self.s = s1
        return travel


def _mouse(**slack: float) -> MouseController:
    cfg = {**load_config("robot"), "lateral_slack": slack, "forward_slack": None, "response_model": None}
    mouse = MouseController(RecordingArm(cfg), config=cfg)
    mouse.connect()
    return mouse


def test_inverse_takes_up_the_slack_left_on_that_side() -> None:
    mouse = _mouse(width_mm=6.0, gain=1.0)
    mouse.move_mouse_mm(0, 5)  # after homing the slack is assumed centred
    assert mouse.last_slide_mm[1] == pytest.approx(8.0)
    mouse.move_mouse_mm(0, 4)  # continuing: slack already taken up
    assert mouse.last_slide_mm[1] == pytest.approx(4.0)
    mouse.move_mouse_mm(5, 0)  # forward only: the slack stays where it is
    assert mouse.last_slide_mm == pytest.approx((5.0, 0.0))
    mouse.move_mouse_mm(0, -4)  # reversal: the whole width first
    assert mouse.last_slide_mm[1] == pytest.approx(-10.0)
    assert mouse.last_slack["predicted_left_mm"] == pytest.approx(-4.0)


def test_small_correction_moves_the_slack_without_flipping_a_direction() -> None:
    mouse = _mouse(width_mm=6.0, gain=1.0)
    mouse.move_mouse_mm(0, 5)
    mouse._slack_u = 1.0
    # A 2 mm command back takes up a third of the slack and moves nothing.
    mouse._advance_slack(-2.0)
    assert mouse.last_slack["predicted_left_mm"] == pytest.approx(0.0)
    mouse.move_mouse_mm(0, -3)
    assert mouse.last_slide_mm[1] == pytest.approx(-(3 + 4))


def test_model_and_matching_plant_land_every_request() -> None:
    mouse = _mouse(width_mm=6.75, gain=0.9)
    plant = Play(6.75, 0.9)
    for want in (12.0, -3.0, -8.0, 2.5, 2.5, -15.0, 0.4, -0.4, 7.0):
        mouse.move_mouse_mm(0, want)
        assert plant(mouse.last_slide_mm[1]) == pytest.approx(want, abs=1e-9)


def test_rehome_assumes_the_slack_is_centred() -> None:
    mouse = _mouse(width_mm=6.0, gain=1.0)
    mouse.move_mouse_mm(0, 5)
    mouse.go_home()
    mouse.move_mouse_mm(0, -5)
    assert mouse.last_slide_mm[1] == pytest.approx(-8.0)


def test_width_and_gain_are_learned_from_observed_travel() -> None:
    mouse = _mouse(width_mm=2.0, gain=1.0, adapt_rate=0.3)
    plant = Play(6.75, 0.9)
    errors = []
    for i in range(30):
        want = (5.0 if i % 2 else -5.0) if i % 3 else (4.0 if i % 2 else -4.0)
        if i % 5 == 4:  # a continuing slide now and then teaches the gain
            want = -want
        mouse.move_mouse_mm(0, want)
        got = plant(mouse.last_slide_mm[1])
        errors.append(abs(got - want))
        mouse.observe_lateral(got)
    assert mouse.slack_width_mm == pytest.approx(6.75, abs=0.3)
    assert mouse.slack_gain == pytest.approx(0.9, abs=0.05)
    assert max(errors[-6:]) < 0.5 < errors[0]


def test_too_wide_a_start_shrinks_instead_of_ping_ponging() -> None:
    mouse = _mouse(width_mm=12.0, gain=1.0, adapt_rate=0.3)
    plant = Play(6.75, 1.0)
    for i in range(20):
        mouse.move_mouse_mm(0, 3.0 if i % 2 else -3.0)
        mouse.observe_lateral(plant(mouse.last_slide_mm[1]))
    assert mouse.slack_width_mm == pytest.approx(6.75, abs=0.3)


def test_observation_of_another_target_or_without_adaptation_is_ignored() -> None:
    mouse = _mouse(width_mm=6.0, gain=1.0, adapt_rate=0.3)
    mouse.move_mouse_mm(0, 5)
    assert mouse.observe_lateral(-20.0) is None  # the tracker jumped spheres
    assert mouse.slack_width_mm == 6.0
    assert mouse.observe_lateral(5.0) is None  # already consumed
    fixed = _mouse(width_mm=6.0, gain=1.0)
    fixed.move_mouse_mm(0, 5)
    assert fixed.observe_lateral(1.0) is None and fixed.slack_width_mm == 6.0


def test_slack_cannot_be_combined_with_the_fixed_allowance() -> None:
    cfg = {**load_config("robot"), "lateral_slack": {"width_mm": 6.0},
           "lateral_deadband_mm": {"same": 3.5, "reverse": 9.0}}
    with pytest.raises(ValueError, match="not both"):
        MouseController(RecordingArm(cfg), config=cfg)
    cfg = {**load_config("robot"), "lateral_slack": {"width_mm": 30.0}}
    with pytest.raises(ValueError, match="Invalid lateral_slack"):
        MouseController(RecordingArm(cfg), config=cfg)


def test_short_corrections_do_not_teach_the_gain() -> None:
    mouse = _mouse(width_mm=6.0, gain=1.0, adapt_rate=0.5, gain_min_slide_mm=6.0)
    plant = Play(6.0, 1.0)
    mouse.move_mouse_mm(0, 10)
    mouse.observe_lateral(plant(mouse.last_slide_mm[1]))
    mouse.move_mouse_mm(0, 2)  # continuing, but short: half of it lost to breakaway
    plant(mouse.last_slide_mm[1])
    mouse.observe_lateral(1.0)
    assert mouse.slack_gain == 1.0
    mouse.move_mouse_mm(0, 8)  # a long continuing slide does
    plant(mouse.last_slide_mm[1])
    mouse.observe_lateral(7.2)
    assert mouse.slack_gain == pytest.approx(0.95)


class RelaxingPlay(Play):
    """Play whose slack backs off by ``relax`` mm each time the arm stops."""

    def __init__(self, width: float, gain: float, relax: float) -> None:
        super().__init__(width, gain)
        self.relax = relax

    def __call__(self, x: float) -> float:
        travel = super().__call__(x)
        self.s = math.copysign(max(0.0, abs(self.s) - self.relax), self.s) if self.s else 0.0
        return travel


def test_relaxation_is_taken_up_on_continuing_slides() -> None:
    mouse = _mouse(width_mm=6.0, gain=1.0, relax_mm=0.7)
    plant = RelaxingPlay(6.0, 1.0, 0.7)
    for want in (8.0, 1.0, 1.5, -2.0, -1.0, 12.0, 0.8):
        mouse.move_mouse_mm(0, want)
        assert plant(mouse.last_slide_mm[1]) == pytest.approx(want, abs=1e-9)


def test_relaxation_is_learned_from_short_continuing_slides() -> None:
    mouse = _mouse(width_mm=6.0, gain=1.0, adapt_rate=0.3, gain_min_slide_mm=6.0, relax_mm=0.0)
    plant = RelaxingPlay(6.0, 1.0, 0.7)
    for i in range(40):
        want = 10.0 if i % 8 == 0 else (-1.5 if (i // 8) % 2 else 1.5)
        mouse.move_mouse_mm(0, want)
        mouse.observe_lateral(plant(mouse.last_slide_mm[1]))
    assert mouse.slack.relax_mm == pytest.approx(0.7, abs=0.15)


def test_short_slides_use_the_faster_limits() -> None:
    def samples(scale: float) -> int:
        cfg = {**load_config("robot"), "lateral_slack": None, "forward_slack": None, "response_model": None}
        cfg["motion"] = {**cfg["motion"], "short_deg": 2.0, "short_jerk_scale": scale, "short_accel_scale": scale}
        arm = RecordingArm(cfg)
        mouse = MouseController(arm, config=cfg)
        mouse.connect()
        arm.clear()
        mouse.move_mouse_mm(0, 3.0)  # ~0.6 degrees of pan
        short = len(arm.trajectories[0])
        arm.clear()
        mouse.move_mouse_mm(0, 20.0)  # ~4 degrees: the normal limits
        return short, len(arm.trajectories[0])

    base_short, base_long = samples(1.0)
    fast_short, fast_long = samples(4.0)
    assert fast_short < 0.75 * base_short and fast_long == base_long
