"""Count feedback on a dry-run arm: a fake mouse reports the commanded motion through slack."""

from __future__ import annotations

import math

import pytest

from so101_aimbot.config import load_config
from so101_aimbot.control import ArmController, MouseController


class SlackMouse:
    """Counts of a mouse dragged by the arm's commanded pose through sideways slack.

    ``scale`` is game millimetres per sensor millimetre (what the screen sees
    per counted millimetre).
    """

    def __init__(self, width_mm: float, gain: float = 1.0, cpi: float = 800.0, fwd_width_mm: float = 0.0,
                 yaw_deg: float = 0.0) -> None:
        self.half, self.gain, self.cpmm = width_mm / 2, gain, cpi / 25.4
        self.yaw = math.radians(yaw_deg)  # the mouse turned in its holder
        self.fwd_half = fwd_width_mm / 2
        self.s = self.sf = 0.0
        self.x = self.y = 0.0
        self.mouse: MouseController | None = None
        self.last_xyz = None

    def attach(self, mouse: MouseController) -> None:
        self.mouse = mouse
        self.last_xyz = mouse.commanded_xyz_mm()

    def read(self) -> tuple[int, int, float]:
        xyz = self.mouse.commanded_xyz_mm()
        forward, left = self.mouse._mouse_delta_mm(self.last_xyz, xyz)
        c, s_ = math.cos(self.yaw), math.sin(self.yaw)
        forward, left = c * forward - s_ * left, s_ * forward + c * left
        self.last_xyz = xyz
        s1 = min(max(self.s + left, -self.half), self.half)
        moved = self.gain * (left + self.s - s1)
        self.s = s1
        sf1 = min(max(self.sf + forward, -self.fwd_half), self.fwd_half)
        forward, self.sf = forward + self.sf - sf1, sf1
        self.x -= moved * self.cpmm
        self.y -= forward * self.cpmm
        return round(self.x), round(self.y), 0.0

    def left_mm(self) -> float:
        return -self.read()[0] / self.cpmm

    def forward_mm(self) -> float:
        return -self.read()[1] / self.cpmm


def _mouse(plant: SlackMouse, **feedback: object) -> MouseController:
    cfg = {**load_config("robot"), "dry_run": True, "port": None,
           "lateral_slack": {"width_mm": 3.0, "gain": 1.0}, "response_model": None,
           "count_feedback": {"device": "test", "lag_s": 0.0, **feedback}}
    cfg["motion"] = {**cfg["motion"], "dt_s": 0.01}
    arm = ArmController(cfg)
    mouse = MouseController(arm, config=cfg, counter=plant)
    mouse.connect()
    arm.home()
    plant.attach(mouse)
    return mouse


@pytest.mark.parametrize("want", [12.0, -8.0, 3.0, -2.0, 15.0])
def test_creep_finishes_sideways_moves_on_the_counts_despite_unknown_slack(want: float) -> None:
    plant = SlackMouse(width_mm=7.0, gain=0.9)
    mouse = _mouse(plant, early_stop=False)
    mouse.move_mouse_mm(0.0, -want)  # load the slack the other way first
    start = plant.left_mm()
    mouse.move_mouse_mm(0.0, want)
    assert plant.left_mm() - start == pytest.approx(want, abs=0.8)
    assert mouse.last_counts["creep_ms"] >= 0 and mouse.last_counts["creep_dx_mm"] != 0


def test_slide_stops_early_when_the_mouse_gets_there_first() -> None:
    plant = SlackMouse(width_mm=1.0)
    mouse = _mouse(plant)
    mouse.slack_width_mm = 9.0  # the model expects far more slack than there is
    mouse.move_mouse_mm(0.0, 6.0)
    mouse.move_mouse_mm(0.0, -6.0)
    start = plant.left_mm()
    mouse.move_mouse_mm(0.0, 10.0)
    # Without the stop the slide would overshoot by about 6 mm. With no coast
    # lag configured it stops a sample late, so allow one step.
    assert mouse.last_counts["early_stop"]
    assert plant.left_mm() - start == pytest.approx(10.0, abs=1.5)


def test_slack_is_learned_from_the_counts_and_the_scale_from_the_screen() -> None:
    plant = SlackMouse(width_mm=7.0)
    mouse = _mouse(plant, early_stop=False)
    mouse.slack_adapt_rate = 0.3
    for i in range(12):
        mouse.move_mouse_mm(0.0, 6.0 if i % 2 else -6.0)
    assert mouse.slack_width_mm == pytest.approx(7.0, abs=0.6)
    before = mouse.count_scale_x
    counted = -mouse._view_pending[0] / mouse.counts_per_mm
    update = mouse.observe_view_lateral(1.1 * counted)
    assert update["ratio"] == pytest.approx(1.1) and mouse.count_scale_x > before
    assert mouse.observe_view_lateral(counted) is None  # one screen check per move


@pytest.mark.parametrize("move", [(8.0, 0.0), (-5.0, 0.0), (6.0, -9.0), (-3.0, 12.0)])
def test_forward_and_diagonal_moves_finish_on_the_counts(move: tuple[float, float]) -> None:
    plant = SlackMouse(width_mm=7.0, fwd_width_mm=4.0)
    mouse = _mouse(plant)
    mouse.move_mouse_mm(-move[0], -move[1])  # load both axes the other way
    f0, l0 = plant.forward_mm(), plant.left_mm()
    mouse.move_mouse_mm(*move)
    assert plant.forward_mm() - f0 == pytest.approx(move[0], abs=0.8)
    assert plant.left_mm() - l0 == pytest.approx(move[1], abs=0.8)


def test_tiny_requests_skip_the_slide_and_the_creep() -> None:
    mouse = _mouse(SlackMouse(width_mm=7.0))
    mouse.move_mouse_mm(0.0, 0.05)
    assert mouse.last_counts is None


@pytest.mark.parametrize("move", [(0.0, 13.0), (0.0, -14.0), (8.0, 0.0)])
def test_drift_on_the_other_axis_is_pulled_back(move: tuple[float, float]) -> None:
    plant = SlackMouse(width_mm=6.0, fwd_width_mm=3.0, yaw_deg=8.0)
    mouse = _mouse(plant)
    mouse.move_mouse_mm(-move[0], -move[1])
    f0, l0 = plant.forward_mm(), plant.left_mm()
    mouse.move_mouse_mm(*move)
    # An 8 degree turn puts ~1.8 mm of a 13 mm move on the other axis.
    assert plant.forward_mm() - f0 == pytest.approx(move[0], abs=0.9)
    assert plant.left_mm() - l0 == pytest.approx(move[1], abs=0.9)


@pytest.mark.parametrize("want", [12.0, -14.0, 9.0])
def test_endpoint_adjustment_lands_despite_a_wrong_slack_model(want: float) -> None:
    def landing(adjust: bool) -> float:
        plant = SlackMouse(width_mm=7.0)
        mouse = _mouse(plant, creep=False, endpoint_adjust={"enabled": adjust, "beta": 1.0})
        mouse.move_mouse_mm(0.0, -want)  # load the slack the other way
        start = plant.left_mm()
        mouse.move_mouse_mm(0.0, want)
        return plant.left_mm() - start

    assert abs(landing(False) - want) > 3.0  # the model thinks the slack is 3 mm
    assert landing(True) == pytest.approx(want, abs=0.6)


def test_endpoint_adjustment_never_backs_up() -> None:
    plant = SlackMouse(width_mm=0.0)
    mouse = _mouse(plant, creep=False, endpoint_adjust={"enabled": True, "beta": 1.0, "max_mm": 20.0})
    mouse.slack_width_mm = 8.0  # expects slack that is not there: the slide overshoots
    mouse.move_mouse_mm(0.0, -10.0)
    start = plant.left_mm()
    mouse.move_mouse_mm(0.0, 10.0)
    # It cannot undo travel already made, but it stops the slide where it is.
    assert 10.0 <= plant.left_mm() - start < 10.0 + 8.0
