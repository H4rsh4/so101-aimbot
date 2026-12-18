"""Dry-run integration tests for the mouse and gripper controllers."""

from __future__ import annotations

import numpy as np
import pytest

from so101_aimbot.config import load_config
from so101_aimbot.control import ArmController, MouseController


@pytest.fixture()
def mouse() -> MouseController:
    config = {**load_config("robot"), "dry_run": True, "port": None, "lateral_deadband_mm": {"same": 0.0, "reverse": 0.0}, "lateral_slack": {}, "forward_slack": None, "response_model": None}
    config["motion"] = {**config["motion"], "dt_s": 0.05}
    arm = ArmController(config)
    controller = MouseController(arm, config=config)
    controller.connect()
    arm.home()
    return controller


def test_move_uses_fixed_contact_height(mouse: MouseController) -> None:
    mouse.move_xy_mm(5.0, 0.0)
    xyz = mouse.current_xyz_mm()
    assert xyz[0] - mouse.home_xyz_mm[0] == pytest.approx(5.0, abs=1.0)
    assert xyz[1] - mouse.home_xyz_mm[1] == pytest.approx(0.0, abs=1.0)
    assert xyz[2] == pytest.approx(mouse.contact_z_mm, abs=1.0)
    assert mouse.arm.read_arm()[4] == pytest.approx(mouse.wrist_roll_deg)


def test_pad_boundary_resets_home(mouse: MouseController) -> None:
    mouse.max_radius_mm = 5.0
    mouse.move_polar(7.5, 0.0)
    x_mm, y_mm = mouse.current_pad_xy_mm()
    assert x_mm == pytest.approx(2.5, abs=1.0)
    assert y_mm == pytest.approx(0.0, abs=1.0)


def _polar(mouse: MouseController) -> tuple[float, float]:
    rel = mouse.current_xyz_mm()[:2] - mouse.pan_axis_xy_mm
    return float(np.hypot(*rel)), float(np.arctan2(rel[1], rel[0]))


def test_mouse_move_at_home_follows_pad_axes(mouse: MouseController) -> None:
    mouse.move_mouse_mm(5.0, 0.0)
    assert mouse.current_pad_xy_mm() == pytest.approx((5.0, 0.0), abs=0.3)
    mouse.go_home()
    mouse.move_mouse_mm(0.0, 5.0)
    assert mouse.current_pad_xy_mm() == pytest.approx((0.0, 5.0), abs=0.3)


def test_sideways_mouse_move_is_a_pure_pan_arc(mouse: MouseController) -> None:
    before = mouse.arm.read_arm()
    r0, phi0 = _polar(mouse)
    h = mouse._mouse_heading_rad
    # 50 mm along the arm's tangent, expressed in the mouse frame.
    mouse.move_mouse_mm(50.0 * np.sin(h), 50.0 * np.cos(h))
    after = mouse.arm.read_arm()
    r1, phi1 = _polar(mouse)
    assert r1 == pytest.approx(r0, abs=0.2)
    assert r0 * (phi1 - phi0) == pytest.approx(50.0, abs=0.3)
    assert np.allclose(after[1:4], before[1:4], atol=0.05)
    assert after[0] != pytest.approx(before[0], abs=5.0)


def test_forward_move_follows_turned_mouse(mouse: MouseController) -> None:
    mouse.move_mouse_mm(0.0, 50.0)
    r0, phi0 = _polar(mouse)
    mouse.move_mouse_mm(20.0, 0.0)
    r1, phi1 = _polar(mouse)
    h = mouse._mouse_heading_rad
    assert r1 - r0 == pytest.approx(20.0 * np.cos(h), abs=0.3)
    assert 0.5 * (r0 + r1) * (phi1 - phi0) == pytest.approx(20.0 * np.sin(h), abs=0.3)


def test_mouse_move_off_pad_rehomes_then_slides_once(mouse: MouseController) -> None:
    mouse.max_radius_mm = 30.0
    mouse.move_mouse_mm(0.0, 25.0)
    assert not mouse.last_rehomed
    mouse.move_mouse_mm(0.0, 20.0)
    assert mouse.last_rehomed
    x_mm, y_mm = mouse.current_pad_xy_mm()
    assert np.hypot(x_mm, y_mm) == pytest.approx(20.0, abs=0.5)


def test_go_home_uses_lift_translate_drop(
    mouse: MouseController, monkeypatch: pytest.MonkeyPatch
) -> None:
    current = mouse.current_xyz_mm()
    targets: list[np.ndarray] = []
    monkeypatch.setattr(
        mouse,
        "_move_to",
        lambda target, **_: targets.append(np.asarray(target, dtype=float)),
    )

    mouse.go_home()

    lift_z = mouse.contact_z_mm + mouse.lift_mm
    assert np.allclose(targets[0], [current[0], current[1], lift_z])
    assert np.allclose(
        targets[1], [mouse.home_xyz_mm[0], mouse.home_xyz_mm[1], lift_z]
    )
    assert np.allclose(targets[2], mouse.home_xyz_mm)


def test_click_does_not_change_arm(mouse: MouseController) -> None:
    before = mouse.arm.read_arm()
    mouse.click()
    assert mouse.arm.read_arm() == before
    assert mouse.arm.read_gripper() == pytest.approx(mouse.arm._gripper_open)


def test_virtual_click_uses_pynput_not_gripper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = {**load_config("robot"), "dry_run": True, "port": None, "virtual_click": True,
              "lateral_deadband_mm": {"same": 0.0, "reverse": 0.0}, "lateral_slack": {}, "forward_slack": None, "response_model": None}
    config["motion"] = {**config["motion"], "dt_s": 0.05}
    arm = ArmController(config)
    controller = MouseController(arm, config=config)
    controller.connect()

    clicks: list[object] = []

    class FakeMouse:
        def click(self, button: object) -> None:
            clicks.append(button)

    fake = FakeMouse()
    controller._virtual_mouse = fake  # type: ignore[assignment]
    arm_clicks: list[None] = []
    monkeypatch.setattr(arm, "click", lambda **_: arm_clicks.append(None))

    controller.click()

    assert len(clicks) == 1
    assert arm_clicks == []


def test_gripper_range_is_validated(mouse: MouseController) -> None:
    with pytest.raises(ValueError, match="between 0 and 100"):
        mouse.arm.set_gripper(101.0)


def test_lateral_deadband_lengthens_sideways_moves() -> None:
    config = {
        **load_config("robot"),
        "dry_run": True,
        "port": None,
        "lateral_deadband_mm": {"same": 3.0, "reverse": 8.0},
        "lateral_slack": {},
        "forward_slack": None,
        "response_model": None,
    }
    config["motion"] = {**config["motion"], "dt_s": 0.05}
    arm = ArmController(config)
    mouse = MouseController(arm, config=config)
    mouse.connect()
    arm.home()

    start = np.array(mouse.commanded_pad_xy_mm())
    mouse.move_mouse_mm(0.0, 5.0)
    assert mouse.last_lateral_extra_mm == 3.0
    moved = np.array(mouse.commanded_pad_xy_mm()) - start
    assert np.hypot(*moved) == pytest.approx(8.0, abs=0.3)

    mouse.move_mouse_mm(0.0, 4.0)  # same direction
    assert mouse.last_lateral_extra_mm == 3.0
    mouse.move_mouse_mm(0.0, -2.0)  # reversal
    assert mouse.last_lateral_extra_mm == -8.0
    mouse.move_mouse_mm(10.0, 0.0)  # forward only: no sideways extra
    assert mouse.last_lateral_extra_mm == 0.0

    mouse.go_home()  # set down flat: the next move is not a reversal
    mouse.move_mouse_mm(0.0, 3.0)
    assert mouse.last_lateral_extra_mm == 3.0
