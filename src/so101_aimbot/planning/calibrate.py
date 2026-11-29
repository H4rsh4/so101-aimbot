"""Calibration helpers: mouse↔cursor scale and robot-only pad teach."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from so101_aimbot.config import CONFIG_DIR, REPO_ROOT, load_config
from so101_aimbot.control.arm import ArmController


@dataclass(frozen=True, slots=True)
class MouseCursorCalibration:
    """Linear map from mouse pad Δmm to cursor Δpx."""

    px_per_mm_x: float = 1.0
    px_per_mm_y: float = 1.0


MM_PER_INCH = 25.4

_OBSOLETE_MOUSE_KEYS = ("cpi", "dpi", "sensitivity", "game_width", "game_height")


def px_per_mm_from_inch(cursor_px_per_inch: float) -> float:
    """Cursor pixels per pad millimetre from a measured pixels-per-inch gain."""
    if cursor_px_per_inch <= 0.0:
        raise ValueError("cursor_px_per_inch must be positive")
    return float(cursor_px_per_inch) / MM_PER_INCH


def cursor_px_per_inch_from_travel(mouse_mm: float, cursor_px: float) -> float:
    """Pixels per inch from one straight move: pad millimetres and cursor pixels."""
    if mouse_mm <= 0.0:
        raise ValueError("mouse_mm must be positive")
    pixels = abs(float(cursor_px))
    if pixels <= 0.0:
        raise ValueError("cursor_px must be non-zero")
    return pixels / float(mouse_mm) * MM_PER_INCH


def load_mouse_calibration(mouse_yaml: Path | None = None) -> MouseCursorCalibration:
    """Build the mouse-to-cursor scale from ``configs/mouse.yaml``.

    The scale is the measured cursor travel per inch of mouse-pad travel.
    Perception pixel deltas are already in that cursor frame, so game and
    warp resolutions are not part of the conversion.
    """
    mouse = _load_mouse_yaml(mouse_yaml)
    per_inch = mouse.get("cursor_px_per_inch")
    per_inch_x = mouse.get("cursor_px_per_inch_x", per_inch)
    per_inch_y = mouse.get("cursor_px_per_inch_y", per_inch)
    if per_inch_x is None or per_inch_y is None:
        raise ValueError(
            "mouse config must set cursor_px_per_inch "
            "(cursor pixels per inch of mouse travel)"
        )
    return MouseCursorCalibration(
        px_per_mm_x=px_per_mm_from_inch(float(per_inch_x)),
        px_per_mm_y=px_per_mm_from_inch(float(per_inch_y)),
    )


def set_cursor_px_per_inch(
    cursor_px_per_inch_x: float,
    cursor_px_per_inch_y: float | None = None,
    *,
    mouse_yaml: Path | None = None,
) -> MouseCursorCalibration:
    """Write the measured cursor gain into ``configs/mouse.yaml`` and return it."""
    per_inch_y = (
        float(cursor_px_per_inch_x)
        if cursor_px_per_inch_y is None
        else float(cursor_px_per_inch_y)
    )
    calibration = MouseCursorCalibration(
        px_per_mm_x=px_per_mm_from_inch(float(cursor_px_per_inch_x)),
        px_per_mm_y=px_per_mm_from_inch(per_inch_y),
    )
    path = _mouse_yaml_path(mouse_yaml)
    existing = _load_mouse_yaml(path) if path.is_file() else {}
    stale = (
        *_OBSOLETE_MOUSE_KEYS,
        "cursor_px_per_inch",
        "cursor_px_per_inch_x",
        "cursor_px_per_inch_y",
    )
    for key in stale:
        existing.pop(key, None)
    if cursor_px_per_inch_y is None or float(cursor_px_per_inch_x) == per_inch_y:
        existing["cursor_px_per_inch"] = float(cursor_px_per_inch_x)
    else:
        existing["cursor_px_per_inch_x"] = float(cursor_px_per_inch_x)
        existing["cursor_px_per_inch_y"] = per_inch_y
    _write_mouse_yaml(path, existing)
    return calibration


def set_cursor_scale_from_travel(
    mouse_mm_x: float,
    cursor_px_x: float,
    mouse_mm_y: float | None = None,
    cursor_px_y: float | None = None,
    *,
    mouse_yaml: Path | None = None,
) -> MouseCursorCalibration:
    """Calibrate from a measured pad move and the cursor pixels it produced.

    Pass only the x pair to use the same gain on both axes. Pass y as well
    when horizontal and vertical sensitivity differ.
    """
    per_inch_x = cursor_px_per_inch_from_travel(mouse_mm_x, cursor_px_x)
    per_inch_y = None
    if mouse_mm_y is not None or cursor_px_y is not None:
        if mouse_mm_y is None or cursor_px_y is None:
            raise ValueError("mouse_mm_y and cursor_px_y must be set together")
        per_inch_y = cursor_px_per_inch_from_travel(mouse_mm_y, cursor_px_y)
    return set_cursor_px_per_inch(per_inch_x, per_inch_y, mouse_yaml=mouse_yaml)


def load_calibration() -> MouseCursorCalibration:
    """Compatibility alias for the config-derived mouse calibration."""
    return load_mouse_calibration()


def pixel_delta_to_mouse_mm(
    dx_px: float,
    dy_px: float,
    calibration: MouseCursorCalibration | None = None,
) -> tuple[float, float]:
    """Convert a desired cursor pixel delta into mouse pad millimetres."""
    cal = calibration or load_calibration()
    return dx_px / cal.px_per_mm_x, dy_px / cal.px_per_mm_y


def teach_pad_home(
    arm: ArmController | None = None,
    *,
    save: bool = True,
    robot_yaml: Path | None = None,
) -> dict[str, Any]:
    """Teach the current arm pose as the repeatable pad home.

    Robot-only: no camera. Place the mouse on the pad at the preferred rest pose,
    then call this to write its five arm angles into ``configs/robot.yaml``.
    """
    from so101_aimbot.control.mouse import MouseController

    own_arm = arm is None
    controller = arm or ArmController()
    if own_arm:
        controller.connect()
    try:
        mouse = MouseController(controller)
        mouse.connect()
        taught = mouse.teach_home_from_current()
        if save:
            path = robot_yaml or (CONFIG_DIR / "robot.yaml")
            _merge_robot_yaml(path, taught)
            taught["saved_to"] = str(path)
        return taught
    finally:
        if own_arm:
            controller.disconnect()


def set_max_radius_mm(radius_mm: float, *, robot_yaml: Path | None = None) -> None:
    """Update ``max_radius_mm`` in ``configs/robot.yaml``."""
    if radius_mm <= 0.0:
        raise ValueError("max_radius_mm must be positive")
    path = robot_yaml or (CONFIG_DIR / "robot.yaml")
    _merge_robot_yaml(path, {"max_radius_mm": float(radius_mm)})


def teach_gripper(
    arm: ArmController | None = None,
    *,
    open_pos: float | None = None,
    closed_pos: float | None = None,
    save: bool = True,
    robot_yaml: Path | None = None,
    prompt: Callable[[str], str] = input,
) -> dict[str, Any]:
    """Teach gripper open/closed positions and write them to ``configs/robot.yaml``.

    If ``open_pos`` / ``closed_pos`` are omitted, the gripper motor torque is
    disabled so you can move it by hand; press Enter at each pose to capture.
    On SO-101 the gripper is normalized to [0, 100] (open is typically larger).
    """
    own_arm = arm is None
    controller = arm or ArmController()
    if own_arm:
        controller.connect()
    try:
        grip_cfg = dict(controller._cfg.get("gripper", {}) or {})
        click_hold_s = float(grip_cfg.get("click_hold_s", 0.12))
        captured_open = open_pos
        captured_closed = closed_pos

        if captured_open is None or captured_closed is None:
            print(
                "Gripper torque will be disabled so you can move it by hand.\n"
                "Leave the arm joints alone; only adjust the gripper.\n"
            )
            controller.set_gripper_torque(False)
            try:
                if captured_open is None:
                    prompt(
                        "Move the gripper to the OPEN pose (loose on the mouse / fully open), "
                        "then press ENTER…"
                    )
                    captured_open = float(controller.read_joints()[5])
                    print(f"  captured open={captured_open:.4f}")
                if captured_closed is None:
                    prompt(
                        "Move the gripper to the CLOSED pose (firm click on the mouse), "
                        "then press ENTER…"
                    )
                    captured_closed = float(controller.read_joints()[5])
                    print(f"  captured closed={captured_closed:.4f}")
            finally:
                controller.set_gripper_torque(True)
                hold = captured_closed if captured_closed is not None else captured_open
                if hold is not None:
                    controller.set_gripper(float(hold))

        if captured_open is None or captured_closed is None:
            raise RuntimeError("Failed to capture both open and closed gripper positions")

        open_val = float(captured_open)
        closed_val = float(captured_closed)
        if not (0.0 <= closed_val <= open_val <= 100.0):
            raise ValueError(
                f"Expected 0 <= closed ({closed_val}) <= open ({open_val}) <= 100"
            )

        taught: dict[str, Any] = {
            "gripper": {
                "open": open_val,
                "closed": closed_val,
                "click_hold_s": click_hold_s,
            }
        }
        controller._gripper_open = open_val
        controller._gripper_closed = closed_val
        controller._cfg["gripper"] = taught["gripper"]

        if save:
            path = robot_yaml or (CONFIG_DIR / "robot.yaml")
            _merge_robot_yaml(path, taught)
            taught["saved_to"] = str(path)
        return taught
    finally:
        if own_arm:
            controller.disconnect()


def _merge_robot_yaml(path: Path, updates: dict[str, Any]) -> None:
    path = Path(path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    existing: dict[str, Any] = {}
    if path.is_file():
        with path.open() as f:
            loaded = yaml.safe_load(f)
            if isinstance(loaded, dict):
                existing = loaded
    # Drop bookkeeping keys that should not be written as config.
    skip = {"home_xyz_m", "saved_to"}
    for key, value in updates.items():
        if key in skip:
            continue
        existing[key] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        yaml.safe_dump(existing, f, default_flow_style=False, sort_keys=False)


def save_cursor_calibration(
    cal: MouseCursorCalibration,
    *,
    mouse_yaml: Path | None = None,
) -> Path:
    """Persist mouse↔cursor scale as cursor pixels per inch in ``mouse.yaml``."""
    set_cursor_px_per_inch(
        cal.px_per_mm_x * MM_PER_INCH,
        cal.px_per_mm_y * MM_PER_INCH,
        mouse_yaml=mouse_yaml,
    )
    return _mouse_yaml_path(mouse_yaml)


def _mouse_yaml_path(mouse_yaml: Path | None) -> Path:
    path = Path(mouse_yaml) if mouse_yaml is not None else CONFIG_DIR / "mouse.yaml"
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path


def _load_mouse_yaml(mouse_yaml: Path | None) -> dict[str, Any]:
    if mouse_yaml is None:
        return load_config("mouse")
    path = _mouse_yaml_path(mouse_yaml)
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open() as f:
        loaded = yaml.safe_load(f)
    return loaded if isinstance(loaded, dict) else {}


def _write_mouse_yaml(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Cursor pixels produced by one inch of physical mouse travel.\n"
        "# Measured with CPI and in-game sensitivity held fixed.\n"
    )
    with path.open("w") as f:
        f.write(header)
        yaml.safe_dump(data, f, default_flow_style=False, sort_keys=False)
