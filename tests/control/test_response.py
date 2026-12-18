"""The direction-aware response model and its use in MouseController."""

from __future__ import annotations

import pytest

from so101_aimbot.config import load_config
from so101_aimbot.control import ArmController, MouseController
from so101_aimbot.control.response import DirectionalResponse, class_key


def test_command_inverts_the_line_and_stays_sane() -> None:
    model = DirectionalResponse({"classes": {"first/left/+/rev": [1.0, -5.0], "correction/left/+/cont": [0.5, -0.3]}})
    assert model.command("first/left/+/rev", 13.0) == pytest.approx(18.0)
    assert model.command("correction/left/+/cont", 1.0) == pytest.approx(2.6)
    # A line that says a tiny slide overshoots still sends a little the right way.
    tricky = DirectionalResponse({"classes": {"x": [1.0, 2.0]}})
    assert 0 < tricky.command("x", 1.0) <= 1.0
    assert DirectionalResponse({}).command("unseen", 3.0) == pytest.approx(3.0)


def test_online_updates_converge_to_the_plant() -> None:
    model = DirectionalResponse({"classes": {"k": [1.0, 0.0]}, "forgetting": 0.95})
    k_true, c_true = 0.7, -1.2
    for i in range(60):
        want = 1.0 + (i % 5)
        sent = model.command("k", want)
        model.update("k", sent, k_true * sent + c_true)
    k, c = model.classes["k"]["theta"]
    assert k == pytest.approx(k_true, abs=0.05) and c == pytest.approx(c_true, abs=0.3)
    sent = model.command("k", 2.0)
    assert k_true * sent + c_true == pytest.approx(2.0, abs=0.15)


def test_controller_classifies_moves_and_uses_the_model() -> None:
    cfg = {**load_config("robot"), "dry_run": True, "port": None,
           "response_model": {"enabled": True, "classes": {
               "first/left/+/rev": [1.0, -5.0], "first/left/-/rev": [1.0, -5.0],
               "correction/left/-/cont": [0.5, 0.0], "correction/left/+/rev": [1.0, -4.0]}}}
    arm = ArmController(cfg)
    mouse = MouseController(arm, config=cfg)
    mouse.connect()
    arm.home()
    mouse.move_mouse_mm(0.0, 10.0)
    assert mouse.last_response["left"] == class_key("first", "left", +1, True)
    assert mouse.last_slide_mm[1] == pytest.approx(15.0)
    mouse.move_mouse_mm(0.0, -10.0)
    assert mouse.last_response["left"] == class_key("first", "left", -1, True)
    mouse.move_mouse_mm(0.0, -1.0, correction=True)
    assert mouse.last_response["left"] == class_key("correction", "left", -1, False)
    assert mouse.last_slide_mm[1] == pytest.approx(-2.0)
    mouse.move_mouse_mm(0.0, 1.0, correction=True)
    assert mouse.last_response["left"] == class_key("correction", "left", +1, True)
    assert mouse.last_slide_mm[1] == pytest.approx(5.0)
