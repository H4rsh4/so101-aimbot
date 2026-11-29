import numpy as np
import pytest

import so101_aimbot.perception.camera as camera_mod
from so101_aimbot.perception.camera import Camera


class _FakeSct:
    def __init__(self, monitors: list[dict[str, int]]) -> None:
        self.monitors = monitors
        self.closed = False
        self.grabs = 0

    def grab(self, monitor: dict[str, int]) -> np.ndarray:
        self.grabs += 1
        height = monitor["height"]
        width = monitor["width"]
        bgra = np.zeros((height, width, 4), dtype=np.uint8)
        bgra[..., 0] = 10
        bgra[..., 1] = 20
        bgra[..., 2] = 30
        bgra[..., 3] = 255
        return bgra

    def close(self) -> None:
        self.closed = True


def _monitors() -> list[dict[str, int]]:
    return [
        {"left": 0, "top": 0, "width": 1920, "height": 1080},
        {"left": 0, "top": 0, "width": 8, "height": 4},
    ]


def test_display_read_converts_bgra_to_bgr(monkeypatch: pytest.MonkeyPatch) -> None:
    sct = _FakeSct(_monitors())
    monkeypatch.setattr(camera_mod.mss, "mss", lambda: sct)

    cam = Camera(source="display", index=0, config={})
    try:
        frame = cam.read()
        latest = cam.read_latest()
    finally:
        cam.release()

    assert cam.width == 8
    assert cam.height == 4
    assert frame.shape == (4, 8, 3)
    assert frame[0, 0].tolist() == [10, 20, 30]
    assert latest.shape == frame.shape
    assert sct.grabs == 2
    assert sct.closed


def test_display_index_out_of_range(monkeypatch: pytest.MonkeyPatch) -> None:
    sct = _FakeSct(_monitors())
    monkeypatch.setattr(camera_mod.mss, "mss", lambda: sct)

    with pytest.raises(RuntimeError, match=r"index 3 is out of range \(1 monitor"):
        Camera(source="display", index=3, config={})

    assert sct.closed
