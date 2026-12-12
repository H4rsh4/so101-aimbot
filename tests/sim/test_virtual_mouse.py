from __future__ import annotations

import pytest

from so101_aimbot.sim import virtual_mouse as vm


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int, int]]:
    log: list[tuple[str, int, int]] = []
    monkeypatch.setattr(vm, "move_counts", lambda dx, dy: log.append(("move", dx, dy)))
    monkeypatch.setattr(vm, "press", lambda: log.append(("press", 0, 0)))
    monkeypatch.setattr(vm, "release", lambda: log.append(("release", 0, 0)))
    monkeypatch.setattr(vm, "cursor_hidden", lambda: True)
    return log


def test_small_moves_add_up_to_whole_counts(sent: list[tuple[str, int, int]]) -> None:
    mouse = vm.VirtualMouse(counts_per_inch=254.0)  # 10 counts per mm
    exact = [0.0, 0.0]
    for i in range(400):
        step = (0.031 * (1 + i % 3), -0.017)
        mouse.travel(*step)
        exact[0] += 10 * step[0]
        exact[1] += 10 * step[1]
        # Within half a count of the exact travel, however small each move is.
        assert abs(mouse.sent[0] - exact[0]) <= 0.5 + 1e-9 and abs(mouse.sent[1] - exact[1]) <= 0.5 + 1e-9
    assert sum(e[1] for e in sent) == mouse.sent[0] and sum(e[2] for e in sent) == mouse.sent[1]


def test_mouse_stops_for_good_once_the_cursor_shows(
    sent: list[tuple[str, int, int]], monkeypatch: pytest.MonkeyPatch
) -> None:
    mouse = vm.VirtualMouse(counts_per_inch=254.0)
    mouse.button(True)
    monkeypatch.setattr(vm, "cursor_hidden", lambda: False)  # the round ended
    mouse.travel(5.0, 0.0)
    mouse.button(False)  # a held button is still released
    mouse.button(True)
    monkeypatch.setattr(vm, "cursor_hidden", lambda: True)
    mouse.travel(5.0, 0.0)

    assert not mouse.enabled
    assert [e[0] for e in sent] == ["press", "release"]
    assert mouse.clicks == 1
