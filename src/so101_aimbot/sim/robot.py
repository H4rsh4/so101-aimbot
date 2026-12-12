"""LeRobot-like robot and screen-capture stand-ins backed by ``SimWorld``."""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from so101_aimbot.eval.synthetic import (
    BACKGROUND_BGR,
    SyntheticTarget,
    _draw_crosshair,
    _draw_grid,
    _draw_sphere,
)
from so101_aimbot.sim.world import SimWorld


class _SimBus:
    def enable_torque(self, *_: Any) -> None:
        pass

    def disable_torque(self, *_: Any) -> None:
        pass


class SimRobot:
    """Drop-in for LeRobot's SO101Follower as ``ArmController`` uses it."""

    def __init__(self, world: SimWorld) -> None:
        self.world = world
        self.bus = _SimBus()

    def connect(self, calibrate: bool = False) -> None:
        self.world.advance()

    def disconnect(self) -> None:
        pass

    def get_observation(self) -> dict[str, float]:
        self.world.advance()
        observation = self.world.joints()
        time.sleep(self.world.cfg.bus_read_s)
        return observation

    def send_action(self, action: dict[str, float]) -> dict[str, float]:
        self.world.advance()
        self.world.set_goals(action)
        time.sleep(self.world.cfg.bus_write_s)
        return dict(action)


class _Sprite:
    """A pre-rendered sphere: out = background * (1 - alpha) + color."""

    def __init__(self, radius: float) -> None:
        half = int(np.ceil(1.8 * radius)) + 2
        size = 2 * half + 1
        renders = []
        for value in (0, 255):
            canvas = np.full((size, size, 3), value, dtype=np.uint8)
            _draw_sphere(canvas, SyntheticTarget(float(half), float(half), radius))
            renders.append(canvas.astype(np.float32))
        self.half = half
        self.color = renders[0]
        self.alpha = np.clip(1.0 - (renders[1] - renders[0]) / 255.0, 0.0, 1.0)


class SimDisplay:
    """Frame source showing the game as the screen did ``display_latency_s`` ago."""

    def __init__(self, world: SimWorld) -> None:
        self.world = world
        cfg = world.cfg
        self.width = cfg.width
        self.height = cfg.height
        self.source = "sim"
        self._background = np.empty((cfg.height, cfg.width, 3), dtype=np.uint8)
        self._background[:] = BACKGROUND_BGR
        _draw_grid(self._background)
        self._sprites: dict[float, _Sprite] = {}

    def _sprite(self, radius: float) -> _Sprite:
        key = round(radius * 2.0) / 2.0
        sprite = self._sprites.get(key)
        if sprite is None:
            sprite = self._sprites[key] = _Sprite(key)
        return sprite

    def render(self, when: float) -> NDArray[np.uint8]:
        frame = self._background.copy()
        for x, y, radius in self.world.seen_at(when):
            sprite = self._sprite(radius)
            x0, y0 = int(round(x)) - sprite.half, int(round(y)) - sprite.half
            size = sprite.color.shape[0]
            fx0, fy0 = max(0, x0), max(0, y0)
            fx1, fy1 = min(self.width, x0 + size), min(self.height, y0 + size)
            if fx0 >= fx1 or fy0 >= fy1:
                continue
            sx, sy = fx0 - x0, fy0 - y0
            region = (slice(fy0, fy1), slice(fx0, fx1))
            crop = (slice(sy, sy + fy1 - fy0), slice(sx, sx + fx1 - fx0))
            blended = frame[region] * (1.0 - sprite.alpha[crop]) + sprite.color[crop]
            frame[region] = np.clip(blended, 0.0, 255.0).astype(np.uint8)
        _draw_crosshair(frame, (self.width / 2.0, self.height / 2.0), 8)
        return frame

    def read(self) -> NDArray[np.uint8]:
        started = time.perf_counter()
        self.world.advance(started)
        frame = self.render(started - self.world.cfg.display_latency_s)
        remaining = self.world.cfg.capture_s - (time.perf_counter() - started)
        if remaining > 0.0:
            time.sleep(remaining)
        return frame

    def read_latest(self, *, drain: int = 0) -> NDArray[np.uint8]:
        return self.read()

    def release(self) -> None:
        pass


def save_frame(path: str, frame: NDArray[np.uint8]) -> None:
    cv2.imwrite(path, frame)
