"""Synthetic Gridshot-like frames with known target and crosshair positions.

Used to time and score perception without a game window, a camera or the
arm. The look follows AimCrane's Gridshot: a #11151C background with faint
grid lines, shaded #A78BFA spheres with a violet glow, and a white 16 px "+"
crosshair at the canvas centre. It is a stand-in, not a recording: confirm
results on a display capture of the real game.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

BACKGROUND_BGR = (28, 21, 17)  # #11151C
GRID_BGR = (44, 36, 31)
TARGET_BGR = np.array([250.0, 139.0, 167.0])  # #A78BFA
_LIGHT = np.array([-0.45, -0.55, 0.70])
_LIGHT = _LIGHT / np.linalg.norm(_LIGHT)
_HALF = (_LIGHT + np.array([0.0, 0.0, 1.0]))
_HALF = _HALF / np.linalg.norm(_HALF)


@dataclass(frozen=True, slots=True)
class SyntheticTarget:
    x: float
    y: float
    radius_px: float


@dataclass(frozen=True, slots=True)
class SyntheticFrame:
    image: NDArray[np.uint8]
    targets: list[SyntheticTarget]
    cursor: tuple[float, float]


def render_gridshot_frame(
    rng: np.random.Generator,
    *,
    width: int = 1920,
    height: int = 1080,
    n_targets: int = 3,
    radius_range_px: tuple[float, float] = (16.0, 30.0),
    cursor_on_target_prob: float = 0.3,
    crosshair_arm_px: int = 8,
) -> SyntheticFrame:
    """Draw one frame. The crosshair sits at the centre, as in the game.

    With probability ``cursor_on_target_prob`` one target is placed under the
    crosshair (the "about to click" state); otherwise targets avoid it.
    """
    image = np.empty((height, width, 3), dtype=np.uint8)
    image[:] = BACKGROUND_BGR
    _draw_grid(image)

    cursor = (width / 2.0, height / 2.0)
    margin = 40 + radius_range_px[1] * 2
    targets: list[SyntheticTarget] = []
    on_target = rng.random() < cursor_on_target_prob
    attempts = 0
    while len(targets) < n_targets and attempts < 1000:
        attempts += 1
        radius = float(rng.uniform(*radius_range_px))
        if on_target and not targets:
            offset = rng.uniform(0.0, 0.5 * radius, size=2)
            x, y = cursor[0] + offset[0], cursor[1] + offset[1]
        else:
            x = float(rng.uniform(margin, width - margin))
            y = float(rng.uniform(margin, height - margin))
            if math.hypot(x - cursor[0], y - cursor[1]) < radius + 4 * crosshair_arm_px:
                continue
        if any(math.hypot(x - t.x, y - t.y) < 3.0 * max(radius, t.radius_px) for t in targets):
            continue
        targets.append(SyntheticTarget(x, y, radius))

    for target in targets:
        _draw_sphere(image, target)
    _draw_crosshair(image, cursor, crosshair_arm_px)
    return SyntheticFrame(image=image, targets=targets, cursor=cursor)


def _draw_grid(image: NDArray[np.uint8]) -> None:
    height, width = image.shape[:2]
    step = max(40, height // 12)
    for x in range(step // 2, width, step):
        cv2.line(image, (x, 0), (x, height - 1), GRID_BGR, 1)
    for y in range(step // 2, height, step):
        cv2.line(image, (0, y), (width - 1, y), GRID_BGR, 1)


def _draw_sphere(image: NDArray[np.uint8], target: SyntheticTarget) -> None:
    height, width = image.shape[:2]
    radius = target.radius_px
    glow = 1.8 * radius
    x0 = max(0, int(math.floor(target.x - glow)))
    x1 = min(width, int(math.ceil(target.x + glow)) + 1)
    y0 = max(0, int(math.floor(target.y - glow)))
    y1 = min(height, int(math.ceil(target.y + glow)) + 1)
    if x0 >= x1 or y0 >= y1:
        return

    ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    dx = (xs - target.x) / radius
    dy = (ys - target.y) / radius
    dist = np.hypot(dx, dy)
    patch = image[y0:y1, x0:x1].astype(np.float64)

    # Violet glow outside the rim.
    glow_alpha = 0.35 * np.exp(-np.clip(dist - 1.0, 0.0, None) / 0.25)
    glow_alpha[dist < 1.0] = 0.0
    patch = patch * (1.0 - glow_alpha[..., None]) + TARGET_BGR * 0.6 * glow_alpha[..., None]

    # Lambert shading plus a specular highlight inside the disc.
    nz = np.sqrt(np.clip(1.0 - dist * dist, 0.0, 1.0))
    normal = np.stack([dx, dy, nz], axis=-1)
    diffuse = np.clip(normal @ _LIGHT, 0.0, 1.0)
    specular = np.clip(normal @ _HALF, 0.0, 1.0) ** 40
    shade = 0.45 + 0.55 * diffuse
    sphere = TARGET_BGR * shade[..., None] + 255.0 * 0.45 * specular[..., None]
    edge = np.clip((1.0 - dist) * radius + 0.5, 0.0, 1.0)  # anti-aliased rim
    patch = patch * (1.0 - edge[..., None]) + sphere * edge[..., None]

    image[y0:y1, x0:x1] = np.clip(patch, 0.0, 255.0).astype(np.uint8)


def _draw_crosshair(
    image: NDArray[np.uint8], center: tuple[float, float], arm_px: int
) -> None:
    cx, cy = int(round(center[0])), int(round(center[1]))
    white = (255, 255, 255)
    cv2.line(image, (cx - arm_px, cy), (cx + arm_px, cy), white, 2)
    cv2.line(image, (cx, cy - arm_px), (cx, cy + arm_px), white, 2)
