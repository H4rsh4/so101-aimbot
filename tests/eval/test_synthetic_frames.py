"""The synthetic frames used by bench-perception must be detectable."""

from __future__ import annotations

import math

import numpy as np

from so101_aimbot.config import load_config
from so101_aimbot.eval.synthetic import render_gridshot_frame
from so101_aimbot.perception.detect import detect_cursor, detect_targets


def test_frames_are_reproducible() -> None:
    a = render_gridshot_frame(np.random.default_rng(3), width=640, height=360)
    b = render_gridshot_frame(np.random.default_rng(3), width=640, height=360)
    assert np.array_equal(a.image, b.image)
    assert a.targets == b.targets
    assert a.cursor == (320.0, 180.0)


def test_detector_finds_most_synthetic_targets_and_the_crosshair() -> None:
    cfg = load_config("perception")
    rng = np.random.default_rng(0)
    found = total = cursors = 0
    for _ in range(8):
        frame = render_gridshot_frame(rng, cursor_on_target_prob=0.0)
        targets = detect_targets(frame.image, config=cfg)
        total += len(frame.targets)
        for truth in frame.targets:
            if any(math.hypot(t.x - truth.x, t.y - truth.y) <= truth.radius_px for t in targets):
                found += 1
        cursor = detect_cursor(frame.image, config=cfg)
        if cursor is not None and math.hypot(cursor.x - frame.cursor[0], cursor.y - frame.cursor[1]) < 3:
            cursors += 1
    # Loose floor: this guards the benchmark's input, not detector quality.
    assert found / total >= 0.6
    assert cursors == 8
