"""How far the mouse really goes for a given slide, learned per direction class.

Each class is (move kind, axis, direction, continuing or reversing): first
moves and corrections behave differently (corrections are short and lose
most of their travel to breakaway), the two axes differ, and forward/back is
lopsided (gravity on the lift and elbow). Within a class the delivered
travel is close to a line in the travel sent,

    delivered = k * sent + c        (both along the move, mm)

so the slide to send for a wanted travel is ``(want - c) / k``. The lines
start from a fit of logged rounds (configs/response_model.json) and are
refined online, after every slide, from the arm mouse's counts by recursive
least squares with forgetting.

Axes are the mouse's own: ``fwd`` (MouseController's forward_mm) and
``left`` (left_mm); direction +1 or -1 along them.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

KINDS = ("first", "correction")
AXES = ("fwd", "left")


def class_key(kind: str, axis: str, direction: int, reversing: bool) -> str:
    return f"{kind}/{axis}/{'+' if direction > 0 else '-'}/{'rev' if reversing else 'cont'}"


class DirectionalResponse:
    def __init__(self, config: dict[str, Any]) -> None:
        self.forgetting = float(config.get("forgetting", 0.97))
        self.k_range = tuple(float(v) for v in config.get("k_range", (0.3, 2.0)))
        self.min_sent_mm = float(config.get("min_sent_mm", 0.3))
        # Prior spread of k and c: how far a few slides may move them.
        self.prior_var = np.diag([float(config.get("k_var", 0.02)), float(config.get("c_var", 0.5))])
        init = dict(config.get("classes") or {})
        path = config.get("init")
        if path:
            file = Path(path)
            if not file.is_absolute():
                from so101_aimbot.config import REPO_ROOT

                file = REPO_ROOT / file
            init = {**json.loads(file.read_text(encoding="utf-8"))["classes"], **init}
        self.classes: dict[str, dict[str, Any]] = {}
        for key, kc in init.items():
            self.classes[key] = {"theta": np.array([float(kc[0]), float(kc[1])]), "P": self.prior_var.copy(), "n": 0}

    def _get(self, key: str) -> dict[str, Any]:
        if key not in self.classes:
            # Unseen class: assume the mouse follows the command.
            self.classes[key] = {"theta": np.array([1.0, 0.0]), "P": self.prior_var.copy() * 4, "n": 0}
        return self.classes[key]

    def command(self, key: str, want_mm: float) -> float:
        """Slide (mm, along the move) expected to deliver ``want_mm`` (> 0)."""
        k, c = self._get(key)["theta"]
        k = min(max(k, self.k_range[0]), self.k_range[1])
        sent = (want_mm - c) / k
        # If the line says even a tiny slide overshoots, still send something
        # small the right way; never more than a plausible worst case.
        return min(max(sent, 0.25 * want_mm, self.min_sent_mm), want_mm / self.k_range[0] + 8.0)

    def predict(self, key: str, sent_mm: float) -> float:
        k, c = self._get(key)["theta"]
        return k * sent_mm + c

    def update(self, key: str, sent_mm: float, delivered_mm: float) -> None:
        """Recursive least squares step for one slide (both along the move)."""
        if not (math.isfinite(sent_mm) and math.isfinite(delivered_mm)) or sent_mm < self.min_sent_mm:
            return
        # A wild outlier (a slip, a target switch upstream) would pull hard.
        if abs(delivered_mm - self.predict(key, sent_mm)) > max(4.0, 0.6 * sent_mm):
            return
        cls = self._get(key)
        x = np.array([sent_mm, 1.0])
        P, theta, lam = cls["P"], cls["theta"], self.forgetting
        gain = P @ x / (lam + x @ P @ x)
        theta = theta + gain * (delivered_mm - x @ theta)
        theta[0] = min(max(theta[0], self.k_range[0]), self.k_range[1])
        P = (P - np.outer(gain, x @ P)) / lam
        # Keep the uncertainty bounded so a class never stops learning or runs away.
        P = np.clip(P, -self.prior_var * 4, self.prior_var * 4)
        cls.update(theta=theta, P=P, n=cls["n"] + 1)

    def to_dict(self) -> dict[str, list[float]]:
        return {key: [round(float(v["theta"][0]), 4), round(float(v["theta"][1]), 4), v["n"]]
                for key, v in sorted(self.classes.items())}
