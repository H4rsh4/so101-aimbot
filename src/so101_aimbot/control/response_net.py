"""Mouse travel from a small net that also sees the previous slide.

The per-class lines of :mod:`so101_aimbot.control.response` predict the
travel from this slide alone. How much a slide loses also depends on the
slide before it on the same axis (how far it was sent, how far it went, how
long ago): slack taken up or let go. Held out over the Dell rounds of
2026-12-18, a 64x64 net with those inputs predicted corrections within
0.71 mm against 1.00 for the lines, first moves 1.30 against 1.57.

The command for a wanted travel is found by evaluating the net over a range
of slides and taking the first that reaches it; each axis is solved with the
other's slide, twice. Without a crossing the lines decide. The lines also
keep learning online as before. Trained by ``pixi run fit-response --net``.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from so101_aimbot.control.response import DirectionalResponse

GAP_MAX_S = 5.0
N_FEATURES = 14


def net_features(
    sent: np.ndarray | float, *, first: bool, fwd: bool, direction: int, reversing: bool,
    other_sent: float, prev_sent: float, prev_delivered: float, gap_s: float,
    prev2: tuple[float, float] | None = None,
) -> np.ndarray:
    """Inputs for one slide (or a range of candidate slides), all along this move's direction.

    ``prev2`` (sent, delivered of the slide before the previous one) adds
    three inputs, for nets trained with history 2.
    """
    s = np.atleast_1d(np.asarray(sent, dtype=np.float64))
    n = s.size
    f, a, r = float(first), float(fwd), float(reversing)
    gap = min(max(gap_s, 0.0), GAP_MAX_S)
    cols = [
        s, np.sqrt(np.maximum(s, 0.0)), np.full(n, f), np.full(n, a), np.full(n, float(direction)),
        np.full(n, r), np.full(n, other_sent), np.full(n, prev_sent), np.full(n, prev_delivered),
        np.full(n, prev_sent - prev_delivered), np.full(n, gap), f * s, r * s, a * s,
    ]
    if prev2 is not None:
        cols += [np.full(n, prev2[0]), np.full(n, prev2[1]), np.full(n, prev2[0] - prev2[1])]
    return np.stack(cols, axis=1)


class TravelNet:
    """An ensemble of small MLPs (SiLU), evaluated in numpy."""

    def __init__(self, path: str | Path) -> None:
        data = np.load(path)
        self.mu, self.sd = data["mu"], data["sd"]
        self.history = int(data["history"]) if "history" in data else 1
        self.layers: list[list[tuple[np.ndarray, np.ndarray]]] = []
        for m in range(int(data["members"])):
            self.layers.append([(data[f"m{m}_w{i}"], data[f"m{m}_b{i}"]) for i in range(3)])

    def __call__(self, X: np.ndarray) -> np.ndarray:
        Xn = (X - self.mu) / self.sd
        out = np.zeros(len(X))
        for layers in self.layers:
            h = Xn
            for i, (w, b) in enumerate(layers):
                h = h @ w.T + b
                if i < 2:
                    h = h / (1.0 + np.exp(-h))  # SiLU
            out += h[:, 0]
        return out / len(self.layers)


class NetResponse:
    """The response model's interface, with the net choosing the slides."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.lines = DirectionalResponse(config)
        path = Path(str(config["net"]))
        if not path.is_absolute():
            from so101_aimbot.config import REPO_ROOT

            path = REPO_ROOT / path
        self.net = TravelNet(path)
        self.grid_points = int(config.get("net_grid", 160))
        self.prev: dict[str, tuple[float, float, float] | None] = {"fwd": None, "left": None}
        self.prev2: dict[str, tuple[float, float, float] | None] = {"fwd": None, "left": None}
        self.fallbacks = 0
        self.solved = 0

    # The lines keep their interface (and keep learning) for the fallback.
    def command(self, key: str, want_mm: float) -> float:
        return self.lines.command(key, want_mm)

    def predict(self, key: str, sent_mm: float) -> float:
        return self.lines.predict(key, sent_mm)

    def update(self, key: str, sent_mm: float, delivered_mm: float) -> None:
        self.lines.update(key, sent_mm, delivered_mm)

    def to_dict(self) -> dict[str, list[float]]:
        return self.lines.to_dict()

    def observe(self, sent: tuple[float, float], delivered: tuple[float, float]) -> None:
        """Record the slide just made (fwd, left), signed, as the next one's history."""
        now = time.perf_counter()
        for i, name in enumerate(("fwd", "left")):
            if math.isfinite(sent[i]) and math.isfinite(delivered[i]):
                self.prev2[name] = self.prev[name]
                self.prev[name] = (float(sent[i]), float(delivered[i]), now)

    def reset_history(self) -> None:
        self.prev = {"fwd": None, "left": None}
        self.prev2 = {"fwd": None, "left": None}

    def _solve(self, axis: str, key: str, direction: int, want: float, other_sent: float) -> float | None:
        kind, _, _, rev = key.split("/")
        prev = self.prev[axis]
        prev2 = self.prev2[axis]
        history2 = None
        if self.net.history >= 2:
            history2 = (direction * prev2[0], direction * prev2[1]) if prev2 else (0.0, 0.0)
        lo = self.lines.min_sent_mm
        hi = want / self.lines.k_range[0] + 8.0
        grid = np.linspace(lo, hi, self.grid_points)
        X = net_features(
            grid, first=kind == "first", fwd=axis == "fwd", direction=direction, reversing=rev == "rev",
            other_sent=other_sent,
            prev_sent=direction * prev[0] if prev else 0.0,
            prev_delivered=direction * prev[1] if prev else 0.0,
            gap_s=time.perf_counter() - prev[2] if prev else GAP_MAX_S,
            prev2=history2,
        )
        pred = self.net(X)
        above = np.nonzero(pred >= want)[0]
        if above.size == 0:
            return None
        i = int(above[0])
        if i == 0:
            sent = lo
        else:
            p0, p1 = pred[i - 1], pred[i]
            sent = grid[i - 1] + (want - p0) / max(p1 - p0, 1e-9) * (grid[i] - grid[i - 1])
        return float(min(max(sent, 0.25 * want, lo), hi))

    def command_axes(
        self, items: list[tuple[str, str, int, float]], wants: dict[str, float]
    ) -> dict[str, float]:
        """Slides (along each move, mm) for ``items`` = (axis, key, direction, wanted travel)."""
        sent = {name: self.lines.command(key, w) for name, key, _, w in items}
        signed = dict(wants)
        for name, _, d, _ in items:
            signed[name] = d * sent[name]
        for _ in range(2):
            for name, key, d, w in items:
                other = "left" if name == "fwd" else "fwd"
                ow = wants[other]
                od = (1 if ow > 0 else -1) if ow != 0 else 1
                solved = self._solve(name, key, d, w, od * signed[other])
                if solved is None:
                    self.fallbacks += 1
                    continue
                self.solved += 1
                sent[name] = solved
                signed[name] = d * solved
        return sent
