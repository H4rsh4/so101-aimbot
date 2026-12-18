"""Lost motion on one mouse axis, modelled as a play operator.

Reversing direction first takes up ``width_mm`` of command before the mouse
moves; after that it moves ``gain`` times the command. The position within
the slack is tracked across every slide, so a small correction that the
mouse never followed still counts. When the arm stops, the slack backs off
by ``relax_mm`` (the windup springs back), so even a slide that continues
the same way first takes that up. ``observe`` refines width and gain from
measured travel (the screen, or the mouse's own counts).
"""

from __future__ import annotations

import math
from typing import Any, Mapping


class PlayAxis:
    def __init__(self, config: Mapping[str, Any], name: str = "slack") -> None:
        self.width_mm = float(config.get("width_mm", 0.0))
        self.gain = float(config.get("gain", 1.0))
        self.adapt_rate = float(config.get("adapt_rate", 0.0))
        self.max_width_mm = float(config.get("max_width_mm", 20.0))
        self.gain_range = tuple(float(v) for v in config.get("gain_range", (0.6, 1.4)))
        # Short corrections lose a millimetre or two to breakaway, so only
        # longer continuing slides say anything about the gain.
        self.gain_min_slide_mm = float(config.get("gain_min_slide_mm", 0.0))
        # Relaxation is modelled (and learned) only when configured.
        self.learn_relax = "relax_mm" in config
        self.relax_mm = float(config.get("relax_mm", 0.0))
        lo, hi = self.gain_range
        if not (0 <= self.width_mm <= self.max_width_mm and 0 < lo <= self.gain <= hi
                and 0 <= self.adapt_rate <= 1 and 0 <= self.relax_mm <= 0.5 * self.width_mm + 1e-9):
            raise ValueError(f"Invalid {name} settings")
        # Where the slack sits, from -1 (taken up by negative moves) to +1.
        self.u = 0.0
        # The last slide's command, starting slack and predicted travel, kept
        # until ``observe`` reports what it achieved.
        self.pending: tuple[float, float, float] | None = None
        # Slack state before the most recent slide and its predicted travel.
        self.last: dict[str, float] | None = None

    def reset(self) -> None:
        """After a lift, where the slack settles is unknown: assume the middle."""
        self.u = 0.0
        self.pending = None

    def command(self, want_mm: float, tolerance_mm: float) -> float:
        """The command that should move the mouse ``want_mm``: inverse of the play operator."""
        if abs(want_mm) <= tolerance_mm:
            return want_mm
        half = 0.5 * self.width_mm
        return want_mm / self.gain + math.copysign(half, want_mm) - self.u * half

    def advance(self, x_mm: float) -> float:
        """Move the state by a sent command; return the predicted travel."""
        half = 0.5 * self.width_mm
        s0 = self.u * half
        s1 = min(max(s0 + x_mm, -half), half)
        predicted = self.gain * (x_mm + s0 - s1)
        self.last = {"u": self.u, "width_mm": self.width_mm, "gain": self.gain,
                     "relax_mm": self.relax_mm, "predicted_mm": predicted}
        self.pending = (x_mm, self.u, predicted)
        if half > 0:
            self.u = self._relaxed(s1 / half)
        elif x_mm:
            self.u = math.copysign(1.0, x_mm)
        return predicted

    def _relaxed(self, u: float) -> float:
        """The state once the arm stops and the windup backs off by ``relax_mm``."""
        if self.width_mm <= 0 or not u:
            return u
        back = 2.0 * self.relax_mm / self.width_mm
        return math.copysign(max(0.0, abs(u) - back), u)

    def observe(self, achieved_mm: float) -> dict[str, float] | None:
        """Learn from how far the mouse actually went on the last slide.

        A slide that had to take up most of the slack updates the width; one
        that started with the slack already taken up updates the gain.
        Returns the update, or None when the observation was skipped.
        """
        pending, self.pending = self.pending, None
        if pending is None or self.adapt_rate <= 0:
            return None
        x, u0, predicted = pending
        o = float(achieved_mm)
        if abs(x) < 1.0 or not math.isfinite(o):
            return None
        sign = 1.0 if x > 0 else -1.0
        # A large disagreement, or travel the wrong way, most likely means the
        # tracker switched to another sphere.
        if abs(o - predicted) > max(5.0, 0.6 * abs(x)) or sign * o < -0.5:
            return None
        moved = sign * o > 0.3
        share = 0.5 * (1.0 - sign * u0)  # of the width this slide had to take up
        rate = self.adapt_rate
        width, gain = self.width_mm, self.gain
        if share >= 0.5:
            # Nothing predicted and nothing seen says only that the slack is at
            # least this wide; anything else gives an estimate.
            if moved or abs(predicted) > 0.3:
                seen = max(0.0, abs(x) - max(sign * o, 0.0) / gain) / share
                width = min(max(width + rate * (seen - width), 0.0), self.max_width_mm)
        elif abs(x) >= self.gain_min_slide_mm:
            if share * width <= self.relax_mm + 0.1 * width and moved and abs(predicted) > 1e-9:
                free = abs(x) - share * width
                # A much smaller response than predicted means the slack had
                # relaxed (after a click, say), not that the gain dropped.
                if free > 1.0 and 0.6 <= o / predicted <= 1.5:
                    lo, hi = self.gain_range
                    gain = min(max(gain + rate * (sign * o / free - gain), lo), hi)
        elif self.learn_relax and (moved or abs(predicted) > 0.3):
            # A short slide the same way: what it took up beyond the model's
            # expectation is relaxation the model missed.
            taken = max(0.0, abs(x) - max(sign * o, 0.0) / gain)
            self.relax_mm = min(max(self.relax_mm + rate * (taken - share * width), 0.0), 0.5 * width)
        self.width_mm, self.gain = width, gain
        if moved:
            self.u = self._relaxed(sign)
        elif width > 0:
            self.u = self._relaxed(min(max(u0 + 2.0 * x / width, -1.0), 1.0))
        return {"width_mm": width, "gain": gain, "relax_mm": self.relax_mm,
                "observed_mm": o, "predicted_mm": predicted}

    def settle(self, sign: float, moved: bool, pushed_mm: float) -> None:
        """After a creep: the slack is taken up if the mouse moved, else partly."""
        if moved:
            self.u = self._relaxed(sign)
        elif self.width_mm > 0:
            self.u = self._relaxed(min(max(self.u + 2.0 * pushed_mm / self.width_mm, -1.0), 1.0))
        self.pending = None
