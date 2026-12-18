"""Open, set up and read AimCrane's Gridshot (https://aimcrane.com/aim-trainer).

The game runs entirely in the browser, so the code can drive it: pick the
mode, length, target size and sensitivity profile, find the canvas on screen,
take pointer lock with a real click, watch for the end of the round and read
the official result. It also works out the scales the planner needs from those
settings instead of measuring them.

Facts about the game come from its script, ``/_astro/island.C2er4Pc2.js``
(read 2026-10-06 and again 2026-12-12). If that file name changes the game
may have changed; ``AimCraneSession.open`` warns.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import asdict, dataclass, replace
from typing import Any

import cv2
import mss
import numpy as np

from so101_aimbot.config import load_config
from so101_aimbot.planning.calibrate import MM_PER_INCH, MouseCursorCalibration, focal_px_from_fov
from so101_aimbot.sim import virtual_mouse as vm

GAME_SCRIPT = "island.C2er4Pc2.js"

# Sensitivity profiles from the game script: degrees of turn per count at
# sens 1, and the horizontal FOV the arena then uses.
PROFILES: dict[str, dict[str, float]] = {
    "CS2 / CS:GO": {"yaw": 0.022, "hfov": 106.26, "default_sens": 1.5},
    "Valorant": {"yaw": 0.07, "hfov": 103.0, "default_sens": 0.4},
    "Apex Legends": {"yaw": 0.022, "hfov": 110.0, "default_sens": 1.5},
    "Overwatch 2": {"yaw": 0.0066, "hfov": 103.0, "default_sens": 5.0},
    "Call of Duty (MW / Warzone)": {"yaw": 0.0066, "hfov": 80.0, "default_sens": 5.0},
    "Fortnite": {"yaw": 0.005715, "hfov": 80.0, "default_sens": 7.0},
}
DEFAULT_PROFILE = "CS2 / CS:GO"
TITLE = "SO101-AIMCRANE"


@dataclass(frozen=True, slots=True)
class GameSettings:
    url: str = "https://aimcrane.com/aim-trainer"
    browser: str = "chrome"
    mode: str = "Gridshot"
    length_s: int = 30
    target_size: str = "Medium"
    # None plays with the page's defaults (CS2 at 1.5).
    match_game: str | None = "Call of Duty (MW / Warzone)"
    sensitivity: float = 5.0
    # Canvas width in physical screen pixels (16:9). None fills most of the
    # maximized window: 92% of its width or 82% of its height, whichever is less.
    canvas_width: int | None = None

    @classmethod
    def from_config(cls, config: dict[str, Any] | None = None) -> GameSettings:
        cfg = config if config is not None else load_config("aimcrane")
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in cfg.items() if k in known})

    def smooth(self) -> GameSettings:
        """Double the physical aiming margin in both the game and the planner."""
        if self.match_game is None:
            raise ValueError("--smooth requires a sensitivity profile in configs/aimcrane.yaml")
        return replace(self, sensitivity=self.sensitivity * 0.5)

    @property
    def deg_per_count(self) -> float:
        if self.match_game is None:
            p = PROFILES[DEFAULT_PROFILE]
            return p["yaw"] * p["default_sens"]
        return PROFILES[self.match_game]["yaw"] * self.sensitivity

    @property
    def hfov_deg(self) -> float:
        return PROFILES[self.match_game or DEFAULT_PROFILE]["hfov"]


@dataclass(frozen=True, slots=True)
class Canvas:
    """The game canvas in physical screen pixels (what mss captures)."""

    left: int
    top: int
    width: int
    height: int

    def region(self) -> dict[str, int]:
        return {"left": self.left, "top": self.top, "width": self.width, "height": self.height}

    @property
    def center(self) -> tuple[int, int]:
        return self.left + self.width // 2, self.top + self.height // 2


def calibration_for(
    settings: GameSettings, canvas_width_px: float, mouse_counts_per_inch: float
) -> MouseCursorCalibration:
    """Planner scales from the game settings, the canvas size and the mouse CPI.

    One count turns the view ``deg_per_count``; at the screen centre that is
    ``focal_px * radians`` canvas pixels, the unit the planner's perspective
    model works in.
    """
    focal = focal_px_from_fov(settings.hfov_deg, canvas_width_px)
    px_per_count = focal * math.radians(settings.deg_per_count)
    px_per_mm = px_per_count * mouse_counts_per_inch / MM_PER_INCH
    return MouseCursorCalibration(px_per_mm_x=px_per_mm, px_per_mm_y=px_per_mm, focal_px=focal)


def perception_overrides() -> dict[str, Any]:
    """The capture is exactly the canvas, so the crosshair is its centre."""
    return {
        "perspective_warp": False,
        "cursor_mode": "center",
        "cursor_offset_x": 0.0,
        "cursor_offset_y": 0.0,
    }


_RESULT_PATTERNS = {
    "score": r"Score:\s*([\d,]+)",
    "hits": r"Hits\s*([\d,]+)",
    "misses": r"Misses\s*([\d,]+)",
    "accuracy_pct": r"Accuracy\s*([\d.]+)\s*%",
    "per_hit_ms": r"Per hit\s*([\d,.]+)\s*ms",
}


def parse_results(text: str) -> dict[str, float]:
    """Pull the end-of-round numbers out of the page text.

    The live counters above the canvas also say "Hits" and "Misses", so only
    the text from the "Score:" title on (the results panel) is read.
    """
    out: dict[str, float] = {}
    start = text.find("Score:")
    if start < 0:
        return out
    text = text[start:]
    for key, pattern in _RESULT_PATTERNS.items():
        match = re.search(pattern, text)
        if match:
            out[key] = float(match.group(1).replace(",", ""))
    return out


class AimCraneSession:
    """One browser window with the game, set up and ready to play."""

    def __init__(self, settings: GameSettings) -> None:
        self.settings = settings
        self.canvas: Canvas | None = None
        self.script_ok = True
        self._pw: Any = None
        self._browser: Any = None
        self.page: Any = None

    # ------------------------------------------------------------------ setup

    def open(self) -> Canvas:
        from playwright.sync_api import sync_playwright

        vm.make_dpi_aware()
        s = self.settings
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(
            channel=s.browser, headless=False, args=["--start-maximized"]
        )
        self.page = self._browser.new_context(no_viewport=True).new_page()
        page = self.page
        page.goto(s.url, wait_until="networkidle")
        scripts = page.evaluate("[...document.scripts].map(x => x.src).join(' ')")
        self.script_ok = GAME_SCRIPT in page.content() or GAME_SCRIPT in scripts
        if not self.script_ok:
            print(f"warning: {GAME_SCRIPT} not found; the game may have changed")

        page.get_by_label(s.mode, exact=True).check()
        page.get_by_role("button", name=f"{s.length_s} s").click()
        page.get_by_role("button", name=s.target_size, exact=True).click()
        match = page.get_by_label("Move the crosshair exactly like my game")
        if s.match_game is None:
            match.uncheck()
        else:
            match.check()
            page.locator("select").first.select_option(label=s.match_game)
            sens = page.get_by_label("In-game sensitivity")
            sens.fill(f"{s.sensitivity:g}")
            sens.press("Tab")

        page.evaluate(f"document.title = '{TITLE}'")
        time.sleep(0.3)
        # The title change and the focus switch can both lag (one open in four
        # failed on 2026-12-18), so try a few times.
        for _ in range(5):
            if vm.bring_window_to_front(TITLE):
                break
            time.sleep(0.4)
        else:
            raise RuntimeError("Could not bring the game window to the front")
        time.sleep(0.5)
        self._expand_canvas()
        self.canvas = self._find_canvas()
        return self.canvas

    def _expand_canvas(self) -> None:
        """Size the game field (16:9): ``settings.canvas_width`` physical pixels, or by
        default widen it to fill most of the maximized viewport.

        The canvas fills its parent, a 16:9 box that clips (overflow hidden),
        and the game renders at that box's size on resize. So the box is sized,
        not the canvas: a canvas stretched past its box renders blurred and is
        cut off (on a 1080p screen the card's padding made it so, and the
        canvas could not be found).
        """
        canvas = self.page.locator("canvas").first
        canvas.evaluate(
            """(c, physicalW) => {
                const box = c.parentElement;
                const view = document.documentElement;
                const fixed = physicalW !== null;
                let targetW = fixed
                    ? Math.round(physicalW / window.devicePixelRatio)
                    : Math.floor(Math.min(view.clientWidth * 0.92,
                                          view.clientHeight * 0.82 * 16 / 9));
                // The whole field must be on screen to be captured.
                targetW = Math.min(targetW, view.clientWidth - 4,
                                   Math.floor((view.clientHeight - 4) * 16 / 9));
                if (!fixed && targetW <= box.getBoundingClientRect().width) return;
                for (let el = box.parentElement; el && el !== document.body; el = el.parentElement) {
                    if (Number.isFinite(parseFloat(getComputedStyle(el).maxWidth))) {
                        el.style.maxWidth = 'none';
                    }
                }
                box.style.width = targetW + 'px';
                box.style.maxWidth = 'none';
                box.style.marginLeft = 'auto';
                box.style.marginRight = 'auto';
                window.dispatchEvent(new Event('resize'));
            }""",
            self.settings.canvas_width,
        )
        time.sleep(0.3)

    def _find_canvas(self) -> Canvas:
        """Outline the canvas in green for a moment and find it on screen."""
        canvas = self.page.locator("canvas").first
        canvas.evaluate("c => c.scrollIntoView({block: 'center'})")
        canvas.evaluate("c => { c.style.outline = '6px solid rgb(0,255,0)'; c.style.outlineOffset = '-6px'; }")
        time.sleep(0.4)
        try:
            with mss.MSS() as sct:
                # The whole desktop: Chrome may open on any monitor.
                monitor = sct.monitors[0]
                shot = np.asarray(sct.grab(monitor))[:, :, :3]
        finally:
            canvas.evaluate("c => { c.style.outline = ''; c.style.outlineOffset = ''; }")
        green = ((shot[:, :, 1] > 200) & (shot[:, :, 0] < 90) & (shot[:, :, 2] < 90)).astype(np.uint8)
        count, _, stats, _ = cv2.connectedComponentsWithStats(green)
        if count < 2:
            raise RuntimeError("Game canvas not found on screen")
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        x, y, w, h = (int(v) for v in stats[best, :4])
        if w < 400 or abs(w / h - 16.0 / 9.0) > 0.05:
            raise RuntimeError(f"Found a {w}x{h} region, not the 16:9 game canvas")
        return Canvas(left=monitor["left"] + x, top=monitor["top"] + y, width=w, height=h)

    def arm(self) -> None:
        """Press Start, then click the field for pointer lock (not a scored shot)."""
        assert self.canvas is not None
        self.page.get_by_role("button", name="Start").click()
        time.sleep(0.3)
        # The lock click sometimes goes unanswered (about 1 start in 4 on
        # 2026-12-18), so click again, but only while the page is not locked:
        # a click on a locked game is a shot.
        for _ in range(3):
            vm.bring_window_to_front(TITLE)
            vm.click_at(*self.canvas.center)
            deadline = time.perf_counter() + 1.5
            while time.perf_counter() < deadline:
                if self.locked() and vm.cursor_hidden():
                    return
                time.sleep(0.05)
            if self.locked():
                break
        raise RuntimeError("The game did not take pointer lock")

    # ------------------------------------------------------------------ state

    def locked(self) -> bool:
        return bool(self.page.evaluate("document.pointerLockElement !== null"))

    def page_text(self) -> str:
        return str(self.page.inner_text("body"))

    def finished(self) -> bool:
        """The round is over once the game lets go of pointer lock.

        Cheap to poll; reading the page text would make Chrome lay out the
        whole page on every check while it renders the game.
        """
        return not self.locked()

    def results(self, timeout_s: float = 3.0, screenshot: str | None = None) -> dict[str, float]:
        """The official end-of-round numbers, optionally with a screenshot."""
        deadline = time.perf_counter() + timeout_s
        text = ""
        while time.perf_counter() < deadline:
            text = self.page_text()
            if "Score:" in text:
                break
            time.sleep(0.1)
        out = parse_results(text)
        start = text.find("Score:")
        out["raw_text"] = text[start : start + 400] if start >= 0 else ""  # type: ignore[assignment]
        if screenshot is not None and start >= 0:
            # Bring the result cards (Hits ... Per hit) fully into view.
            self.page.get_by_text("Per hit", exact=True).last.evaluate(
                "e => e.scrollIntoView({block: 'center'})"
            )
            time.sleep(0.2)
            self.page.screenshot(path=screenshot)
        return out

    def close(self) -> None:
        if self._browser is not None:
            self._browser.close()
            self._browser = None
        if self._pw is not None:
            self._pw.stop()
            self._pw = None

    def describe(self) -> dict[str, Any]:
        return {
            "settings": asdict(self.settings),
            "deg_per_count": self.settings.deg_per_count,
            "hfov_deg": self.settings.hfov_deg,
            "canvas": asdict(self.canvas) if self.canvas else None,
            "game_script_seen": self.script_ok,
        }
