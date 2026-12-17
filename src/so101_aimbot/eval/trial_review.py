"""Line a recorded trial's videos up with its logs and cut them for review.

``pixi run trial-review outputs/bench/<run_id>`` (``pixi run trial`` runs it
after the round) writes ``<run>/video/review/``:

``index.html``
    Every clip and still below, with each target's moves as numbers.
``review.mp4``
    The whole round in real time: the game canvas on top, the cameras below,
    the current target, move and phase in the header, the run's timeline
    (targets, arm motion, clicks) at the bottom.
``tNNN_<tag>.mp4`` and ``tNNN_<tag>.jpg``
    For each target that needed corrections or was aborted (worst first), a
    slow-motion clip, and its key instants (each move's decision frame and
    settled frame) side by side. One clean first-move hit is cut too, for
    comparison.
``sync.json``
    Each stream's delay and how it was found.

Timing: every frame carries the wall clock at which ffmpeg received it, and
``meta.json`` has the wall clock of the logs' ``t_s = 0``, which puts frames
on the logs' time axis. A camera's frames arrive some time after the light
hit the sensor (USB, Wi-Fi), and the game redraws some time after the mouse
moved. That delay is measured per stream: it is the shift that best lines up
the stream's frame-to-frame motion with the arm's logged motion intervals
(the ``moves.csv`` motion phase). The shift includes the servos' lag behind
the command, so the overlays match what each view shows.

On the game view, a yellow ring marks where the decision frame saw the
target (the move's ask) and a red ring where the target was when the arm had
settled (what the move left over: the next move's ask, or the final offset).
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

from so101_aimbot.eval.recorder import DEFAULT_BENCH_DIR
from so101_aimbot.eval.trial_capture import encoder_args, encoder_works, find_tool, frame_times

OUT_FPS = 30.0
WIDTH = 1280
HEADER_H = 60
TIMELINE_H = 72
FONT = cv2.FONT_HERSHEY_SIMPLEX

GREEN = (90, 200, 90)
AMBER = (40, 180, 240)
RED = (70, 70, 230)
BLUE = (230, 160, 60)
GRAY = (140, 140, 140)
WHITE = (255, 255, 255)
YELLOW = (60, 230, 250)

PHASE_COLOR = {"moving": BLUE, "settling": GRAY, "clicking": WHITE}


# --------------------------------------------------------------------- logs


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def num(row: dict[str, str], key: str, default: float = math.nan) -> float:
    value = row.get(key, "")
    try:
        return float(value) if value not in ("", "None") else default
    except ValueError:
        return default


@dataclass
class MoveSpan:
    target_id: int
    index: int
    kind: str
    t_start: float
    t_motion_start: float
    t_motion_end: float
    t_end: float
    px: tuple[float, float]
    mm: tuple[float, float]
    left: tuple[float, float] | None = None  # offset after the move settled
    slide_mm: tuple[float, float] | None = None  # after compensation, before IK

    def achieved(self) -> tuple[float | None, float | None]:
        """Fraction of the ask achieved per axis (None for small asks or no residual)."""
        if self.left is None:
            return None, None
        out: list[float | None] = []
        for ask, rest in zip(self.px, self.left):
            out.append((ask - rest) / ask if abs(ask) >= 20.0 else None)
        return out[0], out[1]


@dataclass
class TargetSpan:
    target_id: int
    outcome: str
    reason: str
    t_start: float
    t_end: float
    click_s: float
    radius_px: float
    moves: list[MoveSpan] = field(default_factory=list)

    @property
    def corrections(self) -> int:
        return max(0, len(self.moves) - 1)

    @property
    def problem(self) -> bool:
        return self.outcome != "hit" or self.corrections > 0

    @property
    def tag(self) -> str:
        if self.outcome != "hit":
            return self.outcome
        return f"{self.corrections}corr" if self.corrections else "clean"

    @property
    def color(self) -> tuple[int, int, int]:
        if self.outcome != "hit":
            return RED
        return AMBER if self.corrections else GREEN


def build_spans(move_rows: list[dict[str, str]], target_rows: list[dict[str, str]]) -> list[TargetSpan]:
    """Targets with their moves on the logs' time axis.

    A move row is written when the move has settled; its start is that time
    less IK, motion and settle. A target row is written at the click (or the
    abort); the target started ``cycle_ms`` earlier.
    """
    moves: dict[int, list[MoveSpan]] = {}
    for row in move_rows:
        end = num(row, "t_s")
        ik, motion, settle = (num(row, k, 0.0) / 1e3 for k in ("ik_ms", "motion_ms", "settle_ms"))
        start = end - ik - motion - settle
        slide = (num(row, "slide_dx_mm"), num(row, "slide_dy_mm"))
        span = MoveSpan(
            target_id=int(num(row, "target_id", -1)),
            index=int(num(row, "move_index", 0)),
            kind=row.get("kind", ""),
            t_start=start,
            t_motion_start=start + ik,
            t_motion_end=start + ik + motion,
            t_end=end,
            px=(num(row, "px_dx", 0.0), num(row, "px_dy", 0.0)),
            mm=(num(row, "cmd_dx_mm", 0.0), num(row, "cmd_dy_mm", 0.0)),
            slide_mm=slide if all(math.isfinite(x) for x in slide) else None,
        )
        moves.setdefault(span.target_id, []).append(span)

    targets: dict[int, TargetSpan] = {}
    for row in target_rows:
        tid = int(num(row, "target_id", -1))
        end = num(row, "t_s")
        targets[tid] = TargetSpan(
            target_id=tid,
            outcome=row.get("outcome", ""),
            reason=row.get("reason", ""),
            t_start=end - num(row, "cycle_ms", 0.0) / 1e3,
            t_end=end,
            click_s=num(row, "click_ms", 0.0) / 1e3 if row.get("outcome") == "hit" else 0.0,
            radius_px=num(row, "target_radius_px", 30.0),
        )
        final = (num(row, "final_dx_px"), num(row, "final_dy_px"))
        targets[tid].moves = sorted(moves.get(tid, []), key=lambda m: m.index)
        _fill_left(targets[tid].moves, final)
    for tid, spans in moves.items():  # moves of a target the round cut short
        if tid not in targets:
            spans = sorted(spans, key=lambda m: m.index)
            _fill_left(spans, (math.nan, math.nan))
            targets[tid] = TargetSpan(tid, "unfinished", "", spans[0].t_start, spans[-1].t_end,
                                      0.0, 30.0, spans)
    return [targets[k] for k in sorted(targets)]


def _fill_left(spans: list[MoveSpan], final: tuple[float, float]) -> None:
    for move, nxt in zip(spans, spans[1:]):
        move.left = nxt.px
    if spans and not any(math.isnan(v) for v in final):
        spans[-1].left = final


def all_moves(targets: list[TargetSpan]) -> list[MoveSpan]:
    return sorted((m for t in targets for m in t.moves), key=lambda m: m.t_start)


# --------------------------------------------------------------------- timing


def debounce(arrival: np.ndarray) -> np.ndarray:
    """Spread frames that arrived in a burst back out to the stream's frame interval.

    After a stall (Wi-Fi, a busy encoder) queued frames arrive together and get
    nearly equal wall-clock stamps. Walking backwards, a frame is moved earlier
    until it is at least 0.8 of the median interval before the next one. The
    0.8 keeps ordinary jitter from adding up into a drift.
    """
    out = np.asarray(arrival, dtype=float).copy()
    if len(out) < 3:
        return out
    step = 0.8 * float(np.median(np.diff(out)))
    for i in range(len(out) - 2, -1, -1):
        out[i] = min(out[i], out[i + 1] - step)
    return out


def moving_mask(times: np.ndarray, moves: list[MoveSpan]) -> np.ndarray:
    """True where the arm was executing a move's trajectory."""
    if not moves:
        return np.zeros(len(times), dtype=bool)
    starts = np.array([m.t_motion_start for m in moves])
    ends = np.array([m.t_motion_end for m in moves])
    order = np.argsort(starts)
    starts, ends = starts[order], ends[order]
    i = np.searchsorted(starts, times, side="right") - 1
    valid = i >= 0
    out = np.zeros(len(times), dtype=bool)
    out[valid] = times[valid] < ends[i[valid]]
    return out


def estimate_delay(
    times: np.ndarray,
    energy: np.ndarray,
    moves: list[MoveSpan],
    lags: np.ndarray | None = None,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """The delay that best lines frame-to-frame motion up with the arm's motion.

    ``times`` are when the frames arrived; a frame arriving at ``t`` shows the
    world at ``t - delay``. Returns (delay_s, correlation, lags, correlations).
    """
    if lags is None:
        lags = np.arange(-0.10, 0.80, 0.004)
    corr = np.full(len(lags), np.nan)
    if not moves or len(times) < 10:
        return 0.0, math.nan, lags, corr
    # Moving the phone into position before the round and the results
    # screen afterwards are unrelated to the arm. Short checks still need
    # some surrounding rest frames for a usable correlation.
    lo = min(m.t_motion_start for m in moves)
    hi = max(m.t_motion_end for m in moves)
    if hi - lo < 2.0:
        lo -= 1.0
        hi += 1.0
    window = (times >= lo) & (times <= hi)
    e = energy[window]
    if len(e) < 10 or e.std() == 0:
        return 0.0, math.nan, lags, corr
    # The full-screen transition to the results page can be 50x brighter
    # than any slide and swamp the correlation for an entire round.
    ceiling = np.percentile(e, 99)
    if e.min() < ceiling:
        e = np.minimum(e, ceiling)
    e = (e - e.mean()) / e.std()
    for k, lag in enumerate(lags):
        mask = moving_mask(times[window] - lag, moves).astype(float)
        if mask.std() == 0:
            continue
        corr[k] = float(np.mean(e * (mask - mask.mean()) / mask.std()))
    if np.all(np.isnan(corr)):
        return 0.0, math.nan, lags, corr
    best = int(np.nanargmax(corr))
    return float(lags[best]), float(corr[best]), lags, corr


# --------------------------------------------------------------------- video io


def video_size(ffprobe: str, path: Path) -> tuple[int, int]:
    out = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    ).stdout.strip()
    w, h = out.split(",")[:2]
    return int(w), int(h)


class FrameReader:
    """Decode a video once, in order, at a fixed size; pair frames with their times."""

    def __init__(
        self,
        ffmpeg: str,
        path: Path,
        times: np.ndarray,
        size: tuple[int, int],
        *,
        crop: tuple[int, int, int, int] | None = None,
        gray: bool = False,
    ) -> None:
        self.times = times
        self.size = size
        self.channels = 1 if gray else 3
        filters = []
        if crop is not None:
            x, y, w, h = crop
            filters.append(f"crop={w}:{h}:{x}:{y}")
        filters.append(f"scale={size[0]}:{size[1]}:flags=area")
        cmd = [ffmpeg, "-v", "error", "-i", str(path), "-an", "-vf", ",".join(filters),
               "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray" if gray else "bgr24", "-"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     bufsize=size[0] * size[1] * self.channels * 4)
        self.index = -1
        self.frame: np.ndarray | None = None
        self.decoded = 0

    def _read(self) -> np.ndarray | None:
        assert self.proc.stdout is not None
        n = self.size[0] * self.size[1] * self.channels
        buf = self.proc.stdout.read(n)
        if len(buf) < n:
            return None
        self.decoded += 1
        shape = (self.size[1], self.size[0]) if self.channels == 1 else (self.size[1], self.size[0], 3)
        return np.frombuffer(buf, dtype=np.uint8).reshape(shape)

    def at(self, t: float) -> np.ndarray | None:
        """The newest frame showing the world at or before ``t``."""
        while self.index + 1 < len(self.times) and self.times[self.index + 1] <= t:
            frame = self._read()
            if frame is None:
                self.times = self.times[: self.index + 1]
                break
            self.frame = frame
            self.index += 1
        return self.frame

    def __iter__(self) -> Iterator[np.ndarray]:
        while True:
            frame = self._read()
            if frame is None:
                return
            yield frame

    def close(self) -> None:
        if self.proc.stdout is not None:
            self.proc.stdout.close()
        self.proc.kill()
        self.proc.wait()


class VideoOut:
    def __init__(self, ffmpeg: str, path: Path, size: tuple[int, int], encoder: str) -> None:
        self.path = path
        cmd = [ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{size[0]}x{size[1]}", "-r", f"{OUT_FPS:g}", "-i", "-",
               *encoder_args(encoder, 23, OUT_FPS), "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(path)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame: np.ndarray) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(frame.tobytes())

    def close(self) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.close()
        self.proc.wait()


# --------------------------------------------------------------------- streams


@dataclass
class Stream:
    name: str
    kind: str
    path: Path
    label: str
    arrival: np.ndarray  # run seconds, after debouncing
    delay_s: float = 0.0
    delay_corr: float = math.nan
    delay_how: str = "none"
    crop: tuple[int, int, int, int] | None = None
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def times(self) -> np.ndarray:
        return self.arrival - self.delay_s


def canvas_crop(meta: dict[str, Any], size: tuple[int, int]) -> tuple[int, int, int, int] | None:
    """The game canvas inside the screen recording (the primary monitor at 0, 0)."""
    canvas = (meta.get("aimcrane") or {}).get("canvas")
    if not canvas:
        return None
    x, y, w, h = (int(canvas[k]) for k in ("left", "top", "width", "height"))
    if x < 0 or y < 0 or x + w > size[0] or y + h > size[1]:
        print(f"[review] canvas {canvas} is not on the recorded monitor {size}; showing the whole screen")
        return None
    return x - x % 2, y - y % 2, w - w % 2, h - h % 2


def motion_energy(ffmpeg: str, stream: Stream, size: tuple[int, int] = (192, 108)) -> np.ndarray:
    """Mean absolute frame-to-frame change, per frame, on a small grey copy."""
    reader = FrameReader(ffmpeg, stream.path, stream.arrival, size, crop=stream.crop, gray=True)
    energy = []
    prev = None
    for frame in reader:
        f = frame.astype(np.int16)
        energy.append(0.0 if prev is None else float(np.abs(f - prev).mean()))
        prev = f
    reader.close()
    out = np.zeros(len(stream.arrival))
    n = min(len(out), len(energy))
    out[:n] = energy[:n]
    if n > 1:
        out[0] = out[1]
    return out


def load_streams(
    run_dir: Path,
    meta: dict[str, Any],
    ffprobe: str,
) -> list[Stream]:
    video_dir = run_dir / "video"
    capture = json.loads((video_dir / "capture.json").read_text(encoding="utf-8"))
    t0 = (meta.get("clock") or {}).get("t0_unix_s")
    if t0 is None:
        raise RuntimeError(f"{run_dir / 'meta.json'} has no clock.t0_unix_s; was the run recorded?")
    streams: list[Stream] = []
    for name, info in capture["streams"].items():
        path = video_dir / info["file"]
        if not path.is_file():
            continue
        times = np.array(frame_times(ffprobe, path)) - float(t0)
        if len(times) < 2:
            continue
        stream = Stream(
            name=name, kind=info.get("kind", "camera"), path=path,
            label=f"{name} ({info.get('device', '')})", arrival=debounce(times), info=info,
        )
        if stream.kind == "screen":
            stream.crop = canvas_crop(meta, video_size(ffprobe, path))
        streams.append(stream)
    streams.sort(key=lambda s: (s.kind != "screen", s.name))
    return streams


# --------------------------------------------------------------------- drawing


@dataclass
class Layout:
    game: tuple[int, int] | None  # pane size
    cam: tuple[int, int]
    n_cams: int

    @property
    def size(self) -> tuple[int, int]:
        h = HEADER_H + (self.game[1] if self.game else 0) + (self.cam[1] if self.n_cams else 0) + TIMELINE_H
        return WIDTH, h + h % 2


def make_layout(streams: list[Stream]) -> Layout:
    has_game = any(s.kind == "screen" for s in streams)
    n_cams = sum(s.kind != "screen" for s in streams)
    cam_w = min(640, WIDTH // max(1, n_cams))
    cam_w -= cam_w % 2
    cam_h = int(round(cam_w * 9 / 16))
    cam_h -= cam_h % 2
    return Layout(game=(WIDTH, 720) if has_game else None, cam=(cam_w, cam_h), n_cams=n_cams)


def text(img: np.ndarray, s: str, org: tuple[int, int], scale: float = 0.55,
         color: tuple[int, int, int] = WHITE, thick: int = 1) -> None:
    cv2.putText(img, s, org, FONT, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


@dataclass
class Moment:
    """What the logs say is going on at time ``t``."""

    target: TargetSpan | None
    move: MoveSpan | None  # the move being made, or the last one made for this target
    phase: str


def moment_at(t: float, targets: list[TargetSpan]) -> Moment:
    for target in targets:
        if target.t_start <= t < target.t_end + 1e-9:
            move = None
            phase = "waiting for a frame"
            for m in target.moves:
                if t >= m.t_start:
                    move = m
            if move is not None and t < move.t_end:
                if t < move.t_motion_start:
                    phase = "planning"
                elif t < move.t_motion_end:
                    phase = "moving"
                else:
                    phase = "settling"
            if target.click_s > 0 and t >= target.t_end - target.click_s:
                phase = "clicking"
            return Moment(target, move, phase)
    return Moment(None, None, "")


def fmt_pair(v: tuple[float, float] | None, digits: int = 0) -> str:
    if v is None:
        return "?"
    return f"({v[0]:+.{digits}f}, {v[1]:+.{digits}f})"


def draw_header(img: np.ndarray, t: float, moment: Moment, run_id: str, speed: float) -> None:
    img[:HEADER_H] = (32, 32, 32)
    phase = moment.phase.upper() if moment.phase else ""
    line1 = f"{run_id}   t = {t:6.2f} s" + (f"   x{speed:g} speed" if speed != 1 else "")
    target = moment.target
    if target is not None:
        line1 += f"   target {target.target_id}: {target.outcome}"
        line1 += f" after {len(target.moves)} move{'s' if len(target.moves) != 1 else ''}"
    text(img, line1, (12, 24), 0.6)
    if phase:
        color = PHASE_COLOR.get(moment.phase, (200, 200, 200))
        text(img, phase, (WIDTH - 12 - 13 * len(phase), 24), 0.6, color, 2)
    move = moment.move
    if move is not None and target is not None:
        ax, ay = move.achieved()
        got = ""
        if ax is not None or ay is not None:
            got = "   got " + " / ".join(
                f"{axis} {v:.0%}" for axis, v in (("x", ax), ("y", ay)) if v is not None
            )
        slide = f"   slide {fmt_pair(move.slide_mm, 1)} mm" if move.slide_mm else ""
        line2 = (
            f"move {move.index + 1}/{len(target.moves)} ({move.kind})   ask {fmt_pair(move.px)} px"
            f"   plan {fmt_pair(move.mm, 1)} mm{slide}   left {fmt_pair(move.left)} px{got}"
        )
        text(img, line2, (12, 50), 0.5, (220, 220, 220))


def draw_game_overlay(pane: np.ndarray, moment: Moment, scale: float) -> None:
    h, w = pane.shape[:2]
    cx, cy = w // 2, h // 2
    cv2.drawMarker(pane, (cx, cy), WHITE, cv2.MARKER_CROSS, 18, 1, cv2.LINE_AA)
    move, target = moment.move, moment.target
    if move is None or target is None:
        return
    r = max(4, int(round(target.radius_px * scale)))
    ask = (int(round(cx + move.px[0] * scale)), int(round(cy + move.px[1] * scale)))
    cv2.line(pane, (cx, cy), ask, YELLOW, 1, cv2.LINE_AA)
    cv2.circle(pane, ask, r, YELLOW, 2, cv2.LINE_AA)
    text(pane, "asked", (ask[0] + r + 4, ask[1] - 4), 0.5, YELLOW)
    if move.left is not None and moment.phase not in ("planning", "moving"):
        left = (int(round(cx + move.left[0] * scale)), int(round(cy + move.left[1] * scale)))
        cv2.circle(pane, left, r, RED, 2, cv2.LINE_AA)
        text(pane, "left", (left[0] + r + 4, left[1] + 14), 0.5, RED)


def draw_timeline(img: np.ndarray, y0: int, t: float, window: tuple[float, float],
                  targets: list[TargetSpan]) -> None:
    img[y0:] = (24, 24, 24)
    a, b = window
    span = max(b - a, 1e-6)

    def x_of(v: float) -> int:
        return int(round(8 + (WIDTH - 16) * (v - a) / span))

    lane1, lane2 = y0 + 8, y0 + 36
    for target in targets:
        if target.t_end < a or target.t_start > b:
            continue
        x1, x2 = x_of(target.t_start), max(x_of(target.t_end), x_of(target.t_start) + 1)
        cv2.rectangle(img, (x1, lane1), (x2, lane1 + 22), target.color, -1)
        cv2.rectangle(img, (x1, lane1), (x2, lane1 + 22), (24, 24, 24), 1)
        if x2 - x1 > 22:
            text(img, str(target.target_id), (x1 + 3, lane1 + 16), 0.42, (20, 20, 20), 1)
        for m in target.moves:
            cv2.rectangle(img, (x_of(m.t_motion_start), lane2), (x_of(m.t_motion_end), lane2 + 12), BLUE, -1)
            cv2.rectangle(img, (x_of(m.t_motion_end), lane2), (x_of(m.t_end), lane2 + 12), GRAY, -1)
        if target.click_s > 0:
            xc = x_of(target.t_end - target.click_s)
            cv2.line(img, (xc, lane2 - 3), (xc, lane2 + 15), WHITE, 2)
    xp = x_of(t)
    cv2.line(img, (xp, y0 + 2), (xp, y0 + TIMELINE_H - 14), WHITE, 2)
    text(img, f"{a:.1f} s", (8, y0 + TIMELINE_H - 3), 0.4, (180, 180, 180))
    text(img, f"{b:.1f} s", (WIDTH - 60, y0 + TIMELINE_H - 3), 0.4, (180, 180, 180))
    text(img, "targets: green clean hit, amber hit after corrections, red aborted   "
              "arm: blue moving, grey settling, white click",
         (120, y0 + TIMELINE_H - 3), 0.4, (180, 180, 180))


def compose(
    t: float,
    frames: dict[str, np.ndarray | None],
    streams: list[Stream],
    layout: Layout,
    targets: list[TargetSpan],
    window: tuple[float, float],
    run_id: str,
    speed: float,
    game_scale: float,
) -> np.ndarray:
    w, h = layout.size
    img = np.zeros((h, w, 3), dtype=np.uint8)
    moment = moment_at(t, targets)
    draw_header(img, t, moment, run_id, speed)
    y = HEADER_H
    cams = [s for s in streams if s.kind != "screen"]
    for stream in streams:
        if stream.kind != "screen" or layout.game is None:
            continue
        gw, gh = layout.game
        frame = frames.get(stream.name)
        pane = img[y : y + gh, :gw]
        if frame is not None:
            pane[:] = frame
        draw_game_overlay(pane, moment, game_scale)
        text(pane, f"game  (delay {1e3 * stream.delay_s:.0f} ms)", (10, gh - 10), 0.5)
        y += gh
    if cams:
        cw, ch = layout.cam
        x0 = (WIDTH - cw * len(cams)) // 2
        for k, stream in enumerate(cams):
            x = x0 + k * cw
            pane = img[y : y + ch, x : x + cw]
            frame = frames.get(stream.name)
            if frame is not None:
                pane[:] = frame
            else:
                text(pane, "no frame yet", (cw // 2 - 50, ch // 2), 0.5, GRAY)
            color = PHASE_COLOR.get(moment.phase)
            if color is not None:
                cv2.rectangle(pane, (0, 0), (cw - 1, ch - 1), color, 3)
            text(pane, f"{stream.label}  (delay {1e3 * stream.delay_s:.0f} ms)", (10, 22), 0.5)
        y += ch
    draw_timeline(img, h - TIMELINE_H, t, window, targets)
    return img


# --------------------------------------------------------------------- review


@dataclass
class Output:
    key: str
    window: tuple[float, float]
    speed: float
    path: Path | None = None  # None: stills only
    stills: list[tuple[float, str]] = field(default_factory=list)

    def sample_times(self) -> list[float]:
        if self.path is None:
            return []
        step = self.speed / OUT_FPS
        n = int(math.floor((self.window[1] - self.window[0]) / step)) + 1
        return [self.window[0] + k * step for k in range(n)]


def pick_clips(targets: list[TargetSpan], max_clips: int) -> list[TargetSpan]:
    """Problem targets, worst first (aborted, then most corrections, then slowest), plus one clean hit."""
    problems = [t for t in targets if t.problem and t.moves]
    problems.sort(key=lambda t: (t.outcome == "hit", -t.corrections, -(t.t_end - t.t_start)))
    chosen = problems[:max_clips]
    clean = [t for t in targets if not t.problem and t.moves]
    if clean:
        chosen.append(clean[len(clean) // 2])
    return chosen


def still_times(target: TargetSpan) -> list[tuple[float, str]]:
    out = []
    for m in target.moves:
        out.append((m.t_start, f"move {m.index + 1} decision"))
        out.append((m.t_end, f"move {m.index + 1} settled"))
    out.append((target.t_end + 0.1, f"{target.outcome} +0.1 s"))
    return out[:9]


def build_review(
    run_dir: Path,
    *,
    speed: float = 0.25,
    max_clips: int = 16,
    delays: dict[str, float] | None = None,
    full: bool = True,
) -> Path:
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    run_id = meta.get("run_id", run_dir.name)
    ffmpeg, ffprobe = find_tool("ffmpeg"), find_tool("ffprobe")
    encoder = "h264_nvenc" if encoder_works(ffmpeg, "h264_nvenc") else "libx264"
    targets = build_spans(read_rows(run_dir / "moves.csv"), read_rows(run_dir / "targets.csv"))
    moves = all_moves(targets)
    streams = load_streams(run_dir, meta, ffprobe)
    if not streams:
        raise RuntimeError(f"No videos in {run_dir / 'video'}")
    out_dir = run_dir / "video" / "review"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Each stream's delay, from its motion against the arm's motion.
    sync: dict[str, Any] = {}
    for stream in streams:
        energy = motion_energy(ffmpeg, stream)
        mid = np.concatenate([[stream.arrival[0]], 0.5 * (stream.arrival[1:] + stream.arrival[:-1])])
        delay, corr, lags, curve = estimate_delay(mid, energy, moves)
        if delays and stream.name in delays:
            stream.delay_s, stream.delay_how = delays[stream.name], "given"
        elif not math.isnan(corr) and corr >= 0.15:
            stream.delay_s, stream.delay_how = delay, "measured"
        else:
            stream.delay_how = "not found (0 used)"
        stream.delay_corr = corr
        sync[stream.name] = {
            "delay_ms": round(1e3 * stream.delay_s, 1),
            "how": stream.delay_how,
            "best_lag_ms": round(1e3 * delay, 1),
            "correlation": None if math.isnan(corr) else round(corr, 3),
            "curve": {"lag_ms": [round(1e3 * v, 1) for v in lags],
                      "corr": [None if math.isnan(v) else round(float(v), 3) for v in curve]},
        }
        print(f"[review] {stream.name}: delay {1e3 * stream.delay_s:.0f} ms ({stream.delay_how}, r={corr:.2f})")
    (out_dir / "sync.json").write_text(json.dumps(sync, indent=2), encoding="utf-8")

    # 2. What to render: the whole round, one clip and one still sheet per chosen target.
    layout = make_layout(streams)
    screen = next((s for s in streams if s.kind == "screen"), None)
    game_scale = 1.0
    if screen is not None:
        crop_w = screen.crop[2] if screen.crop else video_size(ffprobe, screen.path)[0]
        game_scale = WIDTH / crop_w
    t_first = min((t.t_start for t in targets), default=0.0)
    t_last = max((t.t_end for t in targets), default=float(meta.get("duration_s", 30.0)))
    round_window = (max(min(s.times[0] for s in streams), t_first - 1.0),
                    min(max(s.times[-1] for s in streams), t_last + 1.5))
    outputs: list[Output] = []
    if full:
        outputs.append(Output("review", round_window, 1.0, out_dir / "review.mp4"))
    clips = pick_clips(targets, max_clips)
    for target in clips:
        name = f"t{target.target_id:03d}_{target.tag}"
        window = (target.t_start - 0.15, target.t_end + 0.35)
        outputs.append(Output(name, window, speed, out_dir / f"{name}.mp4",
                              stills=still_times(target)))

    samples: list[tuple[float, int, str]] = []  # (t, output, "" for a frame or the still's label)
    for k, out in enumerate(outputs):
        samples += [(t, k, "") for t in out.sample_times()]
        samples += [(t, k, label) for t, label in out.stills]
    samples.sort(key=lambda s: s[0])

    # 3. One pass through every video, in time order.
    readers: dict[str, FrameReader] = {}
    for stream in streams:
        size = layout.game if stream.kind == "screen" else layout.cam
        assert size is not None
        readers[stream.name] = FrameReader(ffmpeg, stream.path, stream.times, size, crop=stream.crop)
    remaining = {k: len(o.sample_times()) for k, o in enumerate(outputs)}
    writers: dict[int, VideoOut] = {}
    stills: dict[int, list[tuple[float, np.ndarray]]] = {}
    print(f"[review] rendering {len(samples)} frames into {len(outputs)} videos")
    for t, k, what in samples:
        out = outputs[k]
        frames = {name: reader.at(t) for name, reader in readers.items()}
        img = compose(t, frames, streams, layout, targets, out.window, run_id, out.speed, game_scale)
        if what:
            text(img, what, (12, HEADER_H + 34), 1.0, YELLOW, 2)
            stills.setdefault(k, []).append((t, img))
            continue
        if k not in writers:
            assert out.path is not None
            writers[k] = VideoOut(ffmpeg, out.path, layout.size, encoder)
        writers[k].write(img)
        remaining[k] -= 1
        if remaining[k] == 0:
            writers.pop(k).close()
    for writer in writers.values():
        writer.close()
    for reader in readers.values():
        reader.close()

    for k, items in stills.items():
        sheet = still_sheet([img for _, img in sorted(items, key=lambda x: x[0])])
        cv2.imwrite(str(out_dir / f"{outputs[k].key}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])

    index = write_index(out_dir, run_dir, meta, streams, targets, clips, full)
    print(f"[review] wrote {index}")
    return index


def still_sheet(images: list[np.ndarray], cols: int = 3, scale: float = 0.6) -> np.ndarray:
    small = [cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for im in images]
    h, w = small[0].shape[:2]
    rows = int(math.ceil(len(small) / cols))
    sheet = np.full((rows * (h + 6), min(cols, len(small)) * (w + 6), 3), 16, dtype=np.uint8)
    for i, im in enumerate(small):
        r, c = divmod(i, cols)
        sheet[r * (h + 6) : r * (h + 6) + h, c * (w + 6) : c * (w + 6) + w] = im
    return sheet


# --------------------------------------------------------------------- index page


def write_index(
    out_dir: Path,
    run_dir: Path,
    meta: dict[str, Any],
    streams: list[Stream],
    targets: list[TargetSpan],
    clips: list[TargetSpan],
    full: bool,
) -> Path:
    esc = html.escape
    game: dict[str, Any] = {}
    if (run_dir / "game.json").is_file():
        game = json.loads((run_dir / "game.json").read_text(encoding="utf-8"))
    hits = sum(t.outcome == "hit" for t in targets)
    first = sum(t.outcome == "hit" and t.corrections == 0 for t in targets)
    aborted = sum(t.outcome != "hit" for t in targets)
    facts = [
        ("Score", game.get("score", "-")),
        ("Hits (logged)", hits),
        ("Hit on first move", f"{first} of {len(targets)}"),
        ("Aborted / unfinished", aborted),
        ("Note", meta.get("note") or "-"),
    ]
    stream_rows = "".join(
        f"<tr><td>{esc(s.name)}</td><td>{esc(str(s.info.get('device', '')))}</td>"
        f"<td>{s.info.get('frames', '-')}</td><td>{s.info.get('fps', '-')}</td>"
        f"<td>{s.info.get('max_gap_ms', '-')}</td><td>{1e3 * s.delay_s:.0f}</td>"
        f"<td>{esc(s.delay_how)}{'' if math.isnan(s.delay_corr) else f' (r = {s.delay_corr:.2f})'}</td></tr>"
        for s in streams
    )
    cards = []
    for target in clips:
        name = f"t{target.target_id:03d}_{target.tag}"
        rows = []
        for m in target.moves:
            ax, ay = m.achieved()
            rows.append(
                f"<tr><td>{m.index + 1}</td><td>{esc(m.kind)}</td><td>{fmt_pair(m.px)}</td>"
                f"<td>{fmt_pair(m.mm, 1)}</td><td>{fmt_pair(m.slide_mm, 1)}</td><td>{fmt_pair(m.left)}</td>"
                f"<td>{'-' if ax is None else f'{ax:.0%}'}</td><td>{'-' if ay is None else f'{ay:.0%}'}</td>"
                f"<td>{1e3 * (m.t_motion_end - m.t_motion_start):.0f}</td>"
                f"<td>{1e3 * (m.t_end - m.t_motion_end):.0f}</td></tr>"
            )
        title = (f"Target {target.target_id}: {target.outcome}, {len(target.moves)} move"
                 f"{'s' if len(target.moves) != 1 else ''}"
                 f"{'' if target.problem else ' (clean hit, for comparison)'}")
        cards.append(f"""
<section class="card" id="{name}">
  <h2>{esc(title)}</h2>
  <p class="meta">t = {target.t_start:.2f} to {target.t_end:.2f} s, {1e3 * (target.t_end - target.t_start):.0f} ms.
  {esc(target.reason)}</p>
  <video src="{name}.mp4" controls muted loop preload="metadata"></video>
  <table><thead><tr><th>Move</th><th>Kind</th><th>Asked px</th><th>Plan mm</th><th>Slide mm</th><th>Left px</th>
  <th>Got x</th><th>Got y</th><th>Motion ms</th><th>Settle ms</th></tr></thead>
  <tbody>{''.join(rows)}</tbody></table>
  <a href="{name}.jpg"><img src="{name}.jpg" alt="Key instants of target {target.target_id}" loading="lazy"></a>
</section>""")
    full_block = (
        '<section class="card"><h2>Whole round, real time</h2>'
        '<video src="review.mp4" controls muted preload="metadata"></video></section>'
        if full else ""
    )
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Trial {esc(str(meta.get('run_id', '')))}: video review</title>
<style>
  body {{ font: 15px/1.45 system-ui, sans-serif; margin: 0; background: #f6f6f4; color: #1d1d1b; }}
  main {{ max-width: 1320px; margin: 0 auto; padding: 24px; }}
  h1 {{ font-size: 24px; margin: 0 0 4px; }}
  h2 {{ font-size: 18px; margin: 0 0 6px; }}
  .meta {{ color: #555; margin: 0 0 10px; }}
  .facts {{ display: flex; gap: 28px; flex-wrap: wrap; margin: 14px 0 20px; }}
  .facts div b {{ display: block; font-size: 20px; }}
  .card {{ background: #fff; border: 1px solid #ddd; border-radius: 8px; padding: 16px; margin: 0 0 20px; }}
  video, .card img {{ width: 100%; height: auto; display: block; margin: 8px 0; background: #000; }}
  table {{ border-collapse: collapse; margin: 8px 0; font-variant-numeric: tabular-nums; }}
  th, td {{ border-bottom: 1px solid #e4e4e4; padding: 4px 10px; text-align: left; }}
  th {{ font-weight: 600; color: #444; }}
  nav a {{ margin-right: 10px; }}
</style>
</head>
<body><main>
<h1>Trial {esc(str(meta.get('run_id', '')))}: video review</h1>
<p class="meta">{esc(str(meta.get('started', '')))}. Yellow ring: where the decision frame saw the target.
Red ring: where it was once the arm settled. Camera borders: blue while the arm moves, grey while it settles,
white on the click. Slide shows the requested travel after compensation and clipping, before IK.
A question mark means the run did not log that field.</p>
<div class="facts">{''.join(f'<div>{esc(k)}<b>{esc(str(v))}</b></div>' for k, v in facts)}</div>
<section class="card"><h2>Streams</h2>
<table><thead><tr><th>Stream</th><th>Device</th><th>Frames</th><th>fps</th><th>Longest gap ms</th>
<th>Delay ms</th><th>Delay from</th></tr></thead><tbody>{stream_rows}</tbody></table>
<p class="meta">Delay: how long after the arm's logged motion each view shows it, found by lining up the
view's frame-to-frame motion with the logged motion intervals.</p></section>
<nav>{''.join(f'<a href="#t{t.target_id:03d}_{t.tag}">{t.target_id} {esc(t.tag)}</a>' for t in clips)}</nav>
{full_block}
{''.join(cards)}
</main></body></html>
"""
    path = out_dir / "index.html"
    path.write_text(page, encoding="utf-8")
    return path


# --------------------------------------------------------------------- cli


def resolve_run(arg: str) -> Path:
    path = Path(arg)
    if path.is_dir():
        return path
    candidate = DEFAULT_BENCH_DIR / arg
    if candidate.is_dir():
        return candidate
    raise SystemExit(f"Run folder not found: {arg}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Cut a recorded trial's videos for review.")
    parser.add_argument("run", nargs="?", help="Run folder or run id (default: the newest recorded run).")
    parser.add_argument("--speed", type=float, default=0.25, help="Clip playback speed (default 0.25).")
    parser.add_argument("--max-clips", type=int, default=16, help="Problem targets to clip (default 16).")
    parser.add_argument("--delay", action="append", default=[], metavar="STREAM=MS",
                        help="Use this delay instead of measuring it, e.g. --delay pixel=180.")
    parser.add_argument("--no-full", action="store_true", help="Skip the whole-round video.")
    args = parser.parse_args()
    if args.run:
        run_dir = resolve_run(args.run)
    else:
        recorded = sorted(p.parent.parent for p in DEFAULT_BENCH_DIR.glob("*/video/capture.json"))
        if not recorded:
            raise SystemExit("No recorded runs under outputs/bench (run pixi run trial first).")
        run_dir = recorded[-1]
    delays = {}
    for item in args.delay:
        name, _, ms = item.partition("=")
        delays[name.strip()] = float(ms) / 1e3
    build_review(run_dir, speed=args.speed, max_clips=args.max_clips, delays=delays,
                 full=not args.no_full)


if __name__ == "__main__":
    main()
