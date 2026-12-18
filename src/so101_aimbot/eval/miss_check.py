"""Which clicks of a bench round missed, from the frames after each click.

A hit sphere disappears; a missed one stays where it was. For each click
the frames grabbed shortly after it are lined up with the arm mouse's
counts: the view has turned by the counted travel since the press, so the
spot that was under the crosshair at the press is now ``focal * tan(angle)``
pixels off centre. If a sphere sits on that spot in every such frame, the
click is flagged as a likely miss. The total is compared with AimCrane's
official miss count, and the button timing of each click is reported.

Needs a round logged with frame targets, click press times and counts.csv
(pixi run play, 2026-12-18 or later).

    pixi run miss-check outputs/bench/<run>
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
from pathlib import Path


def _num(value: str | None) -> float:
    try:
        return float(value) if value not in (None, "") else math.nan
    except ValueError:
        return math.nan


def check(run: Path, *, window: tuple[float, float] = (0.06, 0.30), latency_s: float = 0.04,
          match: float = 1.0, min_frames: int = 2) -> dict:
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    cal = meta["calibration"]
    focal = float(cal["focal_px"])
    feedback = meta["robot_config"].get("count_feedback") or {}
    deg_per_count = float(meta["aimcrane"]["deg_per_count"])
    scale = (float(feedback.get("scale_x", 1.0)), float(feedback.get("scale_y", 1.0)))
    counts = [(float(r["t_pc"]), int(r["x"]), int(r["y"])) for r in csv.DictReader((run / "counts.csv").open())]
    times = [c[0] for c in counts]

    def counts_at(t: float) -> tuple[int, int]:
        i = bisect.bisect_right(times, t)
        return (counts[i - 1][1], counts[i - 1][2]) if i else (0, 0)

    frames = []
    for r in csv.DictReader((run / "frames.csv").open()):
        if r.get("skipped") == "True" or not r.get("captured_pc") or not r.get("cursor_x"):
            continue
        targets = []
        for item in filter(None, (r.get("targets") or "").split(";")):
            x, y, rad = map(float, item.split(":"))
            targets.append((x, y, rad))
        frames.append((float(r["captured_pc"]), float(r["cursor_x"]), float(r["cursor_y"]), targets))
    frames.sort()
    frame_times = [f[0] for f in frames]

    clicks = []
    moves = list(csv.DictReader((run / "moves.csv").open()))
    first_age = {m["target_id"]: _num(m["frame_age_ms"]) for m in moves if m["kind"] == "first"}
    for t in csv.DictReader((run / "targets.csv").open()):
        press = _num(t.get("press_pc"))
        if t["outcome"] != "hit" or math.isnan(press):
            continue
        at_press = counts_at(press)
        lo = bisect.bisect_left(frame_times, press + window[0])
        hi = bisect.bisect_right(frame_times, press + window[1])
        seen = []
        for captured, cx, cy, targets in frames[lo:hi]:
            now = counts_at(captured - latency_s)
            angle = [(now[i] - at_press[i]) * deg_per_count * scale[i] for i in range(2)]
            # The view turned right/down by angle: the pressed spot moved left/up.
            spot = (cx - focal * math.tan(math.radians(angle[0])), cy - focal * math.tan(math.radians(angle[1])))
            still = any(math.hypot(x - spot[0], y - spot[1]) <= match * rad for x, y, rad in targets)
            seen.append(still)
        missed = len(seen) >= min_frames and all(seen)
        clicks.append({
            "target_id": t["target_id"], "reason": t["reason"], "missed": missed, "frames": len(seen),
            "residual_r": math.hypot(_num(t["final_dx_px"]), _num(t["final_dy_px"])) / max(_num(t["target_radius_px"]), 1e-9),
            "plan_age_ms": first_age.get(t["target_id"], math.nan), "press_pc": press,
        })

    buttons = []
    if (run / "buttons.csv").exists():
        buttons = [(float(r["t_pc"]), int(r["left"])) for r in csv.DictReader((run / "buttons.csv").open())]
    timing = []
    for c in clicks:
        downs = [t for t, e in buttons if e > 0 and abs(t - c["press_pc"]) < 0.15]
        ups = [t for t, e in buttons if e < 0 and 0 < t - c["press_pc"] < 0.3]
        if downs:
            timing.append(((downs[0] - c["press_pc"]) * 1e3, ((ups[0] - c["press_pc"]) * 1e3) if ups else math.nan))
    game = json.loads((run / "game.json").read_text(encoding="utf-8")) if (run / "game.json").exists() else {}
    return {"clicks": clicks, "official_misses": game.get("misses"), "official_hits": game.get("hits"),
            "button_timing_ms": timing}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--start", type=float, default=0.06, help="Window start after the press, s.")
    parser.add_argument("--end", type=float, default=0.30, help="Window end after the press, s.")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    for run in args.runs:
        out = check(run, window=(args.start, args.end))
        flagged = [c for c in out["clicks"] if c["missed"]]
        checked = sum(c["frames"] >= 2 for c in out["clicks"])
        print(f"{run.name}: {len(out['clicks'])} clicks, {checked} with 2+ frames after; flagged {len(flagged)}"
              f" | official misses {out['official_misses']}")
        for c in flagged if not args.verbose else out["clicks"]:
            print(f"   T{c['target_id']:>3} {c['reason']:22s} missed={c['missed']!s:5} frames {c['frames']}"
                  f" residual {c['residual_r']:.2f} r, plan frame age {c['plan_age_ms']:.0f} ms")
        timing = out["button_timing_ms"]
        if timing:
            down = sorted(d for d, _ in timing)
            up = sorted(u for _, u in timing if not math.isnan(u))
            print(f"   button down {down[len(down) // 2]:+.0f} ms from on_pressed (min {down[0]:+.0f}, max {down[-1]:+.0f});"
                  + (f" up {up[len(up) // 2]:+.0f} ms after (min {up[0]:+.0f}, max {up[-1]:+.0f})" if up else ""))


if __name__ == "__main__":
    main()
