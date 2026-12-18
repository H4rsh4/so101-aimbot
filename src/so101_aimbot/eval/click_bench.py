"""Click benchmark: where the gripper presses and releases the mouse button, and how fast.

Clicks only ever land on a local page that has taken pointer lock
(click_target.html), never on the desktop. With the arm homed on the pad:

1. Sweep: close the gripper in small steps until the arm mouse reports a
   press, then open it until it reports the release. Gives the press and
   release points (commanded and read gripper positions).
2. Timing: from several ready (resting) positions, click repeatedly and time
   command -> press and command -> release, count missed and double presses,
   and how far each click moved the mouse.
3. Vibration: rest at the closest ready position that clicked reliably and
   slide the mouse around; any press is a false click.

    pixi run click-bench            # plan only: prints what it would do
    pixi run click-bench --live     # opens the page, then runs on the arm
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

if __name__ == "__main__" and "--live" in sys.argv and sys.platform == "win32":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    import lerobot.robots.so_follower  # noqa: F401  (driver DLLs before Pinocchio)

from so101_aimbot.config import REPO_ROOT, load_config

PAGE = Path(__file__).with_name("click_target.html")
STEP = 0.05       # gripper units per sweep step
STEP_S = 0.03     # seconds per sweep step


def _wait(pred, timeout_s: float) -> bool:
    end = time.perf_counter() + timeout_s
    while time.perf_counter() < end:
        if pred():
            return True
        time.sleep(0.001)
    return False


def run(page, cfg: dict, *, sweeps: int, clicks: int, out: Path,
        closed_override: float | None = None, readies_override: list[float] | None = None) -> dict:
    from so101_aimbot.control import ArmController, MouseController

    def guard() -> None:
        if page.evaluate("bench.state") != "locked":
            raise RuntimeError("Pointer lock lost or Escape pressed: stopping")

    cfg = {**cfg, "count_feedback": {**(cfg.get("count_feedback") or {}), "enabled": True}}
    arm = ArmController(cfg)
    mouse = MouseController(arm, config=cfg)
    result: dict = {"sweeps": [], "timing": {}, "vibration": None}
    open_pos = float(cfg["gripper"]["open"])
    closed = float(cfg["gripper"]["closed"])
    # The press target: commanding past the press point drives the gripper harder.
    press_to = closed if closed_override is None else float(closed_override)
    result["press_to"] = press_to
    try:
        mouse.connect()
        counter = mouse.counter
        arm.home()
        arm.set_gripper(open_pos, wait=True)
        time.sleep(0.3)
        guard()

        # 1. Sweep for the press and release points.
        for _ in range(sweeps):
            pos, started = open_pos, time.perf_counter()
            down = None
            while pos > closed + 1e-9:
                pos = max(closed, pos - STEP)
                arm.set_gripper(pos, wait=False)
                time.sleep(STEP_S)
                if counter.last_down_t > started:
                    down = {"commanded": pos, "read": arm.read_gripper()}
                    break
            if down is None:
                raise RuntimeError(f"No press seen down to the closed position {closed}")
            pressed_at = counter.last_down_t
            up = None
            while pos < open_pos - 1e-9:
                pos = min(open_pos, pos + STEP)
                arm.set_gripper(pos, wait=False)
                time.sleep(STEP_S)
                if counter.last_up_t > pressed_at:
                    up = {"commanded": pos, "read": arm.read_gripper()}
                    break
            if up is None:
                raise RuntimeError("No release seen up to the open position")
            result["sweeps"].append({"press": down, "release": up})
            print(f"sweep: press at {down['commanded']:.2f} (read {down['read']:.2f}), "
                  f"release at {up['commanded']:.2f} (read {up['read']:.2f})", flush=True)
            arm.set_gripper(open_pos, wait=True)
            time.sleep(0.3)
            guard()

        release = max(s["release"]["commanded"] for s in result["sweeps"])
        press = min(s["press"]["commanded"] for s in result["sweeps"])
        readies = sorted({round(open_pos, 2), round(release + 0.6, 2), round(release + 0.4, 2),
                          round(release + 0.25, 2)}, reverse=True)
        readies = [r for r in readies if r <= open_pos + 1e-9]
        if readies_override:
            readies = sorted(readies_override, reverse=True)

        # 2. Click timing from each ready position.
        for ready in readies:
            arm.set_gripper(ready, wait=True)
            quiet_from = time.perf_counter()
            time.sleep(0.4)
            spurious = counter.last_down_t > quiet_from
            rows = []
            for _ in range(clicks):
                guard()
                x0, y0, _ = counter.read()
                t0 = time.perf_counter()
                arm.set_gripper(press_to, wait=False)
                pressed = _wait(lambda: counter.last_down_t > t0, 0.3)
                t_down = counter.last_down_t
                arm.set_gripper(ready, wait=False)
                released = pressed and _wait(lambda: counter.last_up_t > t_down, 0.4)
                t_up = counter.last_up_t
                time.sleep(0.05)
                x1, y1, _ = counter.read()
                downs_in_click = sum(1 for t, e in counter.buttons() if e > 0 and t >= t0)
                rows.append({
                    "press_ms": 1e3 * (t_down - t0) if pressed else None,
                    "release_ms": 1e3 * (t_up - t0) if released else None,
                    "presses": downs_in_click,
                    "jolt_counts": [x1 - x0, y1 - y0],
                })
                time.sleep(0.15)
            ok = [r for r in rows if r["press_ms"] is not None and r["release_ms"] is not None]
            med = lambda k: sorted(r[k] for r in ok)[len(ok) // 2] if ok else None  # noqa: E731
            summary = {"clicks": len(rows), "ok": len(ok), "double": sum(r["presses"] > 1 for r in rows),
                       "spurious_at_rest": spurious, "press_ms_median": med("press_ms"),
                       "release_ms_median": med("release_ms"),
                       "press_ms_max": max((r["press_ms"] for r in ok), default=None),
                       "jolt_counts_max": max((abs(r["jolt_counts"][0]) + abs(r["jolt_counts"][1]) for r in rows), default=0),
                       "rows": rows}
            result["timing"][str(ready)] = summary
            print(f"ready {ready:.2f}: {summary['ok']}/{summary['clicks']} clean, press median "
                  f"{summary['press_ms_median']} ms (max {summary['press_ms_max']}), release median "
                  f"{summary['release_ms_median']} ms, double {summary['double']}, spurious at rest "
                  f"{spurious}, max jolt {summary['jolt_counts_max']} counts", flush=True)

        # 3. Vibration at the closest ready position that clicked cleanly every time.
        good = [float(r) for r, s in result["timing"].items()
                if s["ok"] == s["clicks"] and s["double"] == 0 and not s["spurious_at_rest"]]
        if good:
            ready = min(good)
            arm.set_gripper(ready, wait=True)
            time.sleep(0.3)
            since = time.perf_counter()
            for fwd, left in ((0, 10), (0, -10), (6, 0), (-6, 0), (5, 8), (-5, -8), (0, 13), (0, -13)):
                guard()
                mouse.move_mouse_mm(fwd, left)
            false_presses = sum(1 for t, e in counter.buttons() if e > 0 and t >= since)
            result["vibration"] = {"ready": ready, "slides": 8, "false_presses": false_presses}
            print(f"vibration at ready {ready:.2f}: {false_presses} false presses over 8 slides", flush=True)
        result["press_point"] = press
        result["release_point"] = release
        result["page"] = page.evaluate("({downs: bench.downs, ups: bench.ups})")
        return result
    finally:
        try:
            if arm.connected:
                arm.set_gripper(open_pos, wait=False)
            mouse.disconnect()
        finally:
            arm.disconnect()
            out.mkdir(parents=True, exist_ok=True)
            (out / "results.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
            print(f"Saved {out / 'results.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--live", action="store_true", help="Open the page and run on the arm.")
    parser.add_argument("--sweeps", type=int, default=3)
    parser.add_argument("--clicks", type=int, default=10)
    parser.add_argument("--press-to", type=float, default=None,
                        help="Gripper position to command for a press (default: gripper.closed).")
    parser.add_argument("--ready", type=float, nargs="*", default=None,
                        help="Ready positions to time (default: open and 0.25-0.6 above the release point).")
    args = parser.parse_args()
    cfg = load_config("robot")
    print(f"Gripper open {cfg['gripper']['open']}, closed {cfg['gripper']['closed']}; "
          f"{args.sweeps} sweeps, {args.clicks} clicks per ready position, then 8 slides.")
    if not args.live:
        print("Plan only. Add --live to run on the arm (clicks go only to the local page).")
        return
    from playwright.sync_api import sync_playwright

    from so101_aimbot.game.aimcrane import AimCraneSession, GameSettings
    from so101_aimbot.sim import virtual_mouse as vm

    vm.make_dpi_aware()
    out = REPO_ROOT / "outputs" / "click_bench" / datetime.now().strftime("%Y%m%d_%H%M%S")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=False, args=["--start-maximized"])
        try:
            session = AimCraneSession(GameSettings())
            page = session.page = browser.new_context(no_viewport=True).new_page()
            page.goto(PAGE.as_uri())
            if not vm.bring_window_to_front(page.title()):
                raise RuntimeError("Could not focus the click benchmark page")
            page.wait_for_timeout(750)
            canvas = None
            for attempt in range(5):
                try:
                    canvas = session._find_canvas()
                    break
                except RuntimeError:
                    page.bring_to_front()
                    page.wait_for_timeout(500)
            if canvas is None:
                raise RuntimeError("Could not find the page's canvas on screen")
            for _ in range(3):
                vm.bring_window_to_front(page.title())
                vm.click_at(*canvas.center)
                if _wait(lambda: page.evaluate("bench.state") == "locked", 1.5):
                    break
            if page.evaluate("bench.state") != "locked":
                raise RuntimeError("The page did not take pointer lock")
            print("Pointer locked on the benchmark page. Running on the arm.", flush=True)
            run(page, cfg, sweeps=args.sweeps, clicks=args.clicks, out=out,
                closed_override=args.press_to, readies_override=args.ready)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
