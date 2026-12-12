"""Predict how long arm moves take, without the arm.

Runs the real MouseController against a dry-run arm for a sweep of pad
distances and directions, starting from home each time, and reports:

  stream   time to stream the planned trajectory (samples x dt_s); the real
           arm takes at least this long, plus servo lag and settling
  ik       IK solve time on this PC
  lifts    lift -> home -> drop cycles (moves past max_radius_mm)
  z up/dn  how far the mouse leaves the pad plane mid-slide (joint-space
           interpolation does not hold the contact height)
  pace     the joint whose limits set the duration

Use --limits-scale to see what raising the velocity/accel/jerk limits in
configs/robot.yaml would buy (e.g. --limits-scale 1 2 4).

    pixi run bench-motion
    pixi run bench-motion --limits-scale 1 2 4
"""

from __future__ import annotations

# Same workaround as main.py: pinocchio and OpenCV each ship OpenMP on Windows.
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import json
import time
from pathlib import Path

from so101_aimbot.config import REPO_ROOT, load_config
from so101_aimbot.eval.motion_probe import summarize_by_distance, sweep
from so101_aimbot.eval.timing import write_rows_csv
from so101_aimbot.planning.calibrate import load_mouse_calibration

DEFAULT_DISTANCES = [0.5, 1, 2, 3.5, 5, 7.5, 10, 15, 20, 30, 40, 60, 80, 120, 150]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--distances", type=float, nargs="+", default=DEFAULT_DISTANCES,
                        help="pad move distances in mm")
    parser.add_argument("--directions", type=int, default=8,
                        help="number of evenly spaced move directions")
    parser.add_argument("--limits-scale", type=float, nargs="+", default=[1.0],
                        help="multiply velocity/accel/jerk limits (what-if)")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "outputs" / "bench")
    args = parser.parse_args()

    config = load_config("robot")
    directions = [360.0 * i / args.directions for i in range(args.directions)]
    calibration = load_mouse_calibration()
    stamp = time.strftime("%Y%m%d_%H%M%S")

    print(
        f"robot.yaml: dt_s={config['motion']['dt_s']}  "
        f"max_radius_mm={config.get('max_radius_mm')}  "
        f"lift_mm={config.get('lift_mm')}  "
        f"click_hold_s={config.get('gripper', {}).get('click_hold_s')}"
    )
    print(
        f"mouse.yaml: 1 mm of pad = {calibration.px_per_mm_x:.1f} px (x), "
        f"{calibration.px_per_mm_y:.1f} px (y)\n"
    )

    summary: dict[str, object] = {
        "created": stamp,
        "dt_s": config["motion"]["dt_s"],
        "click_hold_s": float(config.get("gripper", {}).get("click_hold_s", 0.12)),
        "px_per_mm": [calibration.px_per_mm_x, calibration.px_per_mm_y],
        "scales": {},
    }
    all_rows = []
    for scale in args.limits_scale:
        probes = sweep(config, args.distances, directions, limits_scale=scale)
        table = summarize_by_distance(probes)
        summary["scales"][str(scale)] = table  # type: ignore[index]
        all_rows += [{"limits_scale": scale, **p.as_dict()} for p in probes]
        print(f"limits x{scale:g}  ({len(directions)} directions per distance, from home)")
        print(_format_table(table, calibration.px_per_mm_x))
        print()

    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = write_rows_csv(args.out / f"motion_{stamp}.csv", all_rows)
    json_path = args.out / "motion_summary.json"
    json_path.write_text(json.dumps(summary, indent=2))
    print(f"per-move rows: {csv_path}")
    print(f"summary for bench-budget: {json_path}")
    print(
        "\nNot measured here (needs the arm): servo lag behind the set-points, "
        "the settle wait after each move, gripper travel, bus I/O per sample."
    )


def _format_table(table: list[dict[str, object]], px_per_mm_x: float) -> str:
    lines = [
        f"{'mm':>6} {'~px(x)':>7} {'stream ms':>10} {'max ms':>8} {'ik ms':>6} "
        f"{'lifts':>5} {'z up':>6} {'z dn':>6}  {'pace':<14} unreachable"
    ]
    for row in table:
        unreachable = row["unreachable_directions_deg"]
        missing = (
            f"{len(unreachable)}/{row['directions']} dirs "
            f"({', '.join(f'{d:g}' for d in unreachable)} deg)"
            if unreachable
            else ""
        )
        lines.append(
            f"{row['distance_mm']:>6g} {row['distance_mm'] * px_per_mm_x:>7.0f} "
            f"{row['stream_s_mean'] * 1000:>10.0f} {row['stream_s_max'] * 1000:>8.0f} "
            f"{row['ik_ms_mean']:>6.2f} {row['lifts_max']:>5d} "
            f"{row['z_up_mm_max']:>6.2f} {row['z_down_mm_min']:>6.2f}  "
            f"{row['limiting_joint']:<14} {missing}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    main()
