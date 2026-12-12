"""Combine the perception and motion benchmarks into a per-target time budget.

Reads outputs/bench/perception_summary.json and motion_summary.json, so run
bench-perception and bench-motion first. Each line of the budget is tagged:

  measured  from the benchmarks on this PC
  config    from configs/robot.yaml
  assumed   a guess you set with a flag; replace it with an arm measurement

Model of one target, matching Pipeline.run_once in main.py's loop: each
iteration captures and perceives a frame, streams one move and waits for the
arm to settle. The first move covers --move-mm, later ones --correction-mm.
The click happens once, after the last move.

    pixi run bench-budget
    pixi run bench-budget --iterations 1 --settle-s 0.05 --gripper-s 0.08
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from so101_aimbot.config import REPO_ROOT, load_config
from so101_aimbot.eval.motion_probe import interpolate_stream_s

SCORE_GOAL = 5000


@dataclass(frozen=True, slots=True)
class Budget:
    capture_ms: float
    perceive_ms: float
    first_move_ms: float
    correction_move_ms: float
    settle_ms: float
    gripper_ms: float
    hold_ms: float
    iterations: int

    def lines(self) -> list[tuple[str, float]]:
        extra = self.iterations - 1
        return [
            (f"capture x{self.iterations}", self.capture_ms * self.iterations),
            (f"perception x{self.iterations}", self.perceive_ms * self.iterations),
            ("first move (streamed)", self.first_move_ms),
            (f"correction moves x{extra}", self.correction_move_ms * extra),
            (f"settle x{self.iterations}", self.settle_ms * self.iterations),
            ("gripper close + open", self.gripper_ms * 2),
            ("click hold", self.hold_ms),
        ]

    @property
    def total_ms(self) -> float:
        return sum(ms for _, ms in self.lines())


def main() -> None:
    args = _parse_args()
    perception = _load(args.bench_dir / "perception_summary.json", "bench-perception")
    motion = _load(args.bench_dir / "motion_summary.json", "bench-motion")
    robot = load_config("robot")

    p_scale = _pick(perception["scales"], args.perception_scale, "perception")
    m_scale = _pick(motion["scales"], args.limits_scale, "motion")
    p = perception["scales"][p_scale]
    table = motion["scales"][m_scale]
    stages = {s["name"]: s for s in p["stages"]}

    if "capture" in stages:
        capture_ms, capture_tag = stages["capture"]["p50_ms"], "measured"
    else:
        capture_ms, capture_tag = args.capture_ms, "assumed"
    perceive_ms = p["total_p50_ms"] - (capture_ms if "capture" in stages else 0.0)

    move_mm, move_tag = args.move_mm, "assumed"
    if move_mm is None:
        move_mm = float(perception.get("move_mm", {}).get("p50", 20.0))
        move_tag = "measured" if perception["source"] != "synthetic" else "synthetic frames"

    hold_s = float(robot.get("gripper", {}).get("click_hold_s", 0.12))
    budget = Budget(
        capture_ms=capture_ms,
        perceive_ms=perceive_ms,
        first_move_ms=interpolate_stream_s(table, move_mm) * 1000.0,
        correction_move_ms=interpolate_stream_s(table, args.correction_mm) * 1000.0,
        settle_ms=args.settle_s * 1000.0,
        gripper_ms=args.gripper_s * 1000.0,
        hold_ms=hold_s * 1000.0,
        iterations=args.iterations,
    )
    tags = [capture_tag, "measured", "measured", "measured", "assumed", "assumed", "config"]

    print(
        f"perception: source={perception['source']} scale={p_scale} "
        f"frame={perception['frame_size'][0]}x{perception['frame_size'][1]}   "
        f"motion: limits x{m_scale}"
    )
    print(
        f"first move {move_mm:.1f} mm ({move_tag}), correction {args.correction_mm:g} mm, "
        f"{args.iterations} iteration(s) per target, accuracy {args.accuracy:.0%}\n"
    )
    print(_budget_table(budget, tags))
    print()
    print(_projection(budget.total_ms, args.accuracy))

    print("\nwhat-if (same model, one change at a time):")
    scenarios: list[tuple[str, Budget]] = [
        ("click hold 0.1 s", replace(budget, hold_ms=100.0)),
        ("1 iteration (click on arrival)", replace(budget, iterations=1)),
    ]
    half = _other_scale(perception["scales"], 0.5)
    if half is not None and p_scale != half:
        q = perception["scales"][half]
        scenarios.append(
            (f"perception at scale {half}", replace(budget, perceive_ms=q["total_p50_ms"] - (
                capture_ms if "capture" in stages else 0.0)))
        )
    fastest = max(motion["scales"], key=float)
    if fastest != m_scale:
        t2 = motion["scales"][fastest]
        scenarios.append(
            (f"motion limits x{fastest}", replace(
                budget,
                first_move_ms=interpolate_stream_s(t2, move_mm) * 1000.0,
                correction_move_ms=interpolate_stream_s(t2, args.correction_mm) * 1000.0,
            ))
        )
    combined = budget
    for _, s in scenarios:
        combined = replace(
            combined,
            hold_ms=min(combined.hold_ms, s.hold_ms),
            iterations=min(combined.iterations, s.iterations),
            perceive_ms=min(combined.perceive_ms, s.perceive_ms),
            first_move_ms=min(combined.first_move_ms, s.first_move_ms),
            correction_move_ms=min(combined.correction_move_ms, s.correction_move_ms),
        )
    scenarios.append(("all of the above", combined))
    for name, s in scenarios:
        print(f"  {name:<32} {s.total_ms:>6.0f} ms/target  -> {_score_30_60(s.total_ms, args.accuracy)}")


def _budget_table(budget: Budget, tags: list[str]) -> str:
    total = budget.total_ms
    lines = [f"{'component':<28} {'ms':>7} {'share':>6}  source"]
    for (name, ms), tag in zip(budget.lines(), tags, strict=True):
        lines.append(f"{name:<28} {ms:>7.0f} {ms / total:>6.0%}  {tag}")
    lines.append(f"{'per target':<28} {total:>7.0f}")
    return "\n".join(lines)


def _projection(per_target_ms: float, accuracy: float) -> str:
    lines = []
    for length_s in (30, 60):
        shots = length_s * 1000.0 / per_target_ms
        hits = shots * accuracy
        score = hits * accuracy * 100.0
        # Score = hits x accuracy x 100 must exceed the goal.
        hits_needed = math.floor(SCORE_GOAL / (100.0 * accuracy * accuracy)) + 1
        need_ms = length_s * 1000.0 / (hits_needed / accuracy)
        lines.append(
            f"{length_s} s round: ~{hits:.0f} hits, score ~{score:.0f}  "
            f"(score > {SCORE_GOAL} needs <= {need_ms:.0f} ms per target at this accuracy)"
        )
    return "\n".join(lines)


def _score_30_60(per_target_ms: float, accuracy: float) -> str:
    scores = [length_s * 1000.0 / per_target_ms * accuracy * accuracy * 100.0 for length_s in (30, 60)]
    return f"score ~{scores[0]:.0f} (30 s), ~{scores[1]:.0f} (60 s)"


def _load(path: Path, task: str) -> dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"{path} not found: run `pixi run {task}` first")
    return json.loads(path.read_text())


def _pick(scales: dict[str, Any], wanted: float, label: str) -> str:
    for key in scales:
        if math.isclose(float(key), wanted):
            return key
    raise SystemExit(f"{label} summary has no scale {wanted}; available: {', '.join(scales)}")


def _other_scale(scales: dict[str, Any], wanted: float) -> str | None:
    for key in scales:
        if math.isclose(float(key), wanted):
            return key
    return None


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--bench-dir", type=Path, default=REPO_ROOT / "outputs" / "bench")
    parser.add_argument("--perception-scale", type=float, default=1.0)
    parser.add_argument("--limits-scale", type=float, default=1.0)
    parser.add_argument("--move-mm", type=float, default=None,
                        help="first move distance (default: median from bench-perception)")
    parser.add_argument("--correction-mm", type=float, default=1.0)
    parser.add_argument("--iterations", type=int, default=2,
                        help="frames and moves per target (main.py usually needs 2)")
    parser.add_argument("--settle-s", type=float, default=0.10,
                        help="ASSUMED wait for the arm to settle after each move")
    parser.add_argument("--gripper-s", type=float, default=0.10,
                        help="ASSUMED one-way gripper travel time")
    parser.add_argument("--capture-ms", type=float, default=20.0,
                        help="ASSUMED capture time when the perception source had none")
    parser.add_argument("--accuracy", type=float, default=1.0)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be at least 1")
    return args


if __name__ == "__main__":
    main()
