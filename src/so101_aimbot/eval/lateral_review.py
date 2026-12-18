"""Review a 24-slide SO-101 probe offline, using a fixed C920 placement."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

from so101_aimbot.eval.trial_capture import find_tool, frame_times

# Half-resolution boxes in this bench's overhead image. Inspect landmarks.jpg
# before interpreting their motion. Upward image movement is screen right.
BOXES = {
    "base": (845, 275, 935, 360),
    "shoulder": (707, 155, 768, 248),
    "shoulder": (707, 155, 768, 248),
    "upper": (675, 18, 789, 111),
    "wrist": (488, 170, 554, 236),
    "holder": (418, 146, 477, 224),
    "plug": (300, 206, 343, 248),
}


def read_matrix(path: Path):
    return np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)


def tracking_boxes(run: Path) -> dict[str, tuple[int, int, int, int]]:
    """Allow a camera shift between sessions without changing older measurements."""
    path = run / "landmarks.json"
    if not path.exists():
        return BOXES
    locations = json.loads(path.read_text(encoding="utf-8"))
    if set(locations) != set(BOXES):
        raise ValueError(f"Expected tracking regions {list(BOXES)}")
    for name in BOXES:
        x, y, u, v = locations[name]
        if not (0 <= x < u <= 960 and 0 <= y < v <= 540):
            raise ValueError(f"Invalid half-resolution region for {name}")
    return {name: tuple(locations[name]) for name in BOXES}


def landmark_tracks(run: Path, start: float, finish: float, t0: float,
                    *, output: Path | None = None) -> np.ndarray:
    output = output if output is not None else run
    boxes = tracking_boxes(run)
    path = run / "video" / "overhead.mkv"
    times = np.asarray(frame_times(find_tool("ffprobe"), path)) - t0
    cap = cv2.VideoCapture(str(path))
    reference = None
    tracks = []
    try:
        for t in times:
            if t > finish or not cap.grab():
                break
            if t < start:
                continue
            ok, frame = cap.retrieve()
            if not ok or frame.shape[:2] != (1080, 1920):
                raise ValueError("Expected 1920x1080 C920 video")
            im = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            if reference is None:
                reference = gray
                pts, regions = [], []
                for name, (x, y, u, v) in boxes.items():
                    patch = gray[y:v, x:u]
                    points = cv2.goodFeaturesToTrack(patch, 40, 0.005, 4)
                    if points is None:
                        raise ValueError(f"No features in {name}. Check camera placement.")
                    pts.extend(points[:, 0] + [x, y])
                    regions.extend([name] * len(points))
                    cv2.rectangle(im, (x, y), (u, v), (80, 235, 210), 1)
                    cv2.putText(im, name, (x, max(13, y-5)), 0, .45, (80, 235, 210), 1)
                cv2.imwrite(str(output / "landmarks.jpg"), im)
                p0 = np.float32(pts)
                labels = np.array(regions)
                guess = p0.copy()
            p1, status, err = cv2.calcOpticalFlowPyrLK(
                reference, gray, p0, guess.copy(), winSize=(23, 23), maxLevel=2,
                flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            )
            back, ok2, _ = cv2.calcOpticalFlowPyrLK(
                gray, reference, p1, p0.copy(), winSize=(23, 23), maxLevel=2,
                flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            )
            valid = (status[:, 0] > 0) & (ok2[:, 0] > 0) & (err[:, 0] < 22)
            valid &= np.linalg.norm(back - p0, axis=1) < 1.5
            row = [t]
            for name in BOXES:
                ids = labels == name
                keep = ids & valid
                if keep.sum() < 3:
                    row.extend([math.nan, math.nan, int(keep.sum())])
                    continue
                move = np.median(p1[keep] - p0[keep], axis=0)
                guess[ids] = p0[ids] + move
                row.extend([2 * move[0], -2 * move[1], int(keep.sum())])
            tracks.append(row)
    finally:
        cap.release()
    if not tracks:
        raise ValueError("No camera samples in the requested interval")
    data = np.asarray(tracks)
    names = [f"{k}_{q}" for k in BOXES for q in ("right_px", "up_px", "features")]
    np.savetxt(output / "tracks.csv", data, delimiter=",", header="t_s," + ",".join(names),
               fmt="%.5f", comments="")
    return data


def difference(series: np.ndarray, s: float, e: float, col: int) -> float:
    """Stationary windows, after video latency and clear of the next command."""
    def median(t):
        values = series[(series[:, 0] >= t - .18) & (series[:, 0] < t - .025), col]
        values = values[np.isfinite(values)]
        return float(np.median(values)) if len(values) >= 2 else math.nan

    return median(e) - median(s)


def review(run: Path) -> None:
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    steps = read_matrix(run / "steps.csv")
    target = read_matrix(run / "target.csv")
    raw = read_matrix(run / "counts.csv")
    if not len(steps) or not len(raw):
        raise ValueError("No completed slides or no raw movement events")
    t0 = meta["t0_unix_s"]
    tracks = landmark_tracks(run, steps[0, 2] - .35, steps[-1, 4] + .1, t0)
    focal = meta["canvas_width_px"] / (2 * math.tan(math.radians(40)))
    target[:, 1] = -np.degrees(np.arctan(target[:, 1] / focal)) / .0165
    output = []
    for step, dx, start, end, rested, pan0, pan1, goal in steps:
        counts = raw[(raw[:, 0] >= start) & (raw[:, 0] < rested)]
        projected = difference(target, start, rested, 1)
        row = {
            "step": int(step), "ask_mm": dx, "pan_goal_deg": goal,
            "pan_change_deg": pan1-pan0, "raw_x": counts[:, 1].sum(),
            "raw_y": counts[:, 2].sum(), "screen_counts": projected,
            "sensor_mm": counts[:, 1].sum() * 25.4 / meta["calibration_cpi"],
            "late_counts": counts[counts[:, 0] > end + .15, 1].sum(),
        }
        for i, name in enumerate(BOXES):
            for axis, col in (("right", 1), ("up", 2)):
                row[f"{name}_{axis}_px"] = difference(tracks, start, rested, 3*i+col)
        output.append({k: round(float(v), 4) for k, v in row.items()})
    with (run / "response.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    print("Inspect landmarks.jpg to verify tracking. Horizontal signs follow screen right.")
    print(" step   ask mm  pan deg   wrist px    plug px   raw X   screen X   sensor mm")
    for row in output:
        print("".join(f"{row[k]:{w}.{dec}f}" for k, w, dec in (
            ("step", 5, 0), ("ask_mm", 9, 0), ("pan_change_deg", 9, 2),
            ("wrist_up_px", 11, 1), ("plug_up_px", 11, 1), ("raw_x", 8, 0),
            ("screen_counts", 11, 1), ("sensor_mm", 12, 2))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    review(parser.parse_args().run)
