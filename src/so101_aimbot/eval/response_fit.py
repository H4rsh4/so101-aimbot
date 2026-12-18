"""Fit the direction-aware response model (control/response.py) from bench rounds.

Every logged move with count feedback says what was sent along each mouse
axis (``slide_*_mm``) and what the mouse reported (``count_slide_*_mm``).
This rebuilds each slide's class the way ``MouseController`` does (move
kind, axis, direction of the wanted travel, and whether it reverses the
last slide on that axis since the last re-home) and fits

    delivered = k * sent + c        (along the move, mm)

per class by least squares, dropping the slides the online update would also
skip (sent under ``min_sent_mm``, or more than max(4 mm, 0.6 x sent) off the
line).

    pixi run fit-response 20261218_091237 20261218_091325 ... \
        --out configs/response_model_new.json --compare configs/response_model.json

``--compare`` and the fit itself are scored leave one round out: each round
is predicted by a fit of the others (the file given is scored as it is),
both statically and with the online recursive least squares the arm runs,
replayed in order from that fit.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from so101_aimbot.control.response import DirectionalResponse, class_key
from so101_aimbot.control.response_net import GAP_MAX_S, net_features
from so101_aimbot.eval.recorder import DEFAULT_BENCH_DIR

# MouseController's thresholds (control/mouse.py).
POSITION_TOLERANCE_MM = 0.1
DIR_MIN_SENT_MM = 0.05
MIN_SENT_MM = 0.3


@dataclass(frozen=True, slots=True)
class Slide:
    run: str
    index: int  # move index in the round
    t_s: float
    kind: str
    axis: str
    direction: int
    reversing: bool
    want: float  # along the move, mm
    sent: float
    delivered: float
    other_sent: float  # the other axis's slide in the same move, along its own direction
    prev_sent: float  # last slide on this axis (signed along this move's direction), 0 if none
    prev_delivered: float
    since_prev_s: float
    motion_ms: float
    # From the end of the last slide on this axis to the start of this one
    # (what the controller sees when it plans), GAP_MAX_S if none.
    gap_s: float = GAP_MAX_S
    # The slide before the previous one on this axis (signed along this move), 0 if none.
    prev2_sent: float = 0.0
    prev2_delivered: float = 0.0

    @property
    def key(self) -> str:
        return class_key(self.kind, self.axis, self.direction, self.reversing)


def _num(value: str | None) -> float:
    try:
        return float(value) if value not in (None, "") else math.nan
    except ValueError:
        return math.nan


def load_slides(run_dir: Path) -> list[Slide]:
    """One Slide per axis of every counted move, with its response class."""
    rows = list(csv.DictReader((run_dir / "moves.csv").open(encoding="utf-8")))
    run = run_dir.name
    last_dir = {"fwd": 0, "left": 0}
    last: dict[str, tuple[float, float, float] | None] = {"fwd": None, "left": None}
    last2: dict[str, tuple[float, float, float] | None] = {"fwd": None, "left": None}
    out: list[Slide] = []
    for i, row in enumerate(rows):
        if str(row.get("rehomed", "")).lower() in ("true", "1"):
            last_dir = {"fwd": 0, "left": 0}
            last = {"fwd": None, "left": None}
            last2 = {"fwd": None, "left": None}
        sent = {"fwd": -_num(row.get("slide_dy_mm")), "left": -_num(row.get("slide_dx_mm"))}
        if not all(math.isfinite(v) for v in sent.values()):
            continue
        scale_x = _num(row.get("count_scale_x"))
        delivered = {
            "fwd": -_num(row.get("count_slide_dy_mm")),
            "left": -_num(row.get("count_slide_dx_mm")) * (scale_x if math.isfinite(scale_x) else 1.0),
        }
        want = {"fwd": -_num(row.get("cmd_dy_mm")), "left": -_num(row.get("cmd_dx_mm"))}
        t = _num(row.get("t_s"))
        busy_s = 1e-3 * sum(v for v in (_num(row.get("motion_ms")), _num(row.get("settle_ms"))) if math.isfinite(v))
        for axis, other in (("fwd", "left"), ("left", "fwd")):
            w = want[axis]
            if math.isfinite(w) and abs(w) > POSITION_TOLERANCE_MM and math.isfinite(delivered[axis]):
                d = 1 if w > 0 else -1
                prev = last[axis]
                ow = want[other]
                od = (1 if ow > 0 else -1) if math.isfinite(ow) and ow != 0 else 1
                out.append(Slide(
                    run=run, index=i, t_s=t, kind=row["kind"], axis=axis, direction=d,
                    reversing=last_dir[axis] != d, want=d * w, sent=d * sent[axis],
                    delivered=d * delivered[axis], other_sent=od * sent[other],
                    prev_sent=d * prev[0] if prev else 0.0,
                    prev_delivered=d * prev[1] if prev else 0.0,
                    since_prev_s=(t - prev[2]) if prev else 5.0,
                    motion_ms=_num(row.get("motion_ms")),
                    gap_s=min(max(t - busy_s - prev[2], 0.0), GAP_MAX_S) if prev else GAP_MAX_S,
                    prev2_sent=d * last2[axis][0] if last2[axis] else 0.0,
                    prev2_delivered=d * last2[axis][1] if last2[axis] else 0.0,
                ))
        for axis in ("fwd", "left"):
            if abs(sent[axis]) > DIR_MIN_SENT_MM:
                last_dir[axis] = 1 if sent[axis] > 0 else -1
            if math.isfinite(delivered[axis]):
                last2[axis] = last[axis]
                last[axis] = (sent[axis], delivered[axis], t)
    return out


def fit_line(sent: np.ndarray, delivered: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Least squares line, refitted once without the online update's outliers."""
    keep = sent >= MIN_SENT_MM
    k, c = 1.0, 0.0
    for _ in range(2):
        if keep.sum() >= 2 and np.ptp(sent[keep]) > 0.5:
            k, c = np.polyfit(sent[keep], delivered[keep], 1)
        elif keep.any():
            k, c = 1.0, float(np.mean(delivered[keep] - sent[keep]))
        resid = np.abs(delivered - (k * sent + c))
        keep = (sent >= MIN_SENT_MM) & (resid <= np.maximum(4.0, 0.6 * sent))
    return float(k), float(c), keep


def fit_classes(slides: list[Slide], min_samples: int = 8,
                fallback: dict[str, list[float]] | None = None) -> dict[str, list[float]]:
    """Per-class [k, c, n]; classes with fewer than ``min_samples`` keep ``fallback``."""
    groups: dict[str, list[Slide]] = defaultdict(list)
    for s in slides:
        groups[s.key].append(s)
    out: dict[str, list[float]] = {}
    for key, group in sorted(groups.items()):
        sent = np.array([s.sent for s in group])
        delivered = np.array([s.delivered for s in group])
        k, c, keep = fit_line(sent, delivered)
        if keep.sum() < min_samples and fallback and key in fallback:
            out[key] = [*fallback[key][:2], int(keep.sum())]
        else:
            out[key] = [round(k, 3), round(c, 3), int(keep.sum())]
    if fallback:
        for key, value in fallback.items():
            out.setdefault(key, [*value[:2], 0])
    return out


def _model(classes: dict[str, list[float]], config: dict[str, Any]) -> DirectionalResponse:
    return DirectionalResponse({**config, "init": None, "classes": {k: v[:2] for k, v in classes.items()}})


def score(slides: list[Slide], classes: dict[str, list[float]], config: dict[str, Any],
          *, online: bool) -> dict[str, list[float]]:
    """Absolute prediction errors (mm) by move kind, optionally learning as the arm does."""
    model = _model(classes, config)
    errors: dict[str, list[float]] = defaultdict(list)
    for s in slides:
        if s.sent < MIN_SENT_MM:
            continue
        errors[s.kind].append(abs(s.delivered - model.predict(s.key, s.sent)))
        if online:
            model.update(s.key, s.sent, s.delivered)
    return errors


def leave_one_round_out(by_run: dict[str, list[Slide]], config: dict[str, Any],
                        fallback: dict[str, list[float]] | None, *, online: bool) -> dict[str, list[float]]:
    errors: dict[str, list[float]] = defaultdict(list)
    for run, held in by_run.items():
        train = [s for r, group in by_run.items() if r != run for s in group]
        fitted = fit_classes(train, fallback=fallback)
        for kind, errs in score(held, fitted, config, online=online).items():
            errors[kind].extend(errs)
    return errors


def counted_runs(bench_dir: Path = DEFAULT_BENCH_DIR) -> list[str]:
    """Every round under ``bench_dir`` whose moves carry count-feedback columns."""
    out = []
    for d in sorted(p for p in bench_dir.iterdir() if p.is_dir()):
        moves = d / "moves.csv"
        if moves.exists():
            with moves.open(encoding="utf-8") as handle:
                if any(r.get("count_slide_dx_mm") not in (None, "") for r in csv.DictReader(handle)):
                    out.append(d.name)
    return out


def slide_features(s: Slide, history: int = 1) -> np.ndarray:
    return net_features(
        s.sent, first=s.kind == "first", fwd=s.axis == "fwd", direction=s.direction, reversing=s.reversing,
        other_sent=s.other_sent, prev_sent=s.prev_sent, prev_delivered=s.prev_delivered, gap_s=s.gap_s,
        prev2=(s.prev2_sent, s.prev2_delivered) if history >= 2 else None,
    )[0]


def train_net(slides: list[Slide], *, members: int = 3, epochs: int = 200, hidden: int = 64,
              seed: int = 0, history: int = 2, recent_from: str | None = None,
              recent_weight: float = 1.0) -> dict[str, np.ndarray]:
    """An ensemble of MLPs on delivered travel (Huber loss), as arrays for TravelNet.

    Slides from rounds at or after ``recent_from`` count ``recent_weight`` times.
    """
    import torch

    use = [s for s in slides if s.sent >= MIN_SENT_MM]
    X = np.stack([slide_features(s, history) for s in use]).astype(np.float32)
    y = np.array([s.delivered for s in use], dtype=np.float32)[:, None]
    w = np.array([recent_weight if recent_from and s.run >= recent_from else 1.0 for s in use], dtype=np.float32)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn, yn, wn = torch.tensor((X - mu) / sd), torch.tensor(y), torch.tensor(w / w.mean())[:, None]
    out: dict[str, np.ndarray] = {"mu": mu.astype(np.float64), "sd": sd.astype(np.float64),
                                  "members": np.array(members), "history": np.array(history)}
    for m in range(members):
        torch.manual_seed(seed + m)
        net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden), torch.nn.SiLU(),
                                  torch.nn.Linear(hidden, hidden), torch.nn.SiLU(), torch.nn.Linear(hidden, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
        for _ in range(epochs):
            perm = torch.randperm(len(Xn))
            for i in range(0, len(Xn), 256):
                b = perm[i:i + 256]
                loss = (torch.nn.functional.huber_loss(net(Xn[b]), yn[b], delta=1.0, reduction="none")
                        * wn[b]).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        linears = [layer for layer in net if isinstance(layer, torch.nn.Linear)]
        for i, layer in enumerate(linears):
            out[f"m{m}_w{i}"] = layer.weight.detach().numpy().astype(np.float64)
            out[f"m{m}_b{i}"] = layer.bias.detach().numpy().astype(np.float64)
    return out


def _net_errors(arrays: dict[str, np.ndarray], slides: list[Slide]) -> dict[str, list[float]]:
    import io

    from so101_aimbot.control.response_net import TravelNet

    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    buffer.seek(0)
    net = TravelNet(buffer)
    errors: dict[str, list[float]] = defaultdict(list)
    use = [s for s in slides if s.sent >= MIN_SENT_MM]
    if use:
        pred = net(np.stack([slide_features(s, net.history) for s in use]))
        for s, p in zip(use, pred):
            errors[s.kind].append(abs(s.delivered - float(p)))
    return errors


def _summary(errors: dict[str, list[float]]) -> str:
    parts = []
    for kind in ("first", "correction"):
        e = np.array(errors.get(kind, []))
        if e.size:
            parts.append(f"{kind} {np.mean(e):.2f} mean / {np.median(e):.2f} median (n={e.size})")
    return ", ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="*", help="Run ids (or folders) under outputs/bench.")
    parser.add_argument("--all", action="store_true", help="Use every round with count feedback.")
    parser.add_argument("--exclude", nargs="*", default=[], help="Run ids to leave out (with --all).")
    parser.add_argument("--net", type=Path, help="Train the travel net (control/response_net.py) and write it here (.npz).")
    parser.add_argument("--history", type=int, default=2, choices=[1, 2],
                        help="Previous slides on the axis the net sees (default 2).")
    parser.add_argument("--recent-from", default=None,
                        help="With --net, weight rounds from this run id on by --recent-weight.")
    parser.add_argument("--recent-weight", type=float, default=3.0)
    parser.add_argument("--holdout", type=int, default=3,
                        help="With --net, first score a net trained without the last N rounds on them (default 3).")
    parser.add_argument("--out", type=Path, help="Write the fitted classes here (response_model.json format).")
    parser.add_argument("--compare", type=Path, help="An existing response model file to score.")
    parser.add_argument("--config", type=Path, default=None,
                        help="robot.yaml for the online-update settings (default: configs/robot.yaml).")
    args = parser.parse_args()
    if args.net:
        # Before numpy's first fit: once its math DLLs are loaded torch fails
        # to load its own (WinError 127 on shm.dll).
        import torch  # noqa: F401

    from so101_aimbot.config import load_config

    robot = load_config("robot") if args.config is None else json.loads(args.config.read_text())
    config = dict(robot.get("response_model") or {})
    names = list(args.runs) + (counted_runs() if args.all else [])
    names = [n for n in dict.fromkeys(names) if Path(n).name not in set(args.exclude)]
    if not names:
        parser.error("give run ids or --all")
    dirs = [Path(r) if Path(r).is_dir() else DEFAULT_BENCH_DIR / r for r in names]
    by_run = {d.name: load_slides(d) for d in dirs}
    slides = [s for group in by_run.values() for s in group]
    print(f"{len(slides)} counted slides from {len(by_run)} rounds")

    old = None
    if args.compare:
        old = json.loads(args.compare.read_text(encoding="utf-8"))["classes"]
        print(f"{args.compare.name} as it is:   static {_summary(score(slides, old, config, online=False))}")
        print(f"{'':{len(args.compare.name) + 14}s}online {_summary(score(slides, old, config, online=True))}")
    if len(by_run) > 1:
        print(f"refit, leave one round out: static {_summary(leave_one_round_out(by_run, config, old, online=False))}")
        print(f"{'':27s}online {_summary(leave_one_round_out(by_run, config, old, online=True))}")

    fitted = fit_classes(slides, fallback=old)
    print(f"{'class':24s}{'k':>7s}{'c':>7s}{'n':>5s}" + (f"{'old k':>8s}{'old c':>7s}" if old else ""))
    for key, (k, c, n) in fitted.items():
        line = f"{key:24s}{k:7.3f}{c:7.2f}{n:5d}"
        if old and key in old:
            line += f"{old[key][0]:8.3f}{old[key][1]:7.2f}"
        print(line)
    if args.net:
        if args.holdout and len(by_run) > args.holdout:
            held_runs = list(by_run)[-args.holdout:]
            train = [s for r, g in by_run.items() if r not in held_runs for s in g]
            held = [s for r in held_runs for s in by_run[r]]
            print(f"Held out {', '.join(held_runs)}:")
            print(f"  lines fit without them: {_summary(score(held, fit_classes(train, fallback=old), config, online=False))}")
            opts = dict(history=args.history, recent_from=args.recent_from, recent_weight=args.recent_weight)
            print(f"  net trained without them: {_summary(_net_errors(train_net(train, **opts), held))}")
        arrays = train_net(slides, history=args.history, recent_from=args.recent_from,
                           recent_weight=args.recent_weight)
        np.savez(args.net, **arrays)
        print(f"Trained on {len(slides)} slides; wrote {args.net}")
    if args.out:
        payload = {
            "source": "least-squares fit of delivered (counts) vs sent per class (eval/response_fit.py), rounds "
                      + ", ".join(by_run),
            "note": "[k, c, samples]: delivered = k * sent + c along the move, mm. Axes are MouseController's "
                    "fwd/left. Classes with under 8 samples keep the --compare file's line.",
            "classes": fitted,
        }
        args.out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
