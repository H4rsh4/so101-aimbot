"""Per-stage wall-clock timing for benchmarks and the live loop."""

from __future__ import annotations

import csv
import math
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class StageStats:
    """Summary of one stage's durations, in milliseconds."""

    name: str
    count: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    max_ms: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class StageTimer:
    """Collect stage durations per iteration.

    ``with timer.stage("detect"): ...`` adds to the current iteration, and
    ``timer.lap()`` closes it. A stage timed twice in one iteration is summed.
    """

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []
        self._stage_names: list[str] = []
        self._current: dict[str, Any] = {}

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, (time.perf_counter() - start) * 1000.0)

    def add(self, name: str, ms: float) -> None:
        """Record a duration measured elsewhere."""
        if name not in self._stage_names:
            self._stage_names.append(name)
        self._current[name] = float(self._current.get(name, 0.0)) + float(ms)

    def lap(self, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Close the current iteration; ``extra`` adds non-timing columns."""
        row = dict(self._current)
        if extra:
            row.update(extra)
        self.rows.append(row)
        self._current = {}
        return row

    @property
    def stage_names(self) -> list[str]:
        return list(self._stage_names)

    def values(self, name: str) -> list[float]:
        return [float(row[name]) for row in self.rows if name in row]

    def summary(self) -> list[StageStats]:
        return [summarize(name, self.values(name)) for name in self._stage_names]


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile, ``q`` in [0, 100]. NaN when empty."""
    if not values:
        return math.nan
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * min(max(q, 0.0), 100.0) / 100.0
    low = math.floor(rank)
    high = math.ceil(rank)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def summarize(name: str, values: Sequence[float]) -> StageStats:
    vals = [float(v) for v in values]
    if not vals:
        return StageStats(name, 0, math.nan, math.nan, math.nan, math.nan)
    return StageStats(
        name=name,
        count=len(vals),
        mean_ms=sum(vals) / len(vals),
        p50_ms=percentile(vals, 50),
        p95_ms=percentile(vals, 95),
        max_ms=max(vals),
    )


def format_stats_table(stats: Sequence[StageStats]) -> str:
    """Fixed-width table of stage statistics for the terminal."""
    width = max([len("stage"), *(len(s.name) for s in stats)])
    lines = [
        f"{'stage':<{width}}  {'n':>5}  {'mean':>8}  {'p50':>8}  {'p95':>8}  {'max':>8}  (ms)"
    ]
    for s in stats:
        lines.append(
            f"{s.name:<{width}}  {s.count:>5}  {s.mean_ms:>8.2f}  {s.p50_ms:>8.2f}  "
            f"{s.p95_ms:>8.2f}  {s.max_ms:>8.2f}"
        )
    return "\n".join(lines)


def write_rows_csv(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    """Write dict rows to CSV; columns are the union of keys in first-seen order."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row))
    return out
