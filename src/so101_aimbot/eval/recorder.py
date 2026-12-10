"""Collect pipeline bench events and write them as per-run CSV tables."""

from __future__ import annotations

import csv
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from so101_aimbot.eval.events import BenchEvent


def _repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise FileNotFoundError("Repo root not found (no pyproject.toml above this file)")


DEFAULT_BENCH_DIR = _repo_root() / "outputs" / "bench"

TABLES = {"frame": "frames.csv", "move": "moves.csv", "target": "targets.csv"}


@dataclass(slots=True)
class BenchRecorder:
    """Thread-safe event sink; rows are stamped with seconds since ``started_at``."""

    started_at: float = field(default_factory=time.perf_counter)
    rows: dict[str, list[dict[str, object]]] = field(
        default_factory=lambda: {kind: [] for kind in TABLES}
    )
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def callback(self, event: BenchEvent) -> None:
        table = self.rows.get(event.kind)
        if table is None:
            return
        row: dict[str, object] = {"t_s": round(event.monotonic_s - self.started_at, 4)}
        row.update(event.fields)
        with self._lock:
            table.append(row)

    def elapsed_s(self) -> float:
        return time.perf_counter() - self.started_at

    def write_csvs(self, run_dir: Path, *, until_s: float | None = None) -> None:
        """Write one CSV per table, dropping rows after ``until_s``."""
        run_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            snapshot = {kind: list(rows) for kind, rows in self.rows.items()}
        for kind, filename in TABLES.items():
            rows = [
                r for r in snapshot[kind]
                if until_s is None or float(r["t_s"]) <= until_s  # type: ignore[arg-type]
            ]
            columns: list[str] = []
            for row in rows:
                columns.extend(k for k in row if k not in columns)
            with (run_dir / filename).open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=columns or ["t_s"])
                writer.writeheader()
                writer.writerows(rows)
