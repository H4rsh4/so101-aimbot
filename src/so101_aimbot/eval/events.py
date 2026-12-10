"""Structured timing events emitted by the live pipeline during benchmarks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

BenchEventCallback = Callable[["BenchEvent"], None]

FieldValue = float | int | str | bool


@dataclass(frozen=True, slots=True)
class BenchEvent:
    """One instrumentation sample.

    ``kind`` is ``frame`` (perception thread, one per camera frame), ``move``
    (one per arm move) or ``target`` (one per finished target, hit or aborted).
    """

    kind: str
    monotonic_s: float
    fields: dict[str, FieldValue] = field(default_factory=dict)


def coerce_fields(raw: dict[str, Any]) -> dict[str, FieldValue]:
    return {k: v for k, v in raw.items() if isinstance(v, (float, int, str, bool))}
