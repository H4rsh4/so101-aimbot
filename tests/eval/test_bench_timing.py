"""Tests for the stage timer used by the benchmarks and the live loop."""

from __future__ import annotations

import math

import pytest

from so101_aimbot.eval.timing import StageTimer, percentile, summarize, write_rows_csv


def test_percentile_interpolates() -> None:
    values = [1.0, 2.0, 3.0, 4.0]
    assert percentile(values, 0) == 1.0
    assert percentile(values, 50) == pytest.approx(2.5)
    assert percentile(values, 100) == 4.0
    assert math.isnan(percentile([], 50))


def test_timer_sums_repeated_stages_and_keeps_extras() -> None:
    timer = StageTimer()
    timer.add("detect", 2.0)
    timer.add("detect", 3.0)
    timer.add("plan", 1.0)
    row = timer.lap({"targets": 3})
    assert row == {"detect": 5.0, "plan": 1.0, "targets": 3}

    with timer.stage("detect"):
        pass
    timer.lap()
    assert timer.stage_names == ["detect", "plan"]
    assert len(timer.values("detect")) == 2
    assert timer.values("plan") == [1.0]


def test_summary_and_csv(tmp_path) -> None:
    stats = summarize("move", [10.0, 20.0, 30.0])
    assert stats.count == 3
    assert stats.mean_ms == pytest.approx(20.0)
    assert stats.p50_ms == pytest.approx(20.0)
    assert stats.max_ms == 30.0

    path = write_rows_csv(tmp_path / "rows.csv", [{"a": 1}, {"a": 2, "b": 3}])
    assert path.read_text().splitlines() == ["a,b", "1,", "2,3"]
