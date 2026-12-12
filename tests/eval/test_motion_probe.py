"""Dry-run motion probe: predicted stream times from the real controller."""

from __future__ import annotations

import math

import pytest

from so101_aimbot.config import load_config
from so101_aimbot.eval.motion_probe import (
    interpolate_stream_s,
    scaled_motion_config,
    summarize_by_distance,
    sweep,
)


@pytest.fixture(scope="module")
def config() -> dict:
    return load_config("robot")


def test_longer_moves_take_longer(config: dict) -> None:
    probes = sweep(config, [2.0, 20.0], [0.0, 90.0])
    assert all(p.reachable for p in probes)
    short = [p.stream_s for p in probes if p.distance_mm == 2.0]
    long = [p.stream_s for p in probes if p.distance_mm == 20.0]
    assert min(long) > max(short) > 0.0
    for p in probes:
        assert p.lifts == 0
        assert p.endpoint_error_mm < 0.5


def test_higher_limits_are_faster(config: dict) -> None:
    slow = sweep(config, [10.0], [0.0])[0]
    fast = sweep(config, [10.0], [0.0], limits_scale=4.0)[0]
    assert fast.stream_s < slow.stream_s


def test_move_past_radius_lifts(config: dict) -> None:
    cfg = {**config, "max_radius_mm": 10.0}
    probe = sweep(cfg, [15.0], [0.0])[0]
    assert probe.lifts == 1
    assert probe.trajectories == 5  # slide, lift, over home, drop, slide
    assert math.isnan(probe.endpoint_error_mm)


def test_summary_interpolates(config: dict) -> None:
    table = summarize_by_distance(sweep(config, [2.0, 20.0], [0.0]))
    mid = interpolate_stream_s(table, 11.0)
    assert table[0]["stream_s_mean"] < mid < table[1]["stream_s_mean"]


def test_scaled_config_does_not_mutate(config: dict) -> None:
    before = list(config["motion"]["max_velocity_deg_s"])
    scaled = scaled_motion_config(config, 2.0)
    assert scaled["motion"]["max_velocity_deg_s"] == [2 * v for v in before]
    assert config["motion"]["max_velocity_deg_s"] == before
