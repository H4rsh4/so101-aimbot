from __future__ import annotations

import numpy as np
import pytest

from so101_aimbot.planning.ruckig_traj import JointLimits, run_joint_trajectory


def test_joint_trajectory_finishes_at_target() -> None:
    samples: list[list[float]] = []
    target = [5.0, -3.0, 2.0, 1.0]
    limits = JointLimits(
        velocity_deg_s=[20.0] * 4,
        acceleration_deg_s2=[100.0] * 4,
        jerk_deg_s3=[500.0] * 4,
    )

    run_joint_trajectory(
        dt_s=0.01,
        current_deg=[0.0] * 4,
        target_deg=target,
        limits=limits,
        on_sample=samples.append,
        realtime=False,
    )

    assert samples
    assert np.allclose(samples[-1], target)
    assert max(abs(sample[0]) for sample in samples) <= target[0] + 1e-9


def _stream(synchronization: str) -> list[list[float]]:
    samples: list[list[float]] = []
    run_joint_trajectory(
        dt_s=0.01,
        current_deg=[0.0] * 4,
        # One joint travels far, the others a little: their own fastest
        # profiles have different shapes, which is what time sync leaves.
        target_deg=[-0.3, 4.4, -11.5, 5.0],
        limits=JointLimits(
            velocity_deg_s=[250.0, 250.0, 300.0, 300.0],
            acceleration_deg_s2=[2000.0, 2000.0, 2500.0, 2500.0],
            jerk_deg_s3=[20000.0, 20000.0, 25000.0, 25000.0],
        ),
        on_sample=samples.append,
        realtime=False,
        synchronization=synchronization,
    )
    return samples


def _max_progress_spread(samples: list[list[float]], target: list[float]) -> float:
    """Largest gap between joints' fractions of their own travel at one sample."""
    spread = 0.0
    for sample in samples:
        fractions = [s / t for s, t in zip(sample, target, strict=True)]
        spread = max(spread, max(fractions) - min(fractions))
    return spread


def test_phase_sync_moves_joints_along_a_straight_line() -> None:
    target = [-0.3, 4.4, -11.5, 5.0]
    phase = _stream("phase")
    time_sync = _stream("time")

    assert np.allclose(phase[-1], target)
    assert _max_progress_spread(phase, target) < 1e-6
    assert _max_progress_spread(time_sync, target) > 0.05
    # Phase sync costs no time for a move from rest to rest.
    assert len(phase) == len(time_sync)


def test_unknown_synchronization_is_rejected() -> None:
    with pytest.raises(ValueError, match="synchronization"):
        _stream("bogus")
