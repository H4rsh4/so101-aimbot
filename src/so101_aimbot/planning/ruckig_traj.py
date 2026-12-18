"""Jerk-limited trajectories for the four moving arm joints."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ruckig import InputParameter, OutputParameter, Result, Ruckig, Synchronization

DOFS = 4

# "phase" makes every joint follow the same profile shape, so the move is a
# straight line in joint space. With "time" the joints only finish together;
# in between they drift apart, and on the SO-101 that lifts and drops the
# mouse by up to about 2.5 mm during a 24 mm forward move. Both take the same
# time for moves that start and end at rest. Ruckig falls back to "time" when
# phase synchronization is impossible.
SYNCHRONIZATION = {
    "phase": Synchronization.Phase,
    "time": Synchronization.Time,
}


def _values(values: Sequence[float], label: str) -> list[float]:
    vals = [float(v) for v in values]
    if len(vals) != DOFS:
        raise ValueError(f"{label} must contain {DOFS} values")
    return vals


@dataclass(frozen=True, slots=True)
class JointLimits:
    velocity_deg_s: list[float]
    acceleration_deg_s2: list[float]
    jerk_deg_s3: list[float]

    @classmethod
    def from_config(cls, config: dict[str, object]) -> JointLimits:
        return cls(
            _values(config["max_velocity_deg_s"], "max_velocity_deg_s"),  # type: ignore[arg-type]
            _values(config["max_acceleration_deg_s2"], "max_acceleration_deg_s2"),  # type: ignore[arg-type]
            _values(config["max_jerk_deg_s3"], "max_jerk_deg_s3"),  # type: ignore[arg-type]
        )


def run_joint_trajectory(
    *,
    dt_s: float,
    current_deg: Sequence[float],
    target_deg: Sequence[float],
    limits: JointLimits,
    on_sample: Callable[[list[float]], None],
    realtime: bool = True,
    synchronization: str = "phase",
    should_stop: Callable[[], bool] | None = None,
    retarget: Callable[[list[float]], Sequence[float] | None] | None = None,
    decel_scale: float = 1.0,
) -> bool:
    """Stream a four-joint trajectory in degrees.

    ``should_stop`` is checked after every sample; when it returns True the
    stream ends there and the servos hold that sample. Returns True if the
    trajectory was stopped early. ``retarget`` gets every sample too; when it
    returns joint angles they become the new target and Ruckig continues
    from the current position, velocity and acceleration (no stop).
    ``decel_scale`` < 1 brakes each joint at that fraction of its
    acceleration limit (it still accelerates at the full limit).
    """
    if dt_s <= 0.0:
        raise ValueError("dt_s must be positive")
    if synchronization not in SYNCHRONIZATION:
        raise ValueError(
            f"synchronization must be one of {sorted(SYNCHRONIZATION)}, got {synchronization!r}"
        )
    otg = Ruckig(DOFS, float(dt_s))
    inp = InputParameter(DOFS)
    out = OutputParameter(DOFS)

    inp.current_position = _values(current_deg, "current_deg")
    inp.current_velocity = [0.0] * DOFS
    inp.current_acceleration = [0.0] * DOFS
    inp.target_position = _values(target_deg, "target_deg")
    inp.target_velocity = [0.0] * DOFS
    inp.max_velocity = limits.velocity_deg_s
    inp.max_acceleration = limits.acceleration_deg_s2
    if decel_scale < 1.0:
        # Braking is negative acceleration for a joint moving up, positive for one moving down.
        up = [t >= c for c, t in zip(inp.current_position, inp.target_position)]
        inp.max_acceleration = [a if u else a * decel_scale for a, u in zip(limits.acceleration_deg_s2, up)]
        inp.min_acceleration = [-a * decel_scale if u else -a for a, u in zip(limits.acceleration_deg_s2, up)]
    inp.max_jerk = limits.jerk_deg_s3
    inp.synchronization = SYNCHRONIZATION[synchronization]

    res = Result.Working
    next_t = time.perf_counter()
    while res == Result.Working:
        res = otg.update(inp, out)
        if res not in (Result.Working, Result.Finished):
            raise ValueError(f"Ruckig failed with result {res}")
        on_sample(list(out.new_position))
        if res == Result.Working and should_stop is not None and should_stop():
            return True
        if res == Result.Working and retarget is not None:
            new_target = retarget(list(out.new_position))
            if new_target is not None:
                inp.target_position = _values(new_target, "retarget")
        out.pass_to_input(inp)
        if realtime:
            next_t += float(dt_s)
            sleep_s = next_t - time.perf_counter()
            if sleep_s > 0.0:
                time.sleep(sleep_s)
    return False
