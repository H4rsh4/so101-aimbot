"""Predict arm move times without hardware.

The real ``MouseController`` runs against a dry-run arm that records every
streamed trajectory. The controller streams one Ruckig sample every ``dt_s``
and the arm follows those set-points, so ``samples × dt_s`` is how long the
same move streams on the real arm. What this cannot see is the servo lag
behind the set-points and the wait for the arm to settle afterwards: those
need the arm.

Forward kinematics on each streamed sample also shows how far the mouse
leaves the pad plane mid-move. The controller interpolates in joint space, so
the tip does not stay exactly at the contact height between the endpoints.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from ruckig import InputParameter, Ruckig, Trajectory

from so101_aimbot.control.arm import ArmController
from so101_aimbot.control.mouse import MouseController
from so101_aimbot.planning.kinematics import ACTIVE_JOINTS, IKError, So101Kinematics


class RecordingArm(ArmController):
    """Dry-run arm that groups commanded samples into trajectories.

    ``MouseController`` calls ``wait_until_settled`` after every trajectory,
    which marks where one ends.
    """

    def __init__(self, config: Mapping[str, Any]) -> None:
        super().__init__({**dict(config), "dry_run": True, "port": None})
        self.trajectories: list[list[list[float]]] = []
        self._samples: list[list[float]] = []

    def move_arm(self, arm_deg: Sequence[float]) -> None:
        super().move_arm(arm_deg)
        self._samples.append([float(v) for v in arm_deg])

    def wait_until_settled(self, **kwargs: Any) -> None:
        super().wait_until_settled(**kwargs)
        if self._samples:
            self.trajectories.append(self._samples)
            self._samples = []

    def clear(self) -> None:
        self.trajectories = []
        self._samples = []


class TimedKinematics(So101Kinematics):
    """Records how long each IK solve takes, in milliseconds."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.ik_ms: list[float] = []

    def inverse(self, *args: Any, **kwargs: Any) -> list[float]:
        start = time.perf_counter()
        try:
            return super().inverse(*args, **kwargs)
        finally:
            self.ik_ms.append((time.perf_counter() - start) * 1000.0)


@dataclass(slots=True)
class MoveProbe:
    """One commanded pad move, starting from home."""

    distance_mm: float
    direction_deg: float
    trajectories: int
    lifts: int
    stream_s: float
    ik_ms: float
    compute_ms: float
    z_up_mm: float
    z_down_mm: float
    endpoint_error_mm: float
    limiting_joint: str
    joint_delta_deg: list[float] = field(default_factory=list)
    reachable: bool = True

    def as_dict(self) -> dict[str, Any]:
        row = {
            name: getattr(self, name)
            for name in (
                "distance_mm",
                "direction_deg",
                "trajectories",
                "lifts",
                "stream_s",
                "ik_ms",
                "compute_ms",
                "z_up_mm",
                "z_down_mm",
                "endpoint_error_mm",
                "limiting_joint",
                "reachable",
            )
        }
        for name, delta in zip(ACTIVE_JOINTS, self.joint_delta_deg, strict=False):
            row[f"delta_{name}_deg"] = delta
        return row


def scaled_motion_config(config: Mapping[str, Any], limits_scale: float) -> dict[str, Any]:
    """Copy of the robot config with velocity, acceleration and jerk scaled."""
    cfg = dict(config)
    motion = dict(cfg.get("motion", {}))
    for key in ("max_velocity_deg_s", "max_acceleration_deg_s2", "max_jerk_deg_s3"):
        motion[key] = [float(v) * float(limits_scale) for v in motion[key]]
    cfg["motion"] = motion
    return cfg


def build_probe(config: Mapping[str, Any]) -> tuple[RecordingArm, MouseController, TimedKinematics]:
    arm = RecordingArm(config)
    home = [float(v) for v in config["home_arm_deg"]]
    kinematics = TimedKinematics(
        config.get("urdf_path", "assets/so101/so101_new_calib.urdf"),
        home,
        target_frame=str(config.get("target_frame", "gripper_frame_link")),
    )
    mouse = MouseController(arm, kinematics=kinematics, config=dict(arm._cfg))
    mouse.connect()
    return arm, mouse, kinematics


def probe_move(
    arm: RecordingArm,
    mouse: MouseController,
    kinematics: TimedKinematics,
    distance_mm: float,
    direction_deg: float,
) -> MoveProbe:
    """Run one move from home through the real controller and measure it."""
    arm.home()
    arm.clear()
    kinematics.ik_ms.clear()

    start = time.perf_counter()
    try:
        mouse.move_polar(distance_mm, direction_deg)
    except IKError:
        return MoveProbe(
            distance_mm=float(distance_mm),
            direction_deg=float(direction_deg),
            trajectories=0,
            lifts=0,
            stream_s=math.nan,
            ik_ms=sum(kinematics.ik_ms),
            compute_ms=(time.perf_counter() - start) * 1000.0,
            z_up_mm=math.nan,
            z_down_mm=math.nan,
            endpoint_error_mm=math.nan,
            limiting_joint="",
            reachable=False,
        )
    compute_ms = (time.perf_counter() - start) * 1000.0

    dt_s = mouse.dt_s
    trajectories = list(arm.trajectories)
    samples = sum(len(t) for t in trajectories)
    contact_z = mouse.contact_z_mm

    z_up = 0.0
    z_down = 0.0
    for traj in trajectories:
        z = [kinematics.forward(s[:4]).position_mm[2] - contact_z for s in traj]
        start_on_pad = abs(
            kinematics.forward(traj[0][:4]).position_mm[2] - contact_z
        ) < 1.0
        if start_on_pad and abs(z[-1]) < 1.0:  # a slide on the pad, not a lift
            z_up = max(z_up, max(z))
            z_down = min(z_down, min(z))

    final_xy = mouse.current_pad_xy_mm()
    if trajectories and len(trajectories) == 1:
        theta = math.radians(direction_deg)
        expected = (distance_mm * math.cos(theta), distance_mm * math.sin(theta))
        endpoint_error = math.hypot(final_xy[0] - expected[0], final_xy[1] - expected[1])
    else:
        endpoint_error = math.nan  # a lift resets home mid-move

    first = trajectories[0] if trajectories else [[0.0] * 5]
    deltas = [first[-1][i] - (arm._home_arm_deg[i]) for i in range(4)]
    limiting = limiting_joint(deltas, mouse.limits) if trajectories else ""

    return MoveProbe(
        distance_mm=float(distance_mm),
        direction_deg=float(direction_deg),
        trajectories=len(trajectories),
        lifts=max(0, (len(trajectories) - 1) // 3),
        stream_s=samples * dt_s,
        ik_ms=sum(kinematics.ik_ms),
        compute_ms=compute_ms,
        z_up_mm=float(z_up),
        z_down_mm=float(z_down),
        endpoint_error_mm=float(endpoint_error),
        limiting_joint=limiting,
        joint_delta_deg=deltas,
    )


def limiting_joint(deltas_deg: Sequence[float], limits: Any) -> str:
    """The joint whose own time-optimal move is longest; it sets the pace."""
    longest = -1.0
    name = ""
    for i, delta in enumerate(deltas_deg):
        duration = single_joint_duration(
            float(delta),
            limits.velocity_deg_s[i],
            limits.acceleration_deg_s2[i],
            limits.jerk_deg_s3[i],
        )
        if duration > longest:
            longest = duration
            name = ACTIVE_JOINTS[i]
    return name


def single_joint_duration(delta_deg: float, v: float, a: float, j: float) -> float:
    if abs(delta_deg) < 1e-9:
        return 0.0
    otg = Ruckig(1)
    inp = InputParameter(1)
    inp.current_position = [0.0]
    inp.target_position = [delta_deg]
    inp.max_velocity = [v]
    inp.max_acceleration = [a]
    inp.max_jerk = [j]
    traj = Trajectory(1)
    otg.calculate(inp, traj)
    return float(traj.duration)


def sweep(
    config: Mapping[str, Any],
    distances_mm: Sequence[float],
    directions_deg: Sequence[float],
    *,
    limits_scale: float = 1.0,
) -> list[MoveProbe]:
    cfg = scaled_motion_config(config, limits_scale)
    arm, mouse, kinematics = build_probe(cfg)
    probes = []
    for distance in distances_mm:
        for direction in directions_deg:
            probes.append(probe_move(arm, mouse, kinematics, distance, direction))
    return probes


def summarize_by_distance(probes: Sequence[MoveProbe]) -> list[dict[str, Any]]:
    """Aggregate over directions for each distance."""
    out: list[dict[str, Any]] = []
    for distance in sorted({p.distance_mm for p in probes}):
        every = [p for p in probes if p.distance_mm == distance]
        group = [p for p in every if p.reachable]
        unreachable = [p.direction_deg for p in every if not p.reachable]
        joints = [p.limiting_joint for p in group if p.limiting_joint]
        row: dict[str, Any] = {
            "distance_mm": distance,
            "directions": len(every),
            "unreachable_directions_deg": unreachable,
            "limiting_joint": max(set(joints), key=joints.count) if joints else "",
        }
        if group:
            row.update(
                stream_s_mean=float(np.mean([p.stream_s for p in group])),
                stream_s_max=float(np.max([p.stream_s for p in group])),
                ik_ms_mean=float(np.mean([p.ik_ms for p in group])),
                lifts_max=int(max(p.lifts for p in group)),
                z_up_mm_max=float(max(p.z_up_mm for p in group)),
                z_down_mm_min=float(min(p.z_down_mm for p in group)),
            )
        else:
            row.update(
                stream_s_mean=math.nan, stream_s_max=math.nan, ik_ms_mean=math.nan,
                lifts_max=0, z_up_mm_max=math.nan, z_down_mm_min=math.nan,
            )
        out.append(row)
    return out


def interpolate_stream_s(table: Sequence[Mapping[str, Any]], distance_mm: float) -> float:
    """Mean stream time at ``distance_mm``, linear between swept distances."""
    rows = [row for row in table if not math.isnan(float(row["stream_s_mean"]))]
    xs = [float(row["distance_mm"]) for row in rows]
    ys = [float(row["stream_s_mean"]) for row in rows]
    if not xs:
        raise ValueError("empty motion table")
    return float(np.interp(distance_mm, xs, ys))
