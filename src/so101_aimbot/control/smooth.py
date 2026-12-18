"""Opt-in settings for slower, less reversal-prone AimCrane slides."""

from typing import Any


def smooth_robot_config(robot: dict[str, Any]) -> dict[str, Any]:
    """Scale the trajectory clock without changing the bus interval or servo gains."""
    motion = dict(robot["motion"])
    rate = 0.55
    for order, key in enumerate(
        ("max_velocity_deg_s", "max_acceleration_deg_s2", "max_jerk_deg_s3"), start=1
    ):
        motion[key] = [v * rate**order for v in motion[key]]
    motion["short_deg"] = 0.0  # no faster short slides in this profile
    return {
        **robot,
        "motion": motion,
        "short_move_gain": 1.0,
        "lateral_ignore_radius_ratio": 0.5,
        # Small residuals should never trigger a full reversal allowance.
        # This profile keeps the older direction rule instead of the slack
        # models and count feedback.
        "lateral_slack": None,
        "forward_slack": None,
        "count_feedback": None,
        "response_model": None,
        "lateral_deadband_mm": {"same": 1.0, "reverse": 6.0, "max_extra_ratio": 0.5},
        "lateral_gain": 0.85,
        # Lower game sensitivity increases travel. Keep each individual slide
        # within the range seen in the recordings and re-observe before continuing.
        "max_slide_mm": min(float(robot.get("max_slide_mm", 36.0)), 36.0),
    }
