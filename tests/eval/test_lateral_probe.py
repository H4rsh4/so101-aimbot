import numpy as np
import pytest

from so101_aimbot.config import load_config
from so101_aimbot.eval import lateral_probe as probe
from so101_aimbot.eval.motion_probe import RecordingArm


def test_plan_covers_both_directions_without_rehoming():
    original = load_config("robot")
    paths = probe.make_plan(original)
    assert original == load_config("robot")
    assert len(paths) == 24
    assert max(abs(np.cumsum(probe.STEPS))) == 20
    assert sum(probe.STEPS[:20]) == sum(probe.STEPS[20:]) == 0
    q = np.array([original["home_arm_deg"], *(p[-1] for p in paths)])
    assert np.all(np.diff(q[:, 0]) * probe.STEPS > 0)
    assert q[0] == pytest.approx(q[-1], abs=0.2)
    with pytest.raises(ValueError, match="single unclipped"):
        probe.make_plan({**original, "max_radius_mm": 12})


def test_bounded_homing():
    home = [0.0]*5
    q = probe.home_path([12]*5, home)
    assert q[0] == [12]*5 and q[-1] == home
    assert abs(np.diff(q, axis=0)).max() < 0.25
    for first in (12.1, np.nan, np.inf):
        with pytest.raises(ValueError):
            probe.home_path([first]*5, home)


def test_stopping_before_or_during_motion(monkeypatch):
    arm = RecordingArm(load_config("robot"))
    arm.connect()
    q = arm.commanded_arm
    monkeypatch.setattr(probe.time, "sleep", lambda dt: None)
    log = []
    def stop():
        raise RuntimeError("stop")
    with pytest.raises(RuntimeError, match="stop"):
        probe.stream(arm, [q], stop, log, 1, lambda: 1)
    assert not log
    probe.stream(arm, [q], lambda: None, log, 1, lambda: 1)
    assert log == [[1, 1, *q, *q]]
    monkeypatch.setattr(arm, "read_arm", lambda: [q[0]+5,*q[1:]])
    with pytest.raises(RuntimeError, match="tracking error"):
        probe.stream(arm, [q,q], lambda: None, log, 2, lambda: 2)
    assert len(log) == 2


def test_failed_driver_configuration_releases_open_bus(monkeypatch):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    robot = Mock(is_connected=True)
    robot.connect.side_effect = ConnectionError("No status packet")
    driver = SimpleNamespace(SO101Follower=lambda cfg: robot, SO101FollowerConfig=SimpleNamespace)
    monkeypatch.setitem(sys.modules, "lerobot.robots.so_follower", driver)
    arm = probe.ArmController({**load_config("robot"), "port": "dummy", "dry_run": False})
    with pytest.raises(ConnectionError, match="No status packet"):
        arm.connect()
    robot.disconnect.assert_called_once()
    robot.send_action.assert_not_called()
    assert not arm.connected


def test_probe_review_uses_resting_frames_and_counts_only_during_step(tmp_path, monkeypatch):
    from so101_aimbot.eval import lateral_review as review

    (tmp_path / "meta.json").write_text(
        '{"t0_unix_s":0,"canvas_width_px":1440,"calibration_cpi":800}', encoding="utf8"
    )
    probe.write_csv(tmp_path / "steps.csv", "step dx start end rested p0 p1 goal",
                    [[1, 4, 1, 1.4, 2, 2, 2.8, 2.85]])
    probe.write_csv(tmp_path / "counts.csv", "t dx dy", [[.8,15,0],[1.2,100,-2],[1.7,3,0],[2,12,0]])
    probe.write_csv(tmp_path / "target.csv", "t x y",
                    [[.85,0,0],[.90,0,0],[1.4,50,0],[1.85,-25,0],[1.91,-25,0]])
    tracks = np.zeros((5, 1+len(review.BOXES)*3))
    tracks[:, 0] = [.85, .9, 1.4, 1.85, 1.91]
    tracks[:, -2] = [0, 0, 42, 9, 11]
    monkeypatch.setattr(review, "landmark_tracks", lambda *args: tracks)
    review.review(tmp_path)
    with (tmp_path / "response.csv").open() as f:
        row = next(review.csv.DictReader(f))
    assert float(row["raw_x"]) == 103
    assert float(row["late_counts"]) == 3
    assert float(row["plug_up_px"]) == 10
    assert float(row["screen_counts"]) == pytest.approx(101.1, abs=.2)


def test_pose_check_closes_port_without_torque_writes(monkeypatch):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    robot = Mock(is_calibrated=True)
    bus = robot.bus
    bus.motors = probe.ARM_JOINT_NAMES
    bus.is_connected = True
    bus.read.return_value = 0
    bus.sync_read.return_value = dict.fromkeys(probe.ARM_JOINT_NAMES, 0.0)
    monkeypatch.setattr(probe.time, "sleep", lambda dt: None)
    driver = SimpleNamespace(SO101Follower=lambda cfg: robot, SO101FollowerConfig=SimpleNamespace)
    monkeypatch.setitem(sys.modules, "lerobot.robots.so_follower", driver)
    assert probe.read_pose(load_config("robot")) == [0.] * 5
    assert bus.sync_read.call_count == 60
    bus.disconnect.assert_called_once_with(disable_torque=False)
    bus.read.return_value = 1
    with pytest.raises(RuntimeError, match="already on"):
        probe.read_pose(load_config("robot"))
    assert bus.disconnect.call_count == 2
    robot.connect.assert_not_called()
    bus.write.assert_not_called()


def test_camera_regions_are_local_to_each_probe(tmp_path):
    import json
    from so101_aimbot.eval.lateral_review import BOXES, tracking_boxes

    assert tracking_boxes(tmp_path) == BOXES
    regions = {"plug": [207, 76, 244, 114], **{k: v for k, v in BOXES.items() if k != "plug"}}
    path = tmp_path / "landmarks.json"
    path.write_text(json.dumps(regions), encoding="utf8")
    result = tracking_boxes(tmp_path)
    assert list(result) == list(BOXES)
    assert result["plug"] == (207, 76, 244, 114) != BOXES["plug"]
    path.write_text(json.dumps({**regions, "plug": [0, 0, 2048, 1080]}), encoding="utf8")
    with pytest.raises(ValueError, match="plug"):
        tracking_boxes(tmp_path)
