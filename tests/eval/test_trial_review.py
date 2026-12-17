import math

import numpy as np
import pytest

from so101_aimbot.eval.trial_capture import (
    StreamSpec,
    capture_command,
    parse_dshow_devices,
    specs_from_config,
    stream_stats,
)
from so101_aimbot.eval.trial_review import (
    build_spans,
    debounce,
    estimate_delay,
    moment_at,
    moving_mask,
    pick_clips,
    still_times,
)


def move_row(t_s, target_id, move_index, px, mm=(0.0, 0.0), ik=1.0, motion=200.0, settle=50.0):
    return {
        "t_s": str(t_s), "kind": "first" if move_index == 0 else "correction",
        "target_id": str(target_id), "move_index": str(move_index),
        "px_dx": str(px[0]), "px_dy": str(px[1]),
        "cmd_dx_mm": str(mm[0]), "cmd_dy_mm": str(mm[1]),
        "ik_ms": str(ik), "motion_ms": str(motion), "settle_ms": str(settle),
    }


def target_row(t_s, target_id, outcome="hit", cycle_ms=700.0, final=(2.0, -1.0), click_ms=50.0):
    return {
        "t_s": str(t_s), "target_id": str(target_id), "outcome": outcome, "reason": "",
        "cycle_ms": str(cycle_ms), "click_ms": str(click_ms),
        "final_dx_px": "" if final is None else str(final[0]),
        "final_dy_px": "" if final is None else str(final[1]),
        "target_radius_px": "31",
    }


def test_spans_put_moves_on_the_log_clock_and_fill_residuals():
    moves = [
        move_row(1.0, 0, 0, (200.0, 10.0), ik=10, motion=300, settle=40),
        move_row(1.5, 0, 1, (60.0, -4.0)),
    ]
    targets = build_spans(moves, [target_row(1.7, 0, cycle_ms=1000.0)])
    (target,) = targets
    first, second = target.moves
    assert first.t_start == pytest.approx(1.0 - 0.35)
    assert first.t_motion_start == pytest.approx(0.66)
    assert first.t_motion_end == pytest.approx(0.96)
    assert first.t_end == 1.0
    assert first.left == (60.0, -4.0)  # the next move's ask
    assert second.left == (2.0, -1.0)  # the target's final offset
    assert first.achieved()[0] == pytest.approx(0.7)
    assert first.achieved()[1] is None  # 10 px asks are too small to judge
    assert target.t_start == pytest.approx(0.7)
    assert target.corrections == 1 and target.tag == "1corr" and target.problem


def test_unfinished_target_from_moves_only():
    targets = build_spans([move_row(2.0, 5, 0, (100.0, 0.0))], [])
    assert targets[0].outcome == "unfinished"
    assert targets[0].moves[0].left is None
    assert targets[0].moves[0].slide_mm is None


def test_review_keeps_planned_and_compensated_travel_separate():
    row = move_row(2.0, 5, 0, (40.0, 0.0), mm=(2.0, 0.0))
    row.update(slide_dx_mm="11", slide_dy_mm="0")
    move = build_spans([row], [])[0].moves[0]
    assert move.mm == (2.0, 0.0)
    assert move.slide_mm == (11.0, 0.0)


def test_moment_phases():
    targets = build_spans(
        [move_row(1.0, 0, 0, (200.0, 0.0), ik=10, motion=300, settle=40)],
        [target_row(1.2, 0, cycle_ms=800.0, click_ms=60.0)],
    )
    assert moment_at(0.5, targets).phase == "waiting for a frame"
    assert moment_at(0.655, targets).phase == "planning"
    assert moment_at(0.8, targets).phase == "moving"
    assert moment_at(0.98, targets).phase == "settling"
    assert moment_at(1.17, targets).phase == "clicking"
    assert moment_at(5.0, targets).target is None
    # The decision still shows the move (and so its ask).
    decision_t, label = still_times(targets[0])[0]
    assert label == "move 1 decision" and moment_at(decision_t, targets).move is not None


def test_debounce_spreads_a_burst_without_drift():
    period = 1 / 30
    arrival = np.arange(60) * period
    arrival[20:26] = arrival[25]  # five queued frames released with the sixth
    fixed = debounce(arrival)
    assert np.all(np.diff(fixed) > 0)
    assert fixed[25] == arrival[25]
    assert fixed[19] == pytest.approx(arrival[19])
    # A steady stream slightly faster than nominal stays put.
    steady = np.arange(300) * 0.0329
    np.testing.assert_allclose(debounce(steady), steady)


def test_delay_found_from_motion_energy():
    rng = np.random.default_rng(0)
    moves_rows, targets_rows, t = [], [], 0.5
    for k in range(25):
        motion = rng.uniform(120, 320)
        t += motion / 1e3 + 0.06
        moves_rows.append(move_row(t, k, 0, (150.0, 0.0), ik=1, motion=motion, settle=60))
        t += rng.uniform(0.2, 0.5)
        targets_rows.append(target_row(t, k, cycle_ms=700.0))
    targets = build_spans(moves_rows, targets_rows)
    moves = [m for tg in targets for m in tg.moves]
    true_delay = 0.137
    times = np.arange(0.0, t + 1.0, 1 / 30)
    energy = moving_mask(times - true_delay, moves) * 5.0 + rng.normal(0, 1.0, len(times))
    delay, corr, _, _ = estimate_delay(times, energy, moves)
    assert delay == pytest.approx(true_delay, abs=0.02)
    assert corr > 0.5

    # A few results-page flashes used to drown out the entire round.
    energy[len(times) // 2:len(times) // 2 + 2] = 1000.0
    energy[times < 0.4] = 300.0
    delay, corr, _, _ = estimate_delay(times, energy, moves)
    assert delay == pytest.approx(true_delay, abs=0.02)
    assert corr > 0.5


def test_pick_clips_worst_first_plus_one_clean():
    moves = [move_row(1.0 + i, i, 0, (100.0, 0.0)) for i in range(4)]
    moves.append(move_row(1.5, 1, 1, (40.0, 0.0)))
    moves.append(move_row(3.5, 3, 1, (40.0, 0.0)))
    moves.append(move_row(3.7, 3, 2, (20.0, 0.0)))
    rows = [
        target_row(1.3, 0),
        target_row(1.9, 1),
        target_row(2.4, 2, outcome="aborted", final=None, click_ms=0.0),
        target_row(3.9, 3),
    ]
    clips = pick_clips(build_spans(moves, rows), max_clips=10)
    assert [c.target_id for c in clips] == [2, 3, 1, 0]
    assert clips[-1].tag == "clean"


def test_capture_command_and_device_parsing():
    listing = (
        '[in#0 @ 0] "USB2.0 FHD UVC WebCam" (video)\n'
        '[in#0 @ 0]   Alternative name "@device_pnp_x"\n'
        '[in#0 @ 0] "HD Pro Webcam C920" (video)\n'
        '[in#0 @ 0] "Microphone (HD Pro Webcam C920)" (audio)\n'
    )
    assert parse_dshow_devices(listing) == ["USB2.0 FHD UVC WebCam", "HD Pro Webcam C920"]

    specs = specs_from_config({
        "screen": {"output_idx": 0, "fps": 60},
        "cameras": {
            "overhead": {"device": "HD Pro Webcam C920",
                         "input": {"vcodec": "mjpeg", "video_size": "1920x1080", "framerate": 30}},
            "off": {"device": "x", "enabled": False},
        },
    })
    assert [s.name for s in specs] == ["screen", "overhead"]
    cam = capture_command("ffmpeg", specs[1], __import__("pathlib").Path("o.mkv"),
                          encoder="h264_nvenc", quality=23)
    assert cam[cam.index("-c:v") + 1] == "copy"  # MJPEG is copied during the round
    assert "-use_wallclock_as_timestamps" in cam and "-copyts" in cam
    assert cam.index("-vcodec") < cam.index("-i")  # input options come before the input
    screen = capture_command("ffmpeg", StreamSpec("screen", "screen", fps=60), __import__("pathlib").Path("s.mkv"),
                             encoder="libx264", quality=23)
    assert "hwdownload,format=bgra" in screen


def test_stream_stats():
    times = [0.0, 0.033, 0.066, 0.2, 0.233]
    stats = stream_stats(times, 30.0)
    assert stats["frames"] == 5
    assert stats["max_gap_ms"] == pytest.approx(134.0)
    assert stats["long_gaps"] == 1
    assert math.isclose(stats["fps"], 4 / 0.233, rel_tol=1e-2)
