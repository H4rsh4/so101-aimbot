import time

import numpy as np
import pytest

from so101_aimbot.config import REPO_ROOT, load_config
from so101_aimbot.control.response import class_key
from so101_aimbot.control.response_net import N_FEATURES, NetResponse, TravelNet, net_features

NET = REPO_ROOT / "configs" / "response_net_20261218d.npz"


def _config(net_path):
    cfg = dict(load_config("robot")["response_model"])
    cfg["net"] = str(net_path)
    return cfg


def _zero_net(path, n_features=N_FEATURES + 3):
    arrays = {"mu": np.zeros(n_features), "sd": np.ones(n_features), "members": np.array(1), "history": np.array(2)}
    shapes = [(8, n_features), (8, 8), (1, 8)]
    for i, shape in enumerate(shapes):
        arrays[f"m0_w{i}"] = np.zeros(shape)
        arrays[f"m0_b{i}"] = np.zeros(shape[0])
    np.savez(path, **arrays)


def test_features_add_history_columns():
    base = net_features([1.0, 2.0], first=True, fwd=False, direction=1, reversing=False,
                        other_sent=0.0, prev_sent=0.0, prev_delivered=0.0, gap_s=9.0)
    assert base.shape == (2, N_FEATURES)
    assert base[0, 10] == 5.0  # gap capped
    more = net_features(1.0, first=True, fwd=False, direction=1, reversing=False, other_sent=0.0,
                        prev_sent=3.0, prev_delivered=1.0, gap_s=0.1, prev2=(2.0, 0.5))
    assert more.shape == (1, N_FEATURES + 3)
    assert list(more[0, -3:]) == [2.0, 0.5, 1.5]


def test_net_that_never_reaches_the_travel_falls_back_to_the_lines(tmp_path):
    path = tmp_path / "zero.npz"
    _zero_net(path)
    response = NetResponse(_config(path))
    key = class_key("first", "left", 1, False)
    sent = response.command_axes([("left", key, 1, 10.0)], {"fwd": 0.0, "left": 10.0})
    assert sent["left"] == pytest.approx(response.lines.command(key, 10.0))
    assert response.fallbacks > 0 and response.solved == 0


@pytest.mark.skipif(not NET.exists(), reason="trained net not in configs/")
def test_trained_net_slide_delivers_the_wanted_travel():
    response = NetResponse(_config(NET))
    net = TravelNet(NET)
    for kind, want in (("first", 12.0), ("correction", 1.5)):
        key = class_key(kind, "left", -1, True)
        sent = response.command_axes([("left", key, -1, want)], {"fwd": 0.0, "left": -want})["left"]
        assert 0.25 * want <= sent <= want / response.lines.k_range[0] + 8.0
        x = net_features(sent, first=kind == "first", fwd=False, direction=-1, reversing=True, other_sent=0.0,
                         prev_sent=0.0, prev_delivered=0.0, gap_s=5.0,
                         prev2=(0.0, 0.0) if net.history >= 2 else None)
        assert net(x)[0] == pytest.approx(want, abs=0.15)


def test_history_is_kept_per_axis_and_cleared(tmp_path):
    path = tmp_path / "zero.npz"
    _zero_net(path)
    response = NetResponse(_config(path))
    response.observe((1.0, -2.0), (0.8, -1.5))
    response.observe((3.0, 4.0), (2.5, 3.0))
    assert response.prev["left"][:2] == (4.0, 3.0)
    assert response.prev2["left"][:2] == (-2.0, -1.5)
    assert response.prev["fwd"][2] <= time.perf_counter()
    response.reset_history()
    assert response.prev == {"fwd": None, "left": None} and response.prev2 == {"fwd": None, "left": None}
