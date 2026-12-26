"""Independent geometry, timing and action-bound checks for release designs."""

from types import SimpleNamespace

import numpy as np
import pytest

from cardio_env import CardioNavEnv
from cardio_env.release import DESIGNS, LocalMPC, ReleaseEnv, choose_offset, slow_window


def test_disk_and_mirrored_split():
    t = np.array([1.0, 0.0, 0.0])
    for sign in (-1, 1):
        b = SimpleNamespace(lateral_dir=np.array([0.0, sign, 0.0]), dividing_offset=0.5)
        np.testing.assert_allclose(choose_offset([b], t), [0.0, sign * 0.45, 0.0], atol=1e-12)
        b.lateral_dir = t
        np.testing.assert_array_equal(choose_offset([b], t), np.zeros(3))


def test_minimum_window():
    # The mean of a quadratic over a symmetric window is smallest when centred on its minimum.
    field = SimpleNamespace(
        cfg=SimpleNamespace(heart_rate_hz=1.0), waveform_factor=lambda t: (t - 0.5) ** 2
    )
    assert slow_window(field, 0.25) == pytest.approx(0.375)


@pytest.mark.parametrize("design", DESIGNS)
def test_position_and_clock(y_bifurcation_dir, design):
    env = ReleaseEnv(assets_dir=y_bifurcation_dir, target_tip="a")
    env.design = design
    obs, info = env.reset(seed=23)
    ref = CardioNavEnv(assets_dir=y_bifurcation_dir, target_tip="a")
    ref.reset(seed=23)
    assert 0 <= env.t0 < 1 / env.hemo.cfg.heart_rate_hz
    assert np.linalg.norm(env.start_pos[1:]) <= 0.00075
    if design == "phase":
        np.testing.assert_array_equal(env.start_pos, ref.start_pos)
    if design in ("centre", "position"):
        assert env.t0 == ref.t0
    if design == "centre":
        np.testing.assert_allclose(env.start_pos[1:], 0.1 * ref.start_pos[1:])
    assert info["t"] == 0 and info["step"] == 0
    assert env.simulator.cfg.radius_m == pytest.approx(5e-6)
    assert env.simulator.cfg.force_limit_n == pytest.approx(0.25e-9, rel=0.01, abs=0)
    planner = LocalMPC()
    planner.reset(env, "a")
    u = planner.act(obs, info)
    assert np.linalg.norm(u) <= 1.000001 and u[1] > 0


def test_half_offset_preserves_matched_noise(y_bifurcation_dir):
    env = ReleaseEnv(assets_dir=y_bifurcation_dir, target_tip="a")
    env.design = "multi"
    starts = []
    times = []
    for value in (0, 0.5, 1):
        env.offset_scale = value
        env.reset(seed=2201)
        starts.append(env.start_pos.copy())
        times.append(env.t0)
    assert np.linalg.norm(starts[2] - starts[0]) > 1e-6
    np.testing.assert_allclose(starts[1], (starts[0] + starts[2]) / 2, atol=1e-14)
    assert len(set(times)) == 1
    env.offset_scale = 1.01
    with pytest.raises(ValueError):
        env.reset(seed=2201)
