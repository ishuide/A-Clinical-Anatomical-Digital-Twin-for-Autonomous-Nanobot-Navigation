import math

import numpy as np
import pytest

from cardio_env.digital_env import DigitalVascularEnv
from cardio_env.network import PulseNetwork
from cardio_env.physics import HemodynamicConfig, HemodynamicField


def test_fork_storage(y_bifurcation_dir):
    env = DigitalVascularEnv(y_bifurcation_dir, load_trimesh=False)
    field = HemodynamicField(env)
    net = PulseNetwork(field)
    a, b, p = [net.series[k] for k in "ABP"]
    np.testing.assert_allclose(a, b, atol=1e-15)
    np.testing.assert_allclose(a[:, 0] + b[:, 0], p[:, 1], atol=1e-16)
    assert net.residual < 1e-16
    assert np.ptp(p[:, 3]) > 0
    volume = math.pi * 0.0015**2 * 0.02
    np.testing.assert_allclose(
        p[:, 0] - p[:, 1], volume * (p[:, 3] - np.roll(p[:, 3], 1)) / net.dt, atol=1e-16
    )
    np.testing.assert_allclose(net.sample("A", 0), net.sample("A", 1 / net.hz))


def test_rc_tube(straight_tube_dir):
    env = DigitalVascularEnv(straight_tube_dir, load_trimesh=False)
    field = HemodynamicField(env, HemodynamicConfig(waveform="sinusoidal"))
    # Analytic sinusoidal transfer function of a single reservoir with terminal load.
    r = 0.001
    tau = (
        (80 * env.blood_viscosity / r**3 + 4 * env.blood_viscosity * 0.04 / (math.pi * r**4))
        * math.pi
        * r
        * r
        * 0.04
        * 1e-5
    )
    errors = []
    for n in (64, 128, 256):
        net = PulseNetwork(field, steps=n)
        phi = np.arange(n) * 2 * np.pi / n
        x = 2 * np.pi * net.hz * tau
        exact = 1 + field.cfg.pulsatility * (np.sin(phi) - x * np.cos(phi)) / (1 + x * x)
        errors.append(np.max(abs(net.series["T"][:, 1] / env.segments["T"].flow_rate - exact)))
    assert errors[2] < 0.55 * errors[1] < 0.55**2 * errors[0]
    with pytest.raises(ValueError):
        PulseNetwork(field, -1)


def test_moving_lumen(straight_tube_dir):
    from cardio_env.physics import MicrorobotSimulator

    env = DigitalVascularEnv(straight_tube_dir, load_trimesh=False)
    field = HemodynamicField(env)
    field.network = PulseNetwork(field)
    field.moving_walls = True
    sim = MicrorobotSimulator(env, field)
    # Prescribe a 10% dilation followed by a linear drop in area ratio to 0.81.
    a = field.network.series["T"]
    a[0, 3] = 1.21
    a[1, 3] = 0.81
    dt = field.network.dt
    p = np.array([0.02, 0.0011, 0.0])
    v, _, g = field.evaluate(p, 0)
    assert g.local_radius == pytest.approx(0.0011)
    assert v[0] == pytest.approx(0, abs=1e-12)
    assert v[1] == pytest.approx(-0.4 * 0.001 / (2 * 1.1 * dt))
    assert not sim.create_state([0.02, 0.001, 0.0], 0).collided
    state = sim.create_state([0.02, 0.001, 0.0], dt)
    assert state.collided
    assert state.pos[1] == pytest.approx(0.0009 - sim.cfg.radius_m - sim.cfg.wall_margin_m)
    assert state.wall_clearance_m == pytest.approx(sim.cfg.wall_margin_m)
    assert env.query_geometry(p).local_radius == pytest.approx(0.001)
