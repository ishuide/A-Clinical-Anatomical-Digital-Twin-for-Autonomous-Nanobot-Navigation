import math

import numpy as np
import pytest

from cardio_env import CardioNavEnv, DigitalVascularEnv, DistributionShiftConfig, HemodynamicField
from cardio_env.anticipation import AnticipationPlanner
from cardio_env.planners import GraphGuidedPlanner
from cardio_env.pulsing import WallCycle, transit


def test_wall_continuity():
    c = WallCycle(1, 0.002, 1e-5, 2000)
    p = np.zeros(3)
    r = np.array([0.0, 0.001, 0.0])
    np.testing.assert_allclose(
        c.wall(p, r, 0.25)[0], [0, 0.001 * math.sqrt(1.02), 0.002], atol=1e-14
    )
    np.testing.assert_allclose(c.wall(p, r, 1)[0], r, atol=1e-14)
    assert c.velocity(0.001, 0.04, 0.001, 0, 1e-7)[1] == pytest.approx(c.wall(p, r, 0)[1][1])
    assert c.velocity(0.001, 0.04, 0.001, 0, 1e-7)[0] == pytest.approx(0, abs=1e-15)
    for t in (0, 0.12, 0.5):
        h = 1e-6
        storage = 0.04 * (c.area(0.001, t + h)[0] - c.area(0.001, t - h)[0]) / (2 * h)
        assert 1e-7 - c.flux(0.001, 0.04, t, 1e-7) == pytest.approx(storage, abs=1e-16)
    with pytest.raises(ValueError):
        WallCycle(1, 0, 0.001, 1000)


def test_transit_and_cycle(straight_tube_dir):
    field = HemodynamicField(DigitalVascularEnv(straight_tube_dir, load_trimesh=False))
    hz = field.cfg.heart_rate_hz
    assert np.mean(
        [field.waveform_factor(i / (hz * 10000)) for i in range(10000)]
    ) == pytest.approx(1, abs=1e-7)
    field.cfg.pulsatility = 0
    for motion in (0, 0.002):
        rows = transit(WallCycle(excursion_m=motion), field, 0.01)
        assert rows[-1]["t"] == pytest.approx(0.04 / (0.025 * 2 * (1 - 0.4**2)))
        assert rows[-1]["clearance"] == pytest.approx(0.000595)


def test_mirror_and_reduced_flow(y_bifurcation_dir):
    env = CardioNavEnv(assets_dir=y_bifurcation_dir, release_radial_jitter=0, target_tip="a")
    for scale in (1, 0.02):
        for tip, sign in [("a", 1), ("b", -1)]:
            obs, info = env.reset(
                seed=0,
                options=dict(target_tip=tip, shift_cfg=DistributionShiftConfig(flow_scale=scale)),
            )
            ref = GraphGuidedPlanner()
            ref.reset(env, tip)
            for mode in ("early", "adaptive", "clearance"):
                planner = AnticipationPlanner(mode)
                planner.reset(env, tip)
                u = planner.act(obs, info)
                assert u[1] * sign > 0 and np.linalg.norm(u) <= 1.000001
                if scale < 0.5:
                    np.testing.assert_array_equal(u, ref.act(obs, info))


def test_moving_junction(y_bifurcation_dir):
    from cardio_env.pulsing import MovingTree

    field = HemodynamicField(DigitalVascularEnv(y_bifurcation_dir, load_trimesh=False))
    tree = MovingTree(field, WallCycle(1, 0.001))
    for t in [0, 0.125, 0.25, 0.5, 1]:
        p = tree.centreline("P", t)[-1]
        for child in ("A", "B"):
            np.testing.assert_allclose(p, tree.centreline(child, t)[0], atol=1e-13)
        pos = np.array([0.01, 0, 0.001 * math.sin(math.tau * t)])
        q = tree.evaluate(pos, t)
        assert q["clearance"] == pytest.approx(0.0015)
        assert q["flow"][2] == pytest.approx(0.001 * math.tau * math.cos(math.tau * t), abs=1e-12)
    seg = field.env.segments
    assert seg["P"].flow_rate == pytest.approx(2 * seg["A"].flow_rate, abs=0)
    assert seg["B"].flow_rate == pytest.approx(seg["A"].flow_rate, abs=0)


def test_convergence(straight_tube_dir):
    field = HemodynamicField(DigitalVascularEnv(straight_tube_dir, load_trimesh=False))
    for motion in (0, 0.002):
        for c in (0, 1e-5):
            samples = [transit(WallCycle(1.2, motion, c, 2000), field, h) for h in (0.01, 0.005)]
            assert abs(samples[0][-1]["t"] - samples[1][-1]["t"]) < 0.001
            assert all(min(r["clearance"] for r in rows) > 0 for rows in samples)


def test_asymmetric_fork_and_zero_force(y_bifurcation_dir):
    import json

    fixture = y_bifurcation_dir / "coronary_topology.json"
    data = json.loads(fixture.read_text())
    child = next(e for e in data["edges"] if e["id"] == "A")
    child["local_radii"] = [0.0008] * len(child["centerline"])
    child["radius"] = 0.0008
    fixture.write_text(json.dumps(data))
    env = CardioNavEnv(assets_dir=y_bifurcation_dir, release_radial_jitter=0, target_tip="a")
    for scale in (1.0, 0.0):
        obs, info = env.reset(
            seed=0,
            options=dict(target_tip="a", shift_cfg=DistributionShiftConfig(actuation_scale=scale)),
        )
        planner = AnticipationPlanner("clearance")
        planner.reset(env, "a")
        action = planner.act(obs, info)
        if scale:
            assert action[1] > 0
            assert env.digital_env.segments["A"].flow_rate < env.digital_env.segments["B"].flow_rate
        else:
            np.testing.assert_array_equal(action, np.zeros(3))
