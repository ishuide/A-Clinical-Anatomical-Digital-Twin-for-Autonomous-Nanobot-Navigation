"""
Oracle tests for behaviour the mutation check (`scripts/mutation_check.py`) found untested.

Each test names the injected bug it must catch. Expected values come from hand arithmetic or
closed-form physics written beside the assertion, never from running the code under test.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from cardio_env import (
    CardioNavEnv,
    DigitalVascularEnv,
    DistributionShiftConfig,
    HemodynamicConfig,
    HemodynamicField,
    MicrorobotConfig,
    MicrorobotSimulator,
    PassiveDriftPlanner,
)

STEADY = HemodynamicConfig(pulsatility=0.0)  # waveform factor == 1, flow independent of time
MU = 0.0035  # Pa*s, default blood viscosity
K_B = 1.380649e-23  # J/K, exact SI value


# ----------------------------------------------------------------------------- physics
def test_force_clipping_scales_onto_the_actuation_ball(straight_tube_dir) -> None:
    """Catches: clip ratio inverted (f_mag / f_max)."""
    env = DigitalVascularEnv(straight_tube_dir, load_trimesh=False)
    sim = MicrorobotSimulator(env, HemodynamicField(env, STEADY), MicrorobotConfig(enable_brownian=False))
    f_max = sim.cfg.force_limit_n
    # |(3, 0, 4) f_max| = 5 f_max -> clipped to f_max along the same direction: (0.6, 0, 0.8) f_max
    clipped = sim.clip_force(np.array([3.0, 0.0, 4.0]) * f_max)
    np.testing.assert_allclose(clipped, np.array([0.6, 0.0, 0.8]) * f_max, rtol=1e-12)
    # inside the ball the command is untouched
    inside = np.array([0.3, -0.4, 0.0]) * f_max
    np.testing.assert_array_equal(sim.clip_force(inside), inside)


def test_brownian_step_variance_is_two_d_dt(straight_tube_dir) -> None:
    """Catches: Brownian sigma with 10x the variance. Sample variance vs Stokes-Einstein 2 D dt."""
    env = DigitalVascularEnv(straight_tube_dir, inlet_mean_speed=1e-9, load_trimesh=False)
    cfg = MicrorobotConfig(seed=7)
    sim = MicrorobotSimulator(env, HemodynamicField(env, STEADY), cfg)
    state = sim.create_state(np.array([0.01, 0.0, 0.0]))  # on the axis: no wall, mobility 1
    dt = 1.0
    # D = k_B T / (6 pi mu a) = 1.380649e-23 * 310.15 / (6 pi * 3.5e-3 * 5e-6) = 1.2985e-14 m^2/s
    d_expected = K_B * cfg.temperature_k / (6.0 * math.pi * MU * cfg.radius_m)
    assert d_expected == pytest.approx(1.2985e-14, rel=1e-3, abs=0.0)
    n = 3000
    disp = np.empty((n, 3))
    for i in range(n):
        nxt, _, _, _ = sim.step(state, np.zeros(3), dt)
        disp[i] = nxt.pos - state.pos
    # 9000 axis samples: the sample variance has relative s.d. sqrt(2 / 9000) = 1.5%; 6% is 4 s.d.
    # abs=0: pytest.approx's default abs tolerance (1e-12) dwarfs a 2.6e-14 m^2 variance
    var = float(np.var(disp - disp.mean(axis=0), ddof=1))
    assert var == pytest.approx(2.0 * d_expected * dt, rel=0.06, abs=0.0)


def test_substeps_keep_drift_below_a_quarter_radius(straight_tube_dir, monkeypatch) -> None:
    """Catches: adaptive sub-step cap 0.25 R -> 2.5 R."""
    env = DigitalVascularEnv(straight_tube_dir, load_trimesh=False)
    sim = MicrorobotSimulator(env, HemodynamicField(env, STEADY), MicrorobotConfig(enable_brownian=False))
    hs: list[float] = []
    real_step = sim._step

    def spy(state, force, h, v_flow):
        hs.append(h)
        return real_step(state, force, h, v_flow)

    monkeypatch.setattr(sim, "_step", spy)
    state = sim.create_state(np.array([0.005, 0.0, 0.0]))
    # max_disp_m out of the way so the R/4 bound is the active one
    sim.advance(state, np.zeros(3), dt=0.02, max_disp_m=1.0)
    # axis speed 0.25 m/s * (n+2)/n = 0.25 * 1.8 = 0.45 m/s; bound uses 1.5 v + v_self per sub-step
    drift = 1.5 * 0.45 + sim.max_self_speed
    r_quarter = 0.25 * 1e-3
    assert sum(hs) == pytest.approx(0.02, rel=1e-12)
    assert max(hs) * drift <= r_quarter * (1.0 + 1e-9)
    # 0.02 s * 0.67576 m/s / 0.25 mm = 54.06 -> 55 sub-steps
    assert len(hs) == math.ceil(0.02 * drift / r_quarter) == 55


# ----------------------------------------------------------------------------- hydraulics
def test_poiseuille_resistance_of_a_straight_tube(straight_tube_dir) -> None:
    """Catches: Poiseuille prefactor 8 -> 4."""
    env = DigitalVascularEnv(straight_tube_dir, load_trimesh=False)
    # R = 8 mu L / (pi r^4) = 8 * 3.5e-3 * 0.04 / (pi * 1e-12) = 3.5651e8 Pa s / m^3
    assert env.segments["T"].hydraulic_resistance == pytest.approx(3.5651e8, rel=1e-4)


def test_asymmetric_bifurcation_splits_by_murray_terminal_beds(tmp_path) -> None:
    """Catches: terminal bed conductance r^3 -> r^2."""
    from conftest import _edge, write_topology

    j = [0.02, 0.0, 0.0]
    nodes = {
        "root": {"pos": [0, 0, 0], "type": "inlet"},
        "j": {"pos": j, "type": "junction"},
        "a": {"pos": [0.035, 0.01, 0.0], "type": "outlet"},
        "b": {"pos": [0.035, -0.01, 0.0], "type": "outlet"},
    }
    edges = [
        _edge("P", "root", "j", [0, 0, 0], j, 1.5e-3, 1.5e-3),
        _edge("A", "j", "a", j, [0.035, 0.01, 0.0], 1.0e-3, 1.0e-3),
        _edge("B", "j", "b", j, [0.035, -0.01, 0.0], 0.5e-3, 0.5e-3),
    ]
    env = DigitalVascularEnv(write_topology(tmp_path / "ya", nodes, edges), load_trimesh=False)
    # Each branch: L = hypot(15, 10) mm = 18.028 mm; series R = 8 mu L / (pi r^4) + 80 mu / r^3
    #   A (r 1.0 mm): 1.6068e8 + 2.8000e8 = 4.4068e8;  B (r 0.5 mm): 2.5709e9 + 2.2400e9 = 4.8109e9
    #   Q_A / Q_B = 4.8109e9 / 4.4068e8 = 10.917   (an r^2 bed would give 15.98)
    q_a, q_b, q_p = (env.segments[k].flow_rate for k in ("A", "B", "P"))
    assert q_a / q_b == pytest.approx(10.917, rel=1e-3)
    assert q_a + q_b == pytest.approx(q_p, rel=1e-12, abs=0.0)  # mass conservation at the junction


# ----------------------------------------------------------------------------- environment
def test_actuation_shift_scales_the_force_limit(nav_env: CardioNavEnv) -> None:
    """Catches: actuation_scale divides F_max instead of multiplying."""
    f0 = nav_env.robot_cfg.force_limit_n
    nav_env.reset(seed=0, options={"shift_cfg": DistributionShiftConfig(actuation_scale=0.5)})
    assert nav_env.simulator.cfg.force_limit_n == pytest.approx(0.5 * f0, rel=1e-12, abs=0.0)
    nav_env.reset(seed=0)
    assert nav_env.simulator.cfg.force_limit_n == pytest.approx(f0, rel=1e-12, abs=0.0)


def test_wall_contact_is_penalised_in_the_reward(straight_tube_dir) -> None:
    """Catches: contact penalty added instead of subtracted."""
    env = CardioNavEnv(
        topology_path=straight_tube_dir / "coronary_topology.json", target_tip="tip", release_radial_jitter=0.0
    )
    # Flow 1e-6 of rest: axial progress is ~nm per step, so the reward is all penalties
    env.reset(seed=0, options={"target_tip": "tip", "shift_cfg": DistributionShiftConfig(flow_scale=1e-6)})
    for _ in range(200):  # 1 mm at 0.76 mm/s reaches the wall in ~70 steps of 20 ms
        _, reward, term, trunc, info = env.step(np.array([0.0, 1.0, 0.0], dtype=np.float32))
        assert not (term or trunc)
        if env.state.collided:
            break
    assert env.state.collided
    # At the wall clearance / R = 0 -> risk 0.15 * 1^2; full-force effort 0.01 * 1^2; contact 1.0
    assert info["risk_penalty"] == pytest.approx(0.15, abs=1e-6)
    assert reward == pytest.approx(-0.01 - 0.15 - 1.0, abs=1e-3)


def test_catheter_release_is_uniform_over_the_disk(nav_env: CardioNavEnv) -> None:
    """Catches: release radius drawn uniformly in rho instead of sqrt(u) (not area-uniform)."""
    jitter = 0.6
    seg = nav_env.digital_env.segments[nav_env.digital_env.inlet_segment_id()]
    idx = min(4, (len(seg.centerline) - 1) // 2)  # default release vertex
    u = []
    for s in range(400):
        _, info = nav_env.reset(seed=s, options={"release_radial_jitter": jitter})
        rho = float(np.linalg.norm(info["pos"] - seg.centerline[idx])) / seg.local_radii[idx]
        u.append((rho / jitter) ** 2)
    # Area-uniform on a disk: (rho / jitter)^2 ~ U(0, 1), mean 1/2, s.d. of the mean 0.289 / 20 = 0.0144.
    # Uniform rho would give mean 1/3.
    assert max(u) <= 1.0 + 1e-9
    assert float(np.mean(u)) == pytest.approx(0.5, abs=0.06)


def test_flow_ratio_observation_is_not_clipped_to_unit(nav_env: CardioNavEnv) -> None:
    """Catches: observation clipped to [-1, 1] instead of [-10, 10]."""
    obs, info = nav_env.reset(seed=0)
    sensed = info["sensed"]
    # Resting LMCA flow ~0.25 m/s vs 0.76 mm/s self-speed: log10 ratio ~2.5, well above 1
    expected = math.log10(float(np.linalg.norm(sensed.v_flow)) / nav_env.simulator.max_self_speed)
    assert expected > 1.5
    assert float(obs[9]) == pytest.approx(expected, rel=1e-5)


# ----------------------------------------------------------------------------- planners and RL
def test_passive_drift_planner_never_actuates(nav_env: CardioNavEnv) -> None:
    """Catches: passive planner returning a non-zero force."""
    planner = PassiveDriftPlanner()
    obs, info = nav_env.reset(seed=0)
    planner.reset(nav_env, nav_env.target_tip)
    for _ in range(5):
        u = planner.act(obs, info)
        assert u.shape == (3,)
        assert not np.any(u)
        obs, _, _, _, info = nav_env.step(u)


def test_residual_wrapper_adds_the_scaled_residual() -> None:
    """Catches: residual subtracted from the Graph-Guided base action."""
    from cardio_env.graph_rl import ResidualGraphEnvWrapper
    from cardio_env.planners import GraphGuidedPlanner

    shift = DistributionShiftConfig(flow_scale=0.02)
    tip = CardioNavEnv.DISTAL_TARGETS[0]
    ref = CardioNavEnv(load_trimesh=False)
    wrapped = ResidualGraphEnvWrapper(CardioNavEnv(load_trimesh=False), alpha=0.5)
    obs, info = ref.reset(seed=100, options={"target_tip": tip, "shift_cfg": shift})
    wrapped.reset(seed=100, options={"target_tip": tip, "shift_cfg": shift})
    base = GraphGuidedPlanner()
    base.reset(ref, tip)
    delta = np.array([0.4, -0.6, 0.2])
    for _ in range(3):
        u = np.asarray(base.act(obs, info), dtype=np.float64) + 0.5 * delta
        norm = float(np.linalg.norm(u))
        u_exec = u / norm if norm > 1.0 else u  # unit-ball projection by hand
        obs, _, _, _, info = ref.step(u_exec.astype(np.float32))
        _, _, _, _, w_info = wrapped.step(delta.astype(np.float32))
        np.testing.assert_allclose(w_info["pos"], info["pos"], rtol=0.0, atol=1e-12)


# ----------------------------------------------------------------------------- importer
def _load_importer():
    spec = importlib.util.spec_from_file_location(
        "import_vmr_cohort", Path(__file__).resolve().parent.parent / "scripts" / "import_vmr_cohort.py"
    )
    assert spec is not None and spec.loader is not None
    mod = sys.modules.get(spec.name)
    if mod is None:
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod  # dataclasses resolve their module via sys.modules
        spec.loader.exec_module(mod)
    return mod


def test_hairpin_with_one_long_gap_is_kept() -> None:
    """Catches: spike filter requiring only one long gap (or) instead of both (and)."""
    importer = _load_importer()
    mm = 1e-3
    # Gaps 1, 1, 1, 6, 4.5, 1, 1, 1 mm (median 1 mm). Contour 4 jumps out 6 mm and back 4.5 mm,
    # landing 1.5 mm from contour 3 (< 0.5 * 4.5): a hairpin, but only one gap exceeds 5 x median.
    pts = np.array(
        [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [3, 6, 0], [3, 1.5, 0], [4, 1.5, 0], [5, 1.5, 0], [6, 1.5, 0]],
        dtype=float,
    ) * mm
    rads = np.arange(len(pts), dtype=float)
    out_p, out_r = importer._drop_spike_contours(pts, rads)
    assert np.array_equal(out_p, pts)
    assert np.array_equal(out_r, rads)
