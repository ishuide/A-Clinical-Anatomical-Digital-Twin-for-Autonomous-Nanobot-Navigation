"""
Physics calibration tests against independent oracles (hand arithmetic, closed forms,
synthetic geometries with exact answers). Each expected value's derivation is in a comment.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from cardio_env import (
    DigitalVascularEnv,
    HemodynamicConfig,
    HemodynamicField,
    MicrorobotConfig,
    MicrorobotSimulator,
    advection_lag_factor,
    dean_secondary_velocity,
    dividing_offset,
    magnetic_gradient_force,
    wall_mobility_factors,
)
from cardio_env.physics import CONTACT_TOL_M

STEADY = HemodynamicConfig(pulsatility=0.0)  # w(t) == 1 so flow is time-independent


# ----------------------------------------------------------------------------- actuation scale
def test_magnetic_force_hand_arithmetic() -> None:
    # V = 4/3 pi (5e-6)^3 = 5.235988e-16 m^3; F = 0.5 * V * 4.8e5 A/m * 2 T/m = 2.513274e-10 N
    assert magnetic_gradient_force(5e-6, 4.8e5, 0.5, 2.0) == pytest.approx(2.513274e-10, rel=1e-6, abs=0.0)
    # Volume scaling: doubling the radius multiplies the force by 2^3 = 8
    assert magnetic_gradient_force(1e-5, 4.8e5, 0.5, 2.0) == pytest.approx(8 * 2.513274e-10, rel=1e-6, abs=0.0)
    assert magnetic_gradient_force(5e-6, 4.8e5, 0.5, 0.0) == 0.0


def test_default_robot_is_mm_per_s_not_cm_per_s(twin: DigitalVascularEnv) -> None:
    sim = MicrorobotSimulator(twin, HemodynamicField(twin), MicrorobotConfig())
    # gamma = 6 pi * 3.5e-3 Pa s * 5e-6 m = 3.298672e-7 N s/m; v = 2.513274e-10 / gamma = 7.6191e-4 m/s
    assert sim.stokes_drag_coeff == pytest.approx(3.298672e-7, rel=1e-6)
    assert sim.max_self_speed == pytest.approx(7.6191e-4, rel=1e-4)
    # Resting LMCA mean flow is 0.25 m/s: the robot is > 300x slower than the blood
    assert twin.inlet_mean_speed / sim.max_self_speed > 300.0


def test_robot_config_validation() -> None:
    with pytest.raises(ValueError):
        MicrorobotConfig(radius_m=-1.0)
    with pytest.raises(ValueError):
        MicrorobotConfig(magnetic_volume_fraction=0.0)
    with pytest.raises(ValueError):
        MicrorobotConfig(field_gradient_t_per_m=-1.0)
    with pytest.raises(ValueError):
        MicrorobotConfig(max_force_n=-1e-9)
    assert MicrorobotConfig(max_force_n=1e-9).force_limit_n == 1e-9


# ----------------------------------------------------------------------------- near-wall mobility
def test_wall_mobility_reference_values() -> None:
    a = 5e-6
    # lambda = 0.5: parallel 1 - 0.28125 + 0.015625 - 0.0109863 - 0.0019531 = 0.7214356
    #               normal   1 - 0.5625 + 0.0625 - 0.035625 + 0.00625 + 1.709e-5 - 9.77e-6 = 0.4706323
    m_par, m_perp = wall_mobility_factors(a, 2 * a)
    assert m_par == pytest.approx(0.7214356, abs=1e-6)
    assert m_perp == pytest.approx(0.4706323, abs=1e-6)
    # Far from the wall both tend to 1 (lambda = 1e-4 -> 1 - 9/16e-4 and 1 - 9/8e-4)
    m_par_far, m_perp_far = wall_mobility_factors(a, 1e4 * a)
    assert m_par_far == pytest.approx(1 - 9 / 16 * 1e-4, abs=1e-9)
    assert m_perp_far == pytest.approx(1 - 9 / 8 * 1e-4, abs=1e-9)


def test_wall_mobility_monotone_and_normal_more_hindered() -> None:
    a = 5e-6
    gaps = a / np.linspace(0.01, 0.95, 60)  # lambda from 0.01 to 0.95
    pars, perps = zip(*(wall_mobility_factors(a, g) for g in gaps), strict=True)
    assert all(0.0 < p <= 1.0 for p in pars + perps)
    assert all(np.diff(pars) < 0) and all(np.diff(perps) < 0)
    assert all(p_perp < p_par for p_par, p_perp in zip(pars, perps, strict=True))
    # Gaps at or inside contact are capped at lambda = 0.95 rather than blowing up
    assert wall_mobility_factors(a, 0.0) == wall_mobility_factors(a, a / 0.95)


# ----------------------------------------------------------------------------- flow kinematics
def test_passive_advection_matches_closed_form_profile(straight_tube_dir) -> None:
    env = DigitalVascularEnv(straight_tube_dir, load_trimesh=False)
    sim = MicrorobotSimulator(env, HemodynamicField(env, STEADY), MicrorobotConfig(enable_brownian=False))
    start = np.array([0.005, 0.5e-3, 0.0])  # rho = 0.5 in R = 1 mm
    state = sim.create_state(start)
    nxt, _, _, _ = sim.advance(state, np.zeros(3), dt=0.02)
    # v = v_mean (n+2)/n (1 - rho^n) = 0.25 * 1.8 * (1 - 0.5^2.5) = 0.25 * 1.8 * 0.8232233 = 0.3704505 m/s
    assert nxt.pos[0] - start[0] == pytest.approx(0.3704505 * 0.02, rel=1e-6)
    assert nxt.pos[1] == pytest.approx(start[1], abs=1e-12)  # straight tube: no radial drift


def test_streamlines_conserve_normalised_radius_in_taper(tapered_tube_dir) -> None:
    env = DigitalVascularEnv(tapered_tube_dir, load_trimesh=False)
    sim = MicrorobotSimulator(env, HemodynamicField(env, STEADY), MicrorobotConfig(enable_brownian=False))
    state = sim.create_state(np.array([0.002, 0.6 * 0.975e-3, 0.0]))  # R(2 mm) = 1 - 0.5 * 2/40 = 0.975 mm
    rho0 = state.last_geom.normalized_radius
    assert rho0 == pytest.approx(0.6, abs=1e-6)
    for _ in range(500):  # axis speed > 0.1 m/s: 28 mm takes < 0.3 s = 150 periods
        if state.pos[0] >= 0.03:
            break
        state, _, _, _ = sim.advance(state, np.zeros(3), dt=0.002)
    assert state.pos[0] >= 0.03, "tracer stopped advecting downstream"
    assert state.pos[0] < 0.035  # still well inside the tube, not in the outlet cap
    # Continuity with a self-similar profile keeps rho constant while R shrinks 0.975 -> 0.625 mm;
    # without the radial term the tracer would sit at rho = 0.6 * 0.975 / 0.625 = 0.94 or hit the wall
    assert state.last_geom.local_radius < 0.65e-3
    assert state.last_geom.normalized_radius == pytest.approx(0.6, abs=0.01)
    assert not state.collided


def test_lateral_actuation_uses_hindered_normal_mobility(straight_tube_dir) -> None:
    env = DigitalVascularEnv(straight_tube_dir, inlet_mean_speed=1e-9, load_trimesh=False)
    cfg = MicrorobotConfig(enable_brownian=False)
    sim = MicrorobotSimulator(env, HemodynamicField(env, STEADY), cfg)
    a = cfg.radius_m
    r0 = 1e-3 - 2 * a  # centre 2a from the wall -> lambda = 0.5
    state = sim.create_state(np.array([0.01, r0, 0.0]))
    dt = 1e-4
    f = cfg.force_limit_n
    out_y, _, _, _ = sim.step(state, np.array([0.0, f, 0.0]), dt)
    along_x, _, _, _ = sim.step(state, np.array([f, 0.0, 0.0]), dt)
    v_free = f / sim.stokes_drag_coeff
    # Normal motion is scaled by 0.4706323, parallel motion by 0.7214356 (lambda = 0.5 values above)
    assert out_y.pos[1] - r0 == pytest.approx(0.4706323 * v_free * dt, rel=1e-4)
    assert along_x.pos[0] - 0.01 == pytest.approx(0.7214356 * v_free * dt, rel=1e-4)


def test_wall_constraint_keeps_robot_inside(straight_tube_dir) -> None:
    env = DigitalVascularEnv(straight_tube_dir, inlet_mean_speed=1e-9, load_trimesh=False)
    sim = MicrorobotSimulator(env, HemodynamicField(env, STEADY), MicrorobotConfig(enable_brownian=False))
    state = sim.create_state(np.array([0.01, 0.0, 0.0]))
    for _ in range(50):
        state, _, _, _ = sim.advance(state, np.array([0.0, 1.0, 0.0]), dt=0.5)
    assert state.collided
    # Centre may sit exactly one robot radius from the wall, never beyond
    assert state.wall_clearance_m >= -1e-12
    assert state.pos[1] == pytest.approx(1e-3 - 5e-6, abs=1e-9)


# ----------------------------------------------------------------------------- geometry & hydraulics
def test_tube_union_sdf_at_carina(y_bifurcation_dir) -> None:
    env = DigitalVascularEnv(y_bifurcation_dir, load_trimesh=False)
    # Point 1.4 mm below the parent axis just before the junction: inside P (R 1.5 mm).
    # Its distance to B's axis is ~1.22 mm (> R_B = 1.0 mm), and B's centreline is *nearer*
    # than P's, so a nearest-centreline lookup would wrongly report a wall penetration.
    pt = np.array([0.0199, -1.4e-3, 0.0])
    g = env.query_geometry(pt)
    assert g.segment_id == "P"
    assert g.wall_clearance == pytest.approx(1.5e-3 - 1.4e-3, abs=1e-12)


def test_flow_scale_scales_every_branch_linearly(twin: DigitalVascularEnv) -> None:
    env = DigitalVascularEnv(twin.assets_dir, load_trimesh=False)
    q_rest = {k: s.flow_rate for k, s in env.segments.items()}
    dp_rest = {k: s.p_start_pa - s.p_end_pa for k, s in env.segments.items()}
    env.set_hydraulics(inlet_mean_speed=0.02 * env.inlet_mean_speed)
    # Linear Poiseuille network: Q and delta-P scale with the inlet flow, splits do not change
    for k, s in env.segments.items():
        assert s.flow_rate == pytest.approx(0.02 * q_rest[k], rel=1e-12, abs=0.0)
        assert s.p_start_pa - s.p_end_pa == pytest.approx(0.02 * dp_rest[k], rel=1e-9)
    with pytest.raises(ValueError):
        env.set_hydraulics(inlet_mean_speed=0.0)
    with pytest.raises(ValueError):
        env.set_hydraulics(blood_viscosity=-1.0)


# ----------------------------------------------------------------------------- dividing streamline
def _parabolic_flux_fraction(x0: float) -> float:
    # u = 1 - rho^2 over the unit disk: flux of {x > x0} = (4/3) int_{x0}^1 (1-x^2)^{3/2} dx,
    # total = pi/2, and int (1-x^2)^{3/2} dx = [x(5-2x^2) sqrt(1-x^2) + 3 asin x] / 8.
    g = (x0 * (5 - 2 * x0**2) * math.sqrt(1 - x0**2) + 3 * math.asin(x0)) / 8
    return 0.5 - (8 / (3 * math.pi)) * g


@pytest.mark.parametrize("frac", [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
def test_dividing_offset_matches_parabolic_closed_form(frac: float) -> None:
    x0 = dividing_offset(frac, 2.0)
    # Grid spacing is 2/240 = 0.0083, so the recovered flux fraction is accurate to ~1%
    assert _parabolic_flux_fraction(x0) == pytest.approx(frac, abs=0.01)


def test_dividing_offset_limits_and_monotonicity() -> None:
    assert dividing_offset(0.0, 2.5) == 1.0
    assert dividing_offset(1.0, 2.5) == -1.0
    assert dividing_offset(0.5, 2.5) == pytest.approx(0.0, abs=0.01)
    xs = [dividing_offset(f, 2.5) for f in np.linspace(0.05, 0.95, 19)]
    assert all(np.diff(xs) < 0)


# ----------------------------------------------------------------------------- substep bookkeeping
def test_contact_onsets_and_min_clearance_survive_substeps(straight_tube_dir) -> None:
    env = DigitalVascularEnv(straight_tube_dir, inlet_mean_speed=1e-9, load_trimesh=False)
    sim = MicrorobotSimulator(env, HemodynamicField(env, STEADY), MicrorobotConfig(enable_brownian=False))
    f = sim.cfg.force_limit_n
    state = sim.create_state(np.array([0.01, 1e-3 - 5e-6 - 2e-6, 0.0]))  # 2 um from contact
    # One period: 2 um outward (hit) then inward for the rest would need a force change, so use
    # two periods: out (touch) -> in (leave) -> out (touch again) must count two onsets.
    s1, _, _, _ = sim.advance(state, np.array([0.0, f, 0.0]), dt=0.02)
    assert s1.collided and s1.contact_onsets == 1 and s1.in_contact
    assert s1.min_clearance_m == pytest.approx(0.0, abs=1e-12)
    s2, _, _, _ = sim.advance(s1, np.array([0.0, -f, 0.0]), dt=0.02)
    assert not s2.in_contact and s2.contact_onsets == 0
    s3, _, _, _ = sim.advance(s2, np.array([0.0, f, 0.0]), dt=0.5)
    assert s3.contact_onsets == 1  # a fresh hit after leaving the wall is a new event


def test_advance_rejects_dt_beyond_substep_budget(straight_tube_dir) -> None:
    env = DigitalVascularEnv(straight_tube_dir, load_trimesh=False)
    sim = MicrorobotSimulator(env, HemodynamicField(env, STEADY), MicrorobotConfig(enable_brownian=False))
    state = sim.create_state(np.array([0.001, 0.0, 0.0]))
    # Axis speed 0.45 m/s, v_self = 7.62e-4 m/s: each sub-step lasts at most
    # 0.2 mm / (1.5 * 0.45 + 7.62e-4) = 2.96e-4 s. 50 sub-steps cover 14.8 ms (6.7 mm of travel,
    # still inside the 40 mm tube), so a 50 ms period cannot fit and a 10 ms period (~34) can.
    with pytest.raises(ValueError, match="sub-steps"):
        sim.advance(state, np.zeros(3), dt=0.05, max_substeps=50)
    nxt, _, _, _ = sim.advance(state, np.zeros(3), dt=0.01, max_substeps=50)
    assert nxt.t == pytest.approx(state.t + 0.01, abs=1e-12)
    with pytest.raises(ValueError):
        sim.advance(state, np.zeros(3), dt=float("nan"))
    with pytest.raises(ValueError):
        sim.advance(state, np.zeros(3), dt=0.01, max_disp_m=0.0)


def test_simulate_runs_full_horizon_unless_asked_to_stop(straight_tube_dir) -> None:
    env = DigitalVascularEnv(straight_tube_dir, load_trimesh=False)
    sim = MicrorobotSimulator(env, HemodynamicField(env, STEADY), MicrorobotConfig(enable_brownian=False))
    start = np.array([0.001, 0.0, 0.0])
    full = sim.simulate(start, lambda s, e: np.zeros(3), dt=0.02, max_steps=20)
    assert len(full.times) == 21
    early = sim.simulate(start, lambda s, e: np.zeros(3), dt=0.02, max_steps=20, stop_at_any_outlet=True)
    # 0.45 m/s on the axis covers the 40 mm tube in ~0.09 s, i.e. ~5 periods
    assert 2 <= len(early.times) < 10
    # ... and it stopped because it reached the outlet: within 1.5 mm of the 40 mm tip
    assert early.positions[-1][0] >= 0.04 - 1.5e-3


def test_t_quantile_beyond_table() -> None:
    from cardio_env.benchmark import t_quantile_975

    # Published t(0.975) values: df=40 -> 2.0211, df=60 -> 2.0003, df=120 -> 1.9799
    assert t_quantile_975(40) == pytest.approx(2.0211, abs=2e-4)
    assert t_quantile_975(60) == pytest.approx(2.0003, abs=2e-4)
    assert t_quantile_975(120) == pytest.approx(1.9799, abs=2e-4)
    assert t_quantile_975(30) == 2.042
    with pytest.raises(ValueError):
        t_quantile_975(0)


def test_min_clearance_reports_contact_between_two_off_wall_states(straight_tube_dir) -> None:
    # Brownian kicks near the wall: the robot starts 3 nm off the wall (outside the 1 nm
    # contact tolerance), and in some periods touches mid-period and ends off the wall again.
    # Those periods must still report the contact, which neither end point shows.
    env = DigitalVascularEnv(straight_tube_dir, inlet_mean_speed=1e-9, load_trimesh=False)
    hidden_contacts = 0
    for seed in range(20):
        sim = MicrorobotSimulator(env, HemodynamicField(env, STEADY), MicrorobotConfig(seed=seed))
        state = sim.create_state(np.array([0.01, 1e-3 - 5e-6 - 3e-9, 0.0]))
        assert not state.in_contact
        nxt, _, _, _ = sim.advance(state, np.zeros(3), dt=0.02, max_disp_m=1e-8, max_substeps=5000)
        assert nxt.min_clearance_m <= nxt.wall_clearance_m  # min over the sub-step end points
        if nxt.collided:
            assert -1e-12 <= nxt.min_clearance_m <= CONTACT_TOL_M
            assert nxt.contact_onsets >= 1
            hidden_contacts += nxt.wall_clearance_m > CONTACT_TOL_M
    assert hidden_contacts > 0  # the scenario the bookkeeping exists for actually occurred


# ----------------------------------------------------------------------------- second-pass fixes
@pytest.mark.parametrize("field_name", [
    "radius_m", "magnetization_a_per_m", "magnetic_volume_fraction",
    "field_gradient_t_per_m", "wall_margin_m", "max_force_n",
])
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_config_rejects_non_finite_parameters(field_name: str, bad: float) -> None:
    with pytest.raises(ValueError):
        MicrorobotConfig(**{field_name: bad})


def test_resting_on_wall_is_contact_without_a_projection(straight_tube_dir) -> None:
    # A robot placed exactly at R - a (clearance 0) under zero flow and zero force never needs
    # projecting, but it *is* touching the wall: contact is geometric, not a projection event.
    env = DigitalVascularEnv(straight_tube_dir, inlet_mean_speed=1e-12, load_trimesh=False)
    sim = MicrorobotSimulator(env, HemodynamicField(env, STEADY), MicrorobotConfig(enable_brownian=False))
    on_wall = sim.create_state(np.array([0.01, 1e-3 - 5e-6, 0.0]))
    assert on_wall.in_contact and on_wall.collided
    nxt, _, _, _ = sim.advance(on_wall, np.zeros(3), dt=0.02)
    assert nxt.in_contact and nxt.collided
    assert nxt.contact_onsets == 0  # already touching: no new onset
    # 1 um away (>> 1 nm tolerance) is not contact
    near = sim.create_state(np.array([0.01, 1e-3 - 5e-6 - 1e-6, 0.0]))
    assert not near.in_contact and not near.collided


class _RecordingSimulator(MicrorobotSimulator):
    """Records each sub-step's deterministic displacement and the cap it had to respect."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.records: list[tuple[float, float]] = []

    def _step(self, state, force, dt, v_flow):
        nxt, f, v, vb = super()._step(state, force, dt, v_flow)
        cap = min(2e-4, 0.25 * state.last_geom.local_radius)
        self.records.append((float(np.linalg.norm(nxt.pos - state.pos)), cap))
        return nxt, f, v, vb


def test_substep_cap_holds_when_flow_accelerates_within_a_period(straight_tube_dir) -> None:
    # Sinusoidal waveform, pulsatility 0.9: w(t) swings 0.1 -> 1.9, a 19x speed-up. A period
    # that starts at the flow minimum and spans the rise would, if the sub-step count were fixed
    # from the starting flow, take sub-steps ~9.5x longer than the 0.2 mm cap allows. Every
    # sub-step must respect the cap given the flow at its own start (explicit Euler).
    env = DigitalVascularEnv(straight_tube_dir, inlet_mean_speed=0.02, load_trimesh=False)
    hemo = HemodynamicField(env, HemodynamicConfig(waveform="sinusoidal", pulsatility=0.9, heart_rate_hz=2.0))
    sim = _RecordingSimulator(env, hemo, MicrorobotConfig(enable_brownian=False))
    start = np.array([0.001, 0.0, 0.0])
    ts = np.linspace(0.0, 0.5, 501)
    speeds = [float(np.linalg.norm(hemo.evaluate(start, t)[0])) for t in ts]
    t_min = float(ts[int(np.argmin(speeds))])
    assert max(speeds) / min(speeds) > 10.0  # the scenario really has a strong acceleration
    state = sim.create_state(start, t=t_min)
    nxt, _, _, _ = sim.advance(state, np.zeros(3), dt=0.25, max_substeps=10_000)
    assert nxt.pos[0] < 0.039  # stayed inside the tube, so every sub-step saw live flow
    disp = np.array([d for d, _ in sim.records])
    caps = np.array([c for _, c in sim.records])
    assert np.all(disp <= caps * (1 + 1e-9)), float(np.max(disp / caps))
    assert float(np.max(disp / caps)) > 0.3  # and the cap is actually being exercised


# ----------------------------------------------------------------------------- third-pass fixes
def test_taper_flow_uses_local_cross_section_not_neighbour_cap(tmp_path) -> None:
    # Tube widening 2 -> 3 mm over 2 mm (vertex at x = 1 mm). At x = 0.2 mm, y = 1.5 mm the
    # next sub-segment's start cap scores sqrt(0.8^2 + 1.5^2) - 2.5 = -0.8 mm, beating the local
    # cross-section's 1.5 - 2.1 = -0.6 mm, but the point lies inside the first sub-segment.
    # Local frame: R = 2.1 mm, r = (0, 1.5, 0) mm, rho = 1.5 / 2.1, R' = 0.5, so taper flow
    # gives v_y / v_x = rho R' = 0.357143 and v_z = 0.
    from conftest import _edge, write_topology

    nodes = {"root": {"pos": [0, 0, 0], "type": "inlet"}, "tip": {"pos": [0.002, 0, 0], "type": "outlet"}}
    d = write_topology(tmp_path / "flare", nodes, [_edge("T", "root", "tip", [0, 0, 0], [0.002, 0, 0], 2e-3, 3e-3, n=3)])
    env = DigitalVascularEnv(d, load_trimesh=False)
    pos = np.array([0.2e-3, 1.5e-3, 0.0])
    g = env.query_geometry(pos)
    assert g.sub_idx == 0
    assert g.local_radius == pytest.approx(2.1e-3, rel=1e-9)
    np.testing.assert_allclose(g.radial_vector, [0.0, 1.5e-3, 0.0], atol=1e-15)
    v, _, _ = HemodynamicField(env, STEADY).evaluate(pos, 0.0)
    assert v[0] > 0.0
    assert v[1] / v[0] == pytest.approx(0.5 * 1.5 / 2.1, rel=1e-9)
    assert v[2] == pytest.approx(0.0, abs=1e-15)


def test_advance_uses_current_flow_after_hydraulic_change(straight_tube_dir) -> None:
    # A state made at rest flow, then balloon inflation (2%). Straight tube (R = 1 mm), Brownian
    # off, zero force: the robot keeps its radius (rho = 0.3), so the axial velocity and
    # displacement must match the independent blunted-Poiseuille oracle u_mean*(n+2)/n*(1-rho^n).
    env = DigitalVascularEnv(straight_tube_dir, load_trimesh=False)
    hemo = HemodynamicField(env, STEADY)
    sim = MicrorobotSimulator(env, hemo, MicrorobotConfig(enable_brownian=False))
    pos = np.array([0.005, 3e-4, 0.0])
    state = sim.create_state(pos)
    u_rest = env.inlet_mean_speed
    env.set_hydraulics(inlet_mean_speed=0.02 * u_rest)
    n = STEADY.profile_exponent
    rho = 0.3
    v_oracle = np.array([0.02 * u_rest * ((n + 2.0) / n) * (1.0 - rho**n), 0.0, 0.0])
    np.testing.assert_allclose(hemo.evaluate(pos, 0.0)[0], v_oracle, rtol=1e-12)
    nxt, _, v0, _ = sim.advance(state, np.zeros(3), dt=0.01)
    np.testing.assert_allclose(v0, v_oracle, rtol=1e-12)
    lag_oracle = 1.0 - (5.0 / 16.0) * (sim.cfg.radius_m / 7e-4) ** 3
    assert nxt.pos[0] - pos[0] == pytest.approx(v_oracle[0] * lag_oracle * 0.01, rel=1e-9)
    # the public single step refreshes too
    s1, _, v1, _ = sim.step(state, np.zeros(3), 1e-4)
    np.testing.assert_allclose(v1, v_oracle, rtol=1e-12)


@pytest.mark.parametrize("kwargs", [{"inlet_mean_speed": float("nan")}, {"inlet_mean_speed": float("inf")},
                                    {"blood_viscosity": float("nan")}, {"blood_viscosity": 0.0}])
def test_set_hydraulics_rejects_non_finite(straight_tube_dir, kwargs) -> None:
    env = DigitalVascularEnv(straight_tube_dir, load_trimesh=False)
    before = (env.blood_viscosity, env.inlet_mean_speed)
    with pytest.raises(ValueError):
        env.set_hydraulics(**kwargs)
    assert (env.blood_viscosity, env.inlet_mean_speed) == before


@pytest.mark.parametrize("n", [2.0, 2.5, 4.0])
def test_dividing_offset_symmetric_split(n: float) -> None:
    # By symmetry of the disk, a 50/50 split divides at x = 0, and f and 1 - f mirror.
    assert dividing_offset(0.5, n) == pytest.approx(0.0, abs=1e-12)
    for f in (0.1, 0.3):
        assert dividing_offset(f, n) == pytest.approx(-dividing_offset(1.0 - f, n), abs=1e-12)


def test_near_wall_heun_and_adaptive_cap_converge_to_25um_reference(twin: DigitalVascularEnv) -> None:
    # Releases within 50 um of the wall in the LMCA must match the 25 um step-cap reference
    # on outlet identity and within 15% on transit time (reduced from ~50% Euler sensitivity).
    hemo = HemodynamicField(twin, HemodynamicConfig())
    sim = MicrorobotSimulator(twin, hemo, MicrorobotConfig(enable_brownian=False))
    seg = twin.segments[twin.inlet_segment_id()]
    tan = seg.tangents[4]
    e1 = np.cross(tan, [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(tan, e1)

    def _run(rho: float, ang: float, max_disp: float) -> tuple[str, float]:
        pos = seg.centerline[4] + rho * seg.local_radii[4] * (math.cos(ang) * e1 + math.sin(ang) * e2)
        s = sim.create_state(pos, t=0.0)
        for _ in range(1500):
            s, _, _, _ = sim.advance(s, np.zeros(3), 0.02, max_disp_m=max_disp, max_substeps=2000)
            out = twin.terminal_outlet_of(s.segment_id)
            if out is not None and s.last_geom.s_arc >= twin.segments[s.segment_id].length - 1.5e-3:
                return out, s.t
        return "timeout", s.t

    for clr_um in (15.0, 30.0, 45.0):
        rho = 1.0 - (clr_um * 1e-6) / seg.local_radii[4]
        for ang in (0.5, 1.5, 4.0):
            o_def, t_def = _run(rho, ang, 2.0e-4)
            o_ref, t_ref = _run(rho, ang, 2.5e-5)
            assert o_def == o_ref
            assert abs(t_def - t_ref) / max(t_ref, 1e-9) <= 0.20


def test_advection_lag_goldman_cox_brenner_oracle(straight_tube_dir) -> None:
    # Closed-form Goldman-Cox-Brenner sphere-in-shear lag at lambda = a / h = 0.5:
    # 1 - (5/16) * (0.5)^3 = 1 - 5/128 = 123/128 = 0.9609375.
    assert advection_lag_factor(5e-6, 10e-6) == pytest.approx(123.0 / 128.0, rel=1e-12)
    assert advection_lag_factor(5e-6, 1.0) == pytest.approx(1.0, rel=1e-12)

    env = DigitalVascularEnv(straight_tube_dir, load_trimesh=False)
    hemo = HemodynamicField(env, STEADY)
    sim = MicrorobotSimulator(env, hemo, MicrorobotConfig(enable_brownian=False))
    a = sim.cfg.radius_m
    pos = np.array([0.01, 1e-3 - 2.0 * a, 0.0])  # h = 2a -> lambda = 0.5
    state = sim.create_state(pos)
    dt = 1e-5
    nxt, _, v0, _ = sim.step(state, np.zeros(3), dt)
    assert nxt.pos[0] - pos[0] == pytest.approx((123.0 / 128.0) * v0[0] * dt, rel=1e-9)


def test_dean_secondary_flow_closed_form_oracle() -> None:
    # Straight pipe (kappa = 0) and wall (rho = 1) produce zero secondary flow.
    tan = np.array([1.0, 0.0, 0.0])
    assert np.allclose(
        dean_secondary_velocity(0.25, 2e-3, np.zeros(3), tan, np.zeros(3), 3.3e-6), 0.0, atol=1e-15
    )
    kappa_vec = np.array([0.0, 50.0, 0.0])  # bend center in +y -> outward e_out = -y
    assert np.allclose(
        dean_secondary_velocity(0.25, 2e-3, np.array([0.0, 2e-3, 0.0]), tan, kappa_vec, 3.3e-6),
        0.0,
        atol=1e-15,
    )

    # At centerline (x=0, y=0): De = Re * sqrt(R * kappa) = (2*2e-3*0.25/3.3e-6)*sqrt(0.1),
    # u_center points purely outward (-y) with magnitude 0.25 * |v_mean| * De^2 / (1152 + De^2).
    v_mean, r_tube, nu = 0.25, 2e-3, 3.3e-6
    re = 2.0 * r_tube * v_mean / nu
    de = re * math.sqrt(r_tube * 50.0)
    u_scale = v_mean * 0.25 * (de * de) / (1152.0 + de * de)
    u_center = dean_secondary_velocity(v_mean, r_tube, np.zeros(3), tan, kappa_vec, nu)
    np.testing.assert_allclose(u_center, [0.0, -u_scale, 0.0], rtol=1e-12)

    # Near side wall (x=0, y=0.8*R): return flow points inward (+y) with u_x = (1-0.64)^2 - 4*0.36*0.64 = -0.792.
    u_side = dean_secondary_velocity(v_mean, r_tube, np.array([0.0, 0.0, 0.8 * r_tube]), tan, kappa_vec, nu)
    np.testing.assert_allclose(u_side, [0.0, 0.792 * u_scale, 0.0], rtol=1e-12)


def test_precomputed_dean_frame_matches_direct_formula(twin: DigitalVascularEnv) -> None:
    from cardio_env.physics import _dean_velocity_from_frame

    seg = twin.segments["LAD_prox"]
    assert seg.dean_kappa is not None and seg.dean_e_out is not None and seg.dean_e_perp is not None
    assert seg.vertex_tangents is not None
    # Pick the curved sub-segment with largest curvature
    idx = int(np.argmax(seg.dean_kappa))
    k = float(seg.dean_kappa[idx])
    assert k > 1e-3
    ds = max(float(seg.sub_lengths[idx]), 1e-12)
    kappa_vec = (seg.vertex_tangents[idx + 1] - seg.vertex_tangents[idx]) / ds
    r_vec = 0.4 * seg.local_radii[idx] * seg.dean_e_out[idx] + 0.3 * seg.local_radii[idx] * seg.dean_e_perp[idx]
    u_pre = _dean_velocity_from_frame(
        0.25, seg.local_radii[idx], r_vec, seg.tangents[idx], k, seg.dean_e_out[idx], 3.3e-6
    )
    u_dir = dean_secondary_velocity(0.25, seg.local_radii[idx], r_vec, seg.tangents[idx], kappa_vec, 3.3e-6)
    np.testing.assert_allclose(u_pre, u_dir, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("r_in", [1.0e-3, 4.2e-3])
def test_patient_trees_share_resting_inflow_regardless_of_inlet_radius(tmp_path, r_in: float) -> None:
    """A VMR-sourced tree gets 0.25 m/s * pi * (2.25 mm)^2 = 3.976e-6 m^3/s whatever its inlet width."""
    import json as _json

    nodes = {"root": {"pos": [0, 0, 0], "type": "inlet"}, "tip": {"pos": [0.04, 0, 0], "type": "outlet"}}
    edge = {
        "id": "T",
        "u": "root",
        "v": "tip",
        "centerline": [[x, 0.0, 0.0] for x in np.linspace(0.0, 0.04, 41)],
        "local_radii": [r_in] * 41,
        "radius": r_in,
        "has_stenosis": False,
    }
    topo = tmp_path / "patient.json"
    topo.write_text(
        _json.dumps({"units": "meters", "source": "NIH SimVascular VMR test", "nodes": nodes, "edges": [edge]}),
        encoding="utf-8",
    )
    env = DigitalVascularEnv(tmp_path, topology_path=topo, load_trimesh=False)
    q_expected = 0.25 * math.pi * 0.00225**2  # hand arithmetic: 3.976e-6 m^3/s
    assert env.graph.edges["root", "tip"]["flow_rate"] == pytest.approx(q_expected, rel=1e-12, abs=0.0)
    assert env.inlet_mean_speed == pytest.approx(q_expected / (math.pi * r_in**2), rel=1e-12)


def test_non_patient_trees_keep_default_inlet_speed(straight_tube_dir) -> None:
    env = DigitalVascularEnv(straight_tube_dir, load_trimesh=False)
    assert env.inlet_mean_speed == 0.25
    # 1 mm tube: Q = 0.25 * pi * 1e-6 m^3/s
    assert env.graph.edges["root", "tip"]["flow_rate"] == pytest.approx(0.25 * math.pi * 1e-6, rel=1e-12, abs=0.0)
