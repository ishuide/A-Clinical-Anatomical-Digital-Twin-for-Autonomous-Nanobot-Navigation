"""
Phase 4 tests: Gymnasium contract, episode outcomes, CBF safety filter properties, benchmark
statistics, and controlled planner comparisons. Statistical claims are asserted with
confidence intervals over many episodes, never on a single tuned seed.
"""

from __future__ import annotations

import math
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from cardio_env import (
    TUNING_SEEDS,
    CardioNavEnv,
    CBFSafetyFilter,
    DistributionShiftConfig,
    GradientOnlyPlanner,
    GraphGuidedPlanner,
    PassiveDriftPlanner,
    aggregate,
    clustered_rate_ci,
    evaluate_planners,
    mean_ci,
    paired_difference_ci,
    run_episode,
    wilson_interval,
)

ASSETS_DIR = Path(__file__).resolve().parent.parent / "exported_assets"
BALLOON = DistributionShiftConfig(flow_scale=0.02)
TEST_SEEDS = tuple(range(2000, 2004))  # disjoint from TUNING_SEEDS and EVAL_SEEDS


# ----------------------------------------------------------------------------- statistics helpers
def test_wilson_interval_reference_values() -> None:
    # 8/10, z = 1.96: centre (0.8 + 0.19208)/1.38415 = 0.71675, half 0.22657 -> [0.4902, 0.9433]
    lo, hi = wilson_interval(8, 10)
    assert lo == pytest.approx(0.4902, abs=5e-4)
    assert hi == pytest.approx(0.9433, abs=5e-4)
    assert wilson_interval(0, 10)[0] == 0.0
    assert wilson_interval(10, 10)[1] == 1.0
    assert wilson_interval(0, 0) == (0.0, 1.0)
    with pytest.raises(ValueError):
        wilson_interval(11, 10)


def test_mean_ci_reference_values() -> None:
    # [1, 2, 3]: mean 2, sd 1, t(0.975, df=2) = 4.303 -> half-width 4.303 / sqrt(3) = 2.4843
    m, lo, hi = mean_ci([1.0, 2.0, 3.0])
    assert m == 2.0
    assert lo == pytest.approx(2.0 - 2.4843, abs=1e-3)
    assert hi == pytest.approx(2.0 + 2.4843, abs=1e-3)
    m1, lo1, hi1 = mean_ci([5.0])  # one sample: mean known, spread unknown
    assert m1 == 5.0 and math.isnan(lo1) and math.isnan(hi1)
    assert all(math.isnan(x) for x in mean_ci([]))


# ----------------------------------------------------------------------------- gym contract
def test_gymnasium_check_env_and_registration() -> None:
    env = CardioNavEnv(assets_dir=ASSETS_DIR, max_steps=50)
    check_env(env, skip_render_check=True)
    made = gym.make("CardioNav-v0", max_steps=10)
    obs, _ = made.reset(seed=0)
    assert obs.shape == (CardioNavEnv.OBS_DIM,)
    made.close()


def test_vector_env_steps() -> None:
    venv = gym.vector.SyncVectorEnv([lambda: CardioNavEnv(assets_dir=ASSETS_DIR, max_steps=20) for _ in range(2)])
    obs, _ = venv.reset(seed=[1, 2])
    assert obs.shape == (2, CardioNavEnv.OBS_DIM)
    obs, rew, term, trunc, _ = venv.step(np.zeros((2, 3), dtype=np.float32))
    assert rew.shape == (2,) and np.all(np.isfinite(rew))
    venv.close()


def test_render_rgb_array_contract() -> None:
    env = CardioNavEnv(assets_dir=ASSETS_DIR, max_steps=20, render_mode="rgb_array")
    env.reset(seed=7, options={"target_tip": "om1_tip"})
    env.step(np.array([0.1, 0.0, 0.0], dtype=np.float32))
    frame = env.render()
    assert frame is not None and frame.ndim == 3 and frame.shape[2] == 3 and frame.dtype == np.uint8
    env.close()


def test_seeded_reproducibility_and_release_randomness(nav_env: CardioNavEnv) -> None:
    other = CardioNavEnv(assets_dir=ASSETS_DIR)
    o1, i1 = nav_env.reset(seed=123, options={"target_tip": "d1_tip", "shift_cfg": BALLOON})
    o2, i2 = other.reset(seed=123, options={"target_tip": "d1_tip", "shift_cfg": BALLOON})
    np.testing.assert_array_equal(o1, o2)
    action = np.array([0.2, -0.3, 0.4], dtype=np.float32)
    for _ in range(10):
        r1 = nav_env.step(action)
        r2 = other.step(action)
        np.testing.assert_array_equal(r1[0], r2[0])
        assert r1[1:4] == r2[1:4]
    # Different seeds must give different catheter release points (the main episode randomness)
    starts = {tuple(np.round(nav_env.reset(seed=s)[1]["pos"], 9)) for s in range(5)}
    assert len(starts) == 5


def test_observation_is_normalised(nav_env: CardioNavEnv) -> None:
    obs, _ = nav_env.reset(seed=3, options={"shift_cfg": BALLOON})
    for _ in range(100):
        obs, _, term, trunc, _ = nav_env.step(nav_env.action_space.sample())
        assert nav_env.observation_space.contains(obs)
        # positions and goal offsets are O(1) in units of 5 cm, the direction/clearance terms are unit-scale
        assert np.all(np.abs(obs[0:6]) < 2.0)
        assert np.all(np.abs(obs[10:16]) <= 1.0 + 1e-6)
        if term or trunc:
            break


def test_shift_cfg_applies_and_is_not_sticky(nav_env: CardioNavEnv) -> None:
    rest_q = nav_env.digital_env.segments["LMCA"].flow_rate
    nav_env.reset(seed=1, options={"shift_cfg": DistributionShiftConfig(flow_scale=0.1, viscosity_scale=1.5)})
    assert nav_env.digital_env.segments["LMCA"].flow_rate == pytest.approx(0.1 * rest_q, rel=1e-12, abs=0.0)
    assert nav_env.digital_env.blood_viscosity == pytest.approx(0.0035 * 1.5)
    nav_env.reset(seed=2)
    assert nav_env.shift_cfg == nav_env.default_shift_cfg
    assert nav_env.digital_env.segments["LMCA"].flow_rate == pytest.approx(rest_q, rel=1e-12, abs=0.0)


def test_invalid_inputs_raise(nav_env: CardioNavEnv) -> None:
    with pytest.raises(ValueError):
        DistributionShiftConfig(flow_scale=0.0)
    with pytest.raises(ValueError):
        DistributionShiftConfig(position_noise_std_m=-1.0)
    with pytest.raises(ValueError):
        nav_env.reset(seed=0, options={"target_tip": "bif_main"})  # a junction, not an outlet
    nav_env.reset(seed=0)
    with pytest.raises(ValueError):
        nav_env.step(np.array([np.nan, 0.0, 0.0]))
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError):
            DistributionShiftConfig(flow_scale=bad)
        with pytest.raises(ValueError):
            DistributionShiftConfig(position_noise_std_m=bad)
    with pytest.raises(ValueError):
        nav_env.reset(seed=0, options={"release_radial_jitter": 1.5})
    with pytest.raises(ValueError):
        nav_env.reset(seed=0, options={"release_index": 999})
    with pytest.raises(ValueError):
        nav_env.reset(seed=0, options={"release_segment": "nope"})


def test_sensed_state_does_not_alias_simulator_state(nav_env: CardioNavEnv) -> None:
    _, info = nav_env.reset(seed=0)
    true_pos = nav_env.state.pos.copy()
    sensed = info["sensed"]
    sensed.pos[:] += 1.0
    sensed.radial_vector[:] += 1.0
    np.testing.assert_array_equal(nav_env.state.pos, true_pos)
    assert not np.shares_memory(nav_env.state.last_geom.radial_vector, sensed.radial_vector)


def test_outcome_classification(nav_env: CardioNavEnv) -> None:
    # At rest flow a passive tracer is simply carried to *some* outlet within ~1 s.
    outcomes, times = [], []
    for seed in range(8):
        nav_env.reset(seed=seed, options={"target_tip": "d2_tip"})
        term = trunc = False
        while not (term or trunc):
            _, _, term, trunc, info = nav_env.step(np.zeros(3, dtype=np.float32))
        outcomes.append(info["outcome"])
        times.append(info["t"])
    # Free-stream tracers exit in well under 1 s; tracers that drift into the near-wall layer
    # can take several seconds (Brownian-off converged reference at 25 um sub-steps: up to 4 s),
    # so bound the median rather than every episode.
    assert float(np.median(times)) < 1.0
    assert set(outcomes) <= {"success", "wrong_outlet"}
    assert "wrong_outlet" in outcomes  # D2 carries ~12% of flow, so most tracers miss it

    # Inlet exit is a signed crossing of the ostium plane: on the plane is still inside,
    # 0.1 mm upstream of it (inside the inlet cap) has left the tree.
    lmca = nav_env.digital_env.segments["LMCA"]
    nav_env.state = nav_env.simulator.create_state(lmca.centerline[0])
    assert nav_env._classify(nav_env.state.last_geom) == "running"
    nav_env.state = nav_env.simulator.create_state(lmca.centerline[0] - 1e-4 * lmca.tangents[0])
    assert nav_env._classify(nav_env.state.last_geom) == "exited_inlet"


# ----------------------------------------------------------------------------- CBF filter
@pytest.fixture
def cbf(nav_env: CardioNavEnv) -> CBFSafetyFilter:
    nav_env.reset(seed=0)
    f = CBFSafetyFilter(PassiveDriftPlanner())
    f.reset(nav_env, "lad_dist_tip")
    return f


def test_cbf_projection_properties_random(cbf: CBFSafetyFilter) -> None:
    rng = np.random.default_rng(0)
    fmax = cbf._max_force
    for _ in range(3000):
        f_nom = rng.normal(0.0, 1.5 * fmax, size=3)
        r = rng.normal(0.0, 1e-3, size=3)
        r_norm = float(np.linalg.norm(r))
        b = float(rng.uniform(-1.5, 1.5)) * fmax * r_norm
        f = cbf.project_cbf_ball(f_nom, r, b)
        assert np.linalg.norm(f) <= fmax * (1 + 1e-9)
        if b >= -fmax * r_norm:  # half-space intersects the actuation ball
            assert float(np.dot(r, f)) <= b + 1e-9 * fmax * r_norm
        else:  # infeasible: maximal inward push
            np.testing.assert_allclose(f, -fmax * r / r_norm, rtol=1e-9)
        if float(np.dot(r, f_nom)) <= b and np.linalg.norm(f_nom) <= fmax:
            np.testing.assert_array_equal(f, f_nom)  # minimal intervention


def test_cbf_pushes_inward_outside_safe_set(cbf: CBFSafetyFilter, nav_env: CardioNavEnv) -> None:
    obs, info = nav_env.reset(seed=0)
    sensed = info["sensed"]
    r, b = cbf.barrier_halfspace(sensed)
    # At the release point (inside the safe set) a purely tangential command is untouched
    t = sensed.geom.tangent
    np.testing.assert_allclose(cbf.project_cbf_ball(0.5 * cbf._max_force * t, r, b), 0.5 * cbf._max_force * t)
    # Far outside the safe set the bound is negative, so any admissible force points inward
    r_out = 0.99 * sensed.local_radius * np.array([1.0, 0.0, 0.0])
    gamma, alpha = cbf._gamma, cbf._alpha
    r_safe = sensed.local_radius * (1 - cbf.cbf_margin_frac) - cbf._bot_radius
    b_out = gamma * 0.5 * alpha * (r_safe**2 - float(r_out @ r_out))
    assert b_out < 0
    f = cbf.project_cbf_ball(np.array([cbf._max_force, 0.0, 0.0]), r_out, b_out)
    assert f[0] < 0.0


class _PushOutward(PassiveDriftPlanner):
    """Nominal controller that always thrusts radially outward at full force."""

    name = "Push outward"

    def act(self, obs, info):
        r = info["sensed"].radial_vector
        return (r / np.linalg.norm(r)).astype(np.float32)


@pytest.mark.parametrize("rho", [0.80, 0.92, 0.95, 0.97, 0.985])
def test_cbf_closed_loop_barrier_condition_in_taper(tapered_tube_dir, rho: float) -> None:
    # Ground-truth check of the CBF guarantee dh/dt >= -alpha h using the simulator itself:
    # tapering tube (safe set shrinks along s), live flow, near-wall hindered mobility on,
    # nominal command pushing straight at the wall. Points straddle R_safe (rho_safe ~ 0.94).
    from cardio_env import MicrorobotConfig

    env = CardioNavEnv(assets_dir=tapered_tube_dir, target_tip="tip",
                       robot_cfg=MicrorobotConfig(enable_brownian=False))
    env.reset(seed=0, options={"shift_cfg": DistributionShiftConfig(flow_scale=0.05, pulsatility=0.0)})
    filt = CBFSafetyFilter(_PushOutward())
    filt.reset(env, "tip")
    x = 0.02
    radius = 1e-3 - 0.5e-3 * x / 0.04
    env.state = env.simulator.create_state(np.array([x, rho * radius, 0.0]), t=env.state.t)
    obs, info = env._get_obs_and_info()
    u = filt.act(obs, info)

    def h_of(geom):
        r_safe = (1 - filt.cbf_margin_frac) * geom.local_radius - filt._bot_radius
        return r_safe**2 - geom.radial_distance**2

    dt = 1e-5
    h0 = h_of(env.state.last_geom)
    nxt, _, _, _ = env.simulator.step(env.state, u.astype(np.float64) * filt._max_force, dt)
    assert not nxt.collided
    h_dot = (h_of(nxt.last_geom) - h0) / dt
    a, b = filt.barrier_halfspace(info["sensed"])
    if b >= -filt._max_force * float(np.linalg.norm(a)):
        # Feasible within F_max: the CBF condition must hold (tolerance: O(dt) Euler error)
        assert h_dot >= -filt._alpha * h0 - 1e-9, (h_dot, -filt._alpha * h0)
    else:
        # Actuation-limited (near-wall m_perp caps inward speed): the filter must apply the
        # maximal recovery force, and the robot must still be moving back toward the safe set.
        np.testing.assert_allclose(u * filt._max_force, -filt._max_force * a / np.linalg.norm(a), rtol=1e-5)
        assert h0 < 0 and h_dot > 0


def test_cbf_accounts_for_shrinking_safe_radius(tapered_tube_dir) -> None:
    # A passive robot exactly on R_safe in a narrowing tube keeps rho = r/R constant, but
    # R_safe = 0.95 R - a shrinks relatively faster, so with zero force h would go negative.
    # The filter must see that (via R_safe'(s)) and add an inward correction.
    from cardio_env import MicrorobotConfig

    env = CardioNavEnv(assets_dir=tapered_tube_dir, target_tip="tip",
                       robot_cfg=MicrorobotConfig(enable_brownian=False))
    env.reset(seed=0, options={"shift_cfg": DistributionShiftConfig(flow_scale=0.2, pulsatility=0.0)})
    filt = CBFSafetyFilter(PassiveDriftPlanner())
    filt.reset(env, "tip")
    x = 0.02
    radius = 1e-3 - 0.5e-3 * x / 0.04
    r_safe = (1 - filt.cbf_margin_frac) * radius - filt._bot_radius
    env.state = env.simulator.create_state(np.array([x, r_safe * (1 - 1e-9), 0.0]), t=env.state.t)
    obs, info = env._get_obs_and_info()
    u = filt.act(obs, info)
    assert float(u[1]) < 0.0  # inward (-y) correction despite a zero nominal command

    def h_of(geom):
        rs = (1 - filt.cbf_margin_frac) * geom.local_radius - filt._bot_radius
        return rs**2 - geom.radial_distance**2

    dt = 1e-6
    h0 = h_of(env.state.last_geom)
    nxt, _, _, _ = env.simulator.step(env.state, u.astype(np.float64) * filt._max_force, dt)
    assert (h_of(nxt.last_geom) - h0) / dt >= -filt._alpha * h0 - 1e-12


# ----------------------------------------------------------------------------- controlled comparisons
def _batch(env, planner, shift, targets, seeds):
    return [run_episode(env, planner, "t", tip, s, shift) for tip in targets for s in seeds]


def test_streamline_selection_beats_passive_under_balloon_occlusion(nav_env: CardioNavEnv) -> None:
    targets = CardioNavEnv.DISTAL_TARGETS
    graph = _batch(nav_env, GraphGuidedPlanner(), BALLOON, targets, TEST_SEEDS)
    passive = _batch(nav_env, PassiveDriftPlanner(), BALLOON, targets, TEST_SEEDS)
    # Paired by (seed, target); 95% t-interval over the 4 seeds must exclude zero
    d, lo, hi = paired_difference_ci(graph, passive)
    assert lo > 0.0, (d, lo, hi)


def test_no_planner_beats_physics_at_rest_flow(nav_env: CardioNavEnv) -> None:
    # Sub-nN actuation vs 0.25 m/s blood: steering cannot change the outcome distribution much.
    targets = CardioNavEnv.DISTAL_TARGETS
    rest = DistributionShiftConfig()
    graph = aggregate(_batch(nav_env, GraphGuidedPlanner(), rest, targets, TEST_SEEDS))
    passive = aggregate(_batch(nav_env, PassiveDriftPlanner(), rest, targets, TEST_SEEDS))
    assert abs(graph.success_rate_pct - passive.success_rate_pct) <= 20.0


def test_cbf_filter_removes_wall_contact_of_flow_blind_planner(nav_env: CardioNavEnv) -> None:
    targets = ("d1_tip", "lcx_dist_tip")
    seeds = TEST_SEEDS[:2]
    raw = aggregate(_batch(nav_env, GradientOnlyPlanner(), BALLOON, targets, seeds))
    filt = aggregate(_batch(nav_env, CBFSafetyFilter(GradientOnlyPlanner()), BALLOON, targets, seeds))
    assert raw.mean_contact_fraction > 0.2   # flow-blind thrust pins the robot to the wall
    assert filt.mean_contact_events == 0.0
    assert filt.mean_contact_fraction == 0.0


def test_evaluate_planners_restores_default_shift(nav_env: CardioNavEnv) -> None:
    summaries, raw = evaluate_planners(
        nav_env, [PassiveDriftPlanner()], {"P10": DistributionShiftConfig(flow_scale=0.1)},
        targets=("om1_tip",), seeds=TUNING_SEEDS[:2],
    )
    assert nav_env.shift_cfg == nav_env.default_shift_cfg
    assert len(raw) == 2 and summaries[0].episodes == 2
    assert sum(summaries[0].outcome_counts.values()) == 2
    for ep in raw:
        assert ep.path_ratio > 0.0 and np.isfinite(ep.path_ratio)
        assert 0.0 <= ep.contact_fraction <= 1.0


# ----------------------------------------------------------------------------- second-pass fixes
@pytest.mark.parametrize("kwargs", [
    {"dt": float("nan")}, {"dt": 0.0}, {"max_time_s": 0.0}, {"max_time_s": float("inf")},
    {"max_steps": 0}, {"goal_tol_m": -1e-3},
])
def test_invalid_timing_arguments_raise(kwargs) -> None:
    with pytest.raises(ValueError):
        CardioNavEnv(assets_dir=ASSETS_DIR, **kwargs)


def test_success_requires_the_target_branch(nav_env: CardioNavEnv) -> None:
    # With an absurdly large tolerance every point is "near the goal"; only points inside the
    # target's terminal segment may count as success.
    nav_env.reset(seed=0, options={"target_tip": "lad_dist_tip"})
    tol = nav_env.goal_tol_m
    try:
        nav_env.goal_tol_m = 0.5
        lcx = nav_env.digital_env.segments["LCx_prox"]
        nav_env.state = nav_env.simulator.create_state(lcx.centerline[len(lcx.centerline) // 2])
        assert nav_env._classify(nav_env.state.last_geom) == "running"
        # A terminal but non-target branch within tolerance of the goal is a wrong outlet
        lcx_d = nav_env.digital_env.segments["LCx_dist"]
        nav_env.state = nav_env.simulator.create_state(lcx_d.centerline[len(lcx_d.centerline) // 2])
        assert nav_env._classify(nav_env.state.last_geom) == "wrong_outlet"
        lad = nav_env.digital_env.segments["LAD_dist"]
        nav_env.state = nav_env.simulator.create_state(lad.centerline[len(lad.centerline) // 2])
        assert nav_env._classify(nav_env.state.last_geom) == "success"
    finally:
        nav_env.goal_tol_m = tol


def _straight_env(straight_tube_dir, **shift) -> CardioNavEnv:
    from cardio_env import MicrorobotConfig

    env = CardioNavEnv(assets_dir=straight_tube_dir, target_tip="tip",
                       robot_cfg=MicrorobotConfig(enable_brownian=False))
    env.reset(seed=0, options={"shift_cfg": DistributionShiftConfig(pulsatility=0.0, **shift)})
    return env


@pytest.mark.parametrize("frac", [0.1, 0.3])
def test_cbf_flow_noise_budget_closed_form(straight_tube_dir, frac: float) -> None:
    # Straight tube R = 1 mm (R' = 0), robot a = 5 um at r = (0, 0.5 mm, 0), sensed flow purely
    # axial 0.01 m/s, sigma_pos = 0, k = 2, margin 0.05, alpha = 0.5 / 0.02 = 25 1/s.
    #   R_safe = 0.95 mm - 5 um = 9.45e-4 m;  h = 9.45e-4^2 - 5e-4^2 = 6.430250e-7 m^2
    #   g = -2 r -> |g| = 1e-3 m, g . v_m = 0 (axial flow), v_perp = 0
    #   frac 0.1: 1 - 2 sqrt(3) 0.1 = 0.6535898 > 0.1 -> v_bound = 0.01 / 0.6535898 = 0.0153001
    #   frac 0.3: 1 - 2 sqrt(3) 0.3 = -0.0392 <= 0.1 -> fallback v_bound = 10 * 0.01 = 0.1
    #   v_unc = k frac v_bound; delta = (v_unc + v_self) dt;
    #   b = gamma (alpha h - |g| v_unc - delta^2 / dt)
    from cardio_env import SensedState

    env = _straight_env(straight_tube_dir, flow_sense_noise_frac=frac)
    filt = CBFSafetyFilter(PassiveDriftPlanner())
    filt.reset(env, "tip")
    pos = np.array([0.02, 5e-4, 0.0])
    sensed = SensedState(pos=pos, goal_delta=np.zeros(3), v_flow=np.array([0.01, 0.0, 0.0]),
                         geom=env.digital_env.query_geometry(pos))
    _, b = filt.barrier_halfspace(sensed)
    v_bound = {0.1: 0.0153001, 0.3: 0.1}[frac]
    v_unc = 2.0 * frac * v_bound
    gamma = 6 * math.pi * 3.5e-3 * 5e-6  # Stokes drag at base viscosity
    v_self = env.simulator.max_self_speed
    delta = (v_unc + v_self) * 0.02
    expected = gamma * (25.0 * 6.430250e-7 - 1e-3 * v_unc - delta**2 / 0.02)
    assert b == pytest.approx(expected, rel=1e-4, abs=0.0)
    # 0.3 has no finite k-sigma speed bound: the best-effort fallback is not certified
    assert filt.uncertified == (1 if frac == 0.3 else 0)


def test_cbf_sampled_data_margin_through_env_step(straight_tube_dir) -> None:
    # Robot exactly on the safe boundary (h = 0), no flow, no noise, nominal command purely
    # azimuthal (perpendicular to both r and the axis). The continuous-time condition allows
    # it (g . F = 0), but holding it for dt = 20 ms moves the robot ~14 um sideways and
    # |r|^2 grows by ~(14 um)^2 = 2e-10 m^2. The sampled-data margin must prevent that.
    env = _straight_env(straight_tube_dir, flow_scale=1e-9)

    class _Azimuthal(PassiveDriftPlanner):
        name = "azimuthal"

        def act(self, obs, info):
            return np.array([0.0, 0.0, 1.0], dtype=np.float32)

    filt = CBFSafetyFilter(_Azimuthal())
    filt.reset(env, "tip")
    r_safe = 0.95e-3 - 5e-6
    env.state = env.simulator.create_state(np.array([0.02, r_safe, 0.0]), t=env.state.t)
    obs, info = env._get_obs_and_info()

    def h_of(pos):
        return r_safe**2 - float(pos[1] ** 2 + pos[2] ** 2)

    h0 = h_of(env.state.pos)
    env.step(filt.act(obs, info))
    alpha_dt = filt._alpha * env.dt
    assert h_of(env.state.pos) >= (1 - alpha_dt) * h0 - 1e-14
    # and the filter does not simply stop: most of the azimuthal command survives
    assert abs(env.state.pos[2]) > 5e-6


def test_cbf_counts_uncertified_floor(nav_env: CardioNavEnv) -> None:
    # 1 mm position noise: R_safe = 0.95 R - a - 2 mm < 0.1 R everywhere in the tree
    nav_env.reset(seed=0, options={"shift_cfg": DistributionShiftConfig(position_noise_std_m=1e-3)})
    filt = CBFSafetyFilter(PassiveDriftPlanner())
    filt.reset(nav_env, "lad_dist_tip")
    obs, info = nav_env._get_obs_and_info()
    filt.act(obs, info)
    assert filt.uncertified == 1
    nav_env.reset(seed=0)
    filt.reset(nav_env, "lad_dist_tip")
    obs, info = nav_env._get_obs_and_info()
    filt.act(obs, info)
    assert filt.uncertified == 0


# ----------------------------------------------------------------------------- third-pass fixes
def test_clustered_rate_ci_reference_values() -> None:
    # One episode per cluster reduces to plain Wilson (8/10 -> [0.4902, 0.9433])
    lo, hi = clustered_rate_ci([True] * 8 + [False] * 2, list(range(10)))
    assert (lo, hi) == pytest.approx(wilson_interval(8, 10), abs=1e-12)
    # 20 seeds x 5 targets, 90 successes: Wilson at p = 0.9 with n_eff = 20.
    # z^2 = 3.8416; denom = 1 + 3.8416/20 = 1.19208; centre = (0.9 + 0.09604)/1.19208 = 0.835548
    # half = 1.96 sqrt(0.0045 + 0.002401)/1.19208 = 0.136587 -> [0.69896, 0.97214]
    flags = [True] * 90 + [False] * 10
    seeds = [i // 5 for i in range(100)]
    lo, hi = clustered_rate_ci(flags, seeds)
    assert lo == pytest.approx(0.69896, abs=5e-4)
    assert hi == pytest.approx(0.97214, abs=5e-4)
    # 10 episodes from one seed carry the information of one trial: Wilson(1/1) = [1/(1+z^2), 1]
    lo1, hi1 = clustered_rate_ci([True] * 10, [0] * 10)
    assert lo1 == pytest.approx(1.0 / (1.0 + 1.96**2), abs=1e-3) and hi1 == 1.0
    with pytest.raises(ValueError):
        clustered_rate_ci([True], [0, 1])


def _ep(seed: int, tip: str, success: bool):
    from cardio_env import EpisodeResult

    return EpisodeResult("p", "s", tip, seed, "success" if success else "timeout", success, success,
                         1, 0.0, 0.0, 1.0, 0.0, 0, 0.0, 0.0, 0.0, 0.0, np.zeros((1, 3)))


def test_paired_difference_ci_reference_values() -> None:
    # Per-seed mean differences over 2 targets: seed 0 -> 1, seed 1 -> 0.5, seed 2 -> 0.
    # mean 0.5, sd 0.5, t(0.975, 2) = 4.303 -> half-width 4.303 * 0.5 / sqrt(3) = 1.2422
    a = [_ep(0, "x", True), _ep(0, "y", True), _ep(1, "x", True), _ep(1, "y", False),
         _ep(2, "x", False), _ep(2, "y", False)]
    b = [_ep(0, "x", False), _ep(0, "y", False), _ep(1, "x", False), _ep(1, "y", False),
         _ep(2, "x", False), _ep(2, "y", False)]
    m, lo, hi = paired_difference_ci(a, b)
    assert m == pytest.approx(0.5)
    assert lo == pytest.approx(0.5 - 1.2422, abs=1e-3) and hi == pytest.approx(0.5 + 1.2422, abs=1e-3)
    with pytest.raises(ValueError):
        paired_difference_ci(a, b[:-1])


def test_random_target_comes_from_loaded_anatomy(straight_tube_dir) -> None:
    env = CardioNavEnv(assets_dir=straight_tube_dir, target_tip=None)
    _, info = env.reset(seed=0)
    assert info["target_tip"] == "tip"


def test_default_release_index_fits_short_centerline(tmp_path) -> None:
    from conftest import _edge, write_topology

    nodes = {"root": {"pos": [0, 0, 0], "type": "inlet"}, "tip": {"pos": [0.04, 0, 0], "type": "outlet"}}
    d = write_topology(tmp_path / "short", nodes, [_edge("T", "root", "tip", [0, 0, 0], [0.04, 0, 0], 1e-3, 1e-3, n=2)])
    env = CardioNavEnv(assets_dir=d, target_tip="tip")
    _, info = env.reset(seed=0)
    assert info["pos"][0] < 0.04 - env.goal_tol_m  # released upstream, not at the goal
    with pytest.raises(ValueError):
        env.reset(seed=0, options={"release_index": 5})  # explicit indices are not clamped


def test_contact_steps_never_exceed_steps(straight_tube_dir) -> None:
    # Find a release that lands on the wall (rho > 0.995 -> projected), then push outward.
    env = CardioNavEnv(assets_dir=straight_tube_dir, target_tip="tip")
    for seed in range(3000):
        env.reset(seed=seed, options={"release_radial_jitter": 0.9999})
        if env.state.collided:
            break
    else:
        pytest.fail("no wall release found")
    r = env.state.last_geom.radial_vector
    _, _, _, _, info = env.step((r / np.linalg.norm(r)).astype(np.float32))
    assert info["contact_steps"] == 1 and info["step"] == 1
    assert info["contact_events"] >= 1  # the wall release still disqualifies safe success


def test_select_comparison_episodes_deterministic() -> None:
    from cardio_env.benchmark import EpisodeResult
    from demo_phase4_baselines import select_comparison_episodes

    def _ep(seed: int, target: str, planner: str, success: bool) -> EpisodeResult:
        return EpisodeResult(
            planner_name=planner,
            scenario_name="Balloon occlusion (2%)",
            target_tip=target,
            seed=seed,
            outcome="success" if success else "wrong_outlet",
            success=success,
            safe_success=success,
            steps=10,
            time_s=1.0,
            path_length_m=0.01,
            geodesic_length_m=0.01,
            path_ratio=1.0,
            contact_events=0,
            contact_fraction=0.0,
            min_clearance_um=100.0,
            mean_effort=0.5,
            planner_us_per_step=10.0,
            positions=np.zeros((2, 3)),
        )

    seeds = (1002, 1000, 1001)
    raw = [
        _ep(1002, "om1_tip", "Risk-Aware Graph + CBF", False),
        _ep(1002, "om1_tip", "Passive Drift", False),
        _ep(1000, "d1_tip", "Risk-Aware Graph + CBF", True),
        _ep(1000, "d1_tip", "Passive Drift", False),
        _ep(1001, "d2_tip", "Risk-Aware Graph + CBF", True),
    ]
    succ, fail = select_comparison_episodes(raw, seeds=seeds)
    assert succ is not None and succ[0] == 1000 and succ[1] == "d1_tip" and len(succ[2]) == 2
    assert fail is not None and fail[0] == 1002 and fail[1] == "om1_tip" and len(fail[2]) == 2
