"""
Phase 4 tests for CardioNavEnv (Gymnasium compliance), classical planners,
CBF safety filter, and controlled benchmark evaluation.
Run with:
    .venv/Scripts/python.exe -m unittest discover -s tests -v
"""

import unittest
from pathlib import Path

import numpy as np
from gymnasium.utils.env_checker import check_env

from cardio_env import (
    CardioNavEnv,
    DistributionShiftConfig,
    FlowAwarePotentialPlanner,
    GradientOnlyPlanner,
    GraphGuidedPlanner,
    RiskAwareGraphCBFPlanner,
    evaluate_planners,
)

ASSETS_DIR = Path(__file__).resolve().parent.parent / "exported_assets"


class TestPhase4GymAndPlanners(unittest.TestCase):
    def test_gymnasium_check_env(self) -> None:
        env = CardioNavEnv(assets_dir=ASSETS_DIR, max_steps=100, load_trimesh=False)
        check_env(env, skip_render_check=True)

    def test_render_rgb_array_contract(self) -> None:
        env = CardioNavEnv(assets_dir=ASSETS_DIR, max_steps=20, load_trimesh=False, render_mode="rgb_array")
        env.reset(seed=7, options={"target_tip": "om1_tip"})
        env.step(np.array([0.1, 0.0, 0.0], dtype=np.float32))
        frame = env.render()
        self.assertIsNotNone(frame)
        assert frame is not None
        self.assertEqual(frame.ndim, 3)
        self.assertEqual(frame.shape[2], 3)
        self.assertEqual(frame.dtype, np.uint8)
        env.close()

    def test_shift_cfg_non_sticky_across_resets(self) -> None:
        env = CardioNavEnv(assets_dir=ASSETS_DIR, load_trimesh=False)
        custom_shift = DistributionShiftConfig(viscosity_scale=1.5, heart_rate_hz=2.1)
        env.reset(seed=1, options={"shift_cfg": custom_shift})
        self.assertEqual(env.shift_cfg.viscosity_scale, 1.5)

        env.reset(seed=2)
        self.assertEqual(env.shift_cfg, env.default_shift_cfg)
        self.assertAlmostEqual(env.digital_env.blood_viscosity, 0.0035, places=8)

    def test_seeded_reset_and_step_reproducibility(self) -> None:
        env1 = CardioNavEnv(assets_dir=ASSETS_DIR, load_trimesh=False)
        env2 = CardioNavEnv(assets_dir=ASSETS_DIR, load_trimesh=False)
        obs1, _ = env1.reset(seed=123, options={"target_tip": "d1_tip"})
        obs2, _ = env2.reset(seed=123, options={"target_tip": "d1_tip"})
        np.testing.assert_allclose(obs1, obs2)

        action = np.array([0.2, -0.3, 0.4], dtype=np.float32)
        for _ in range(10):
            o1, r1, t1, tr1, _ = env1.step(action)
            o2, r2, t2, tr2, _ = env2.step(action)
            np.testing.assert_allclose(o1, o2)
            self.assertEqual(r1, r2)
            self.assertEqual((t1, tr1), (t2, tr2))

    def test_all_planners_benchmark_bounds_and_safe_navigation(self) -> None:
        env = CardioNavEnv(assets_dir=ASSETS_DIR, max_steps=500, load_trimesh=False)
        planners = [
            GradientOnlyPlanner(),
            FlowAwarePotentialPlanner(),
            GraphGuidedPlanner(),
            RiskAwareGraphCBFPlanner(),
        ]
        scenarios = {
            "Nominal": DistributionShiftConfig(),
            "Tachycardia": DistributionShiftConfig(viscosity_scale=0.90, heart_rate_hz=2.0, pulsatility=0.90),
            "HighViscNoise": DistributionShiftConfig(
                viscosity_scale=1.35,
                heart_rate_hz=1.4,
                pulsatility=0.80,
                brownian_scale=5.0,
                flow_sense_noise_std=0.04,
                goal_noise_std=0.0004,
            ),
        }

        summaries, raw = evaluate_planners(
            env,
            planners,
            scenarios,
            targets=CardioNavEnv.DISTAL_TARGETS,
            seeds=(7,),
        )
        # Environment default shift restored after evaluation
        self.assertEqual(env.shift_cfg, env.default_shift_cfg)

        # Geodesic efficiency must never exceed 100%
        for ep in raw:
            self.assertGreaterEqual(ep.geodesic_efficiency_pct, 0.0)
            self.assertLessEqual(ep.geodesic_efficiency_pct, 100.0)

        cbf_nominal = [m for m in summaries if m.scenario_name == "Nominal" and "CBF" in m.planner_name][0]
        cbf_tachy = [m for m in summaries if m.scenario_name == "Tachycardia" and "CBF" in m.planner_name][0]
        cbf_noise = [m for m in summaries if m.scenario_name == "HighViscNoise" and "CBF" in m.planner_name][0]
        self.assertEqual(cbf_nominal.safe_success_rate_pct, 100.0)
        self.assertEqual(cbf_tachy.safe_success_rate_pct, 100.0)
        self.assertEqual(cbf_noise.safe_success_rate_pct, 100.0)

    def test_cbf_joint_ball_projection_preserves_safety_for_negative_b(self) -> None:
        env = CardioNavEnv(assets_dir=ASSETS_DIR, load_trimesh=False)
        obs, info = env.reset(seed=1, options={"target_tip": "lad_dist_tip"})
        planner = RiskAwareGraphCBFPlanner(cbf_margin_frac=0.20, cbf_alpha=10.0)
        planner.reset(env, "lad_dist_tip")

        r_perp = np.array([1.0e-3, 0.0, 0.0], dtype=np.float64)
        # Tangential push (+Y) with strong negative CBF bound b < 0 must NOT shrink inward (-X) safety below bound
        f_nom = np.array([planner._max_force * 0.5, planner._max_force * 2.0, 0.0], dtype=np.float64)
        b_neg = -0.5 * planner._max_force * float(np.linalg.norm(r_perp))
        u_safe = planner._project_cbf_ball(f_nom, r_perp, b_neg)
        f_safe = u_safe.astype(np.float64) * planner._max_force

        self.assertLessEqual(float(np.linalg.norm(f_safe)), planner._max_force * (1.0 + 1e-6))
        self.assertLessEqual(float(np.dot(r_perp, f_safe)), b_neg + 1e-18)

        # End-to-end act() call near vessel wall with outward flow pushes inward
        r_loc = info["local_radius"]
        fake_info = dict(info)
        fake_info["radial_vector"] = np.array([0.92 * r_loc, 0.0, 0.0], dtype=np.float64)
        fake_obs = obs.copy()
        fake_obs[6:9] = np.array([0.05, 0.0, 0.0], dtype=np.float32)
        action = planner.act(fake_obs, fake_info)
        self.assertLess(action[0], 0.0)


if __name__ == "__main__":
    unittest.main()
