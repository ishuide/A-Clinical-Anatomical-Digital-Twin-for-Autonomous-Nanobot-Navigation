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
    GradientOnlyPlanner,
    GraphGuidedPlanner,
    RiskAwareGraphCBFPlanner,
    evaluate_planners,
)

ASSETS_DIR = Path(__file__).resolve().parent.parent / "exported_assets"


class TestPhase4GymAndPlanners(unittest.TestCase):
    def test_gymnasium_check_env(self) -> None:
        env = CardioNavEnv(assets_dir=ASSETS_DIR, max_steps=100, load_trimesh=False)
        # Skip render check since render_modes=['rgb_array'] isn't used inside step loop
        check_env(env, skip_render_check=True)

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

    def test_graph_cbf_reaches_all_distal_targets_safely(self) -> None:
        env = CardioNavEnv(assets_dir=ASSETS_DIR, max_steps=500, load_trimesh=False)
        cbf_planner = RiskAwareGraphCBFPlanner()
        grad_planner = GradientOnlyPlanner()

        summaries, _ = evaluate_planners(
            env,
            [grad_planner, cbf_planner],
            {"Nominal": DistributionShiftConfig()},
            targets=CardioNavEnv.DISTAL_TARGETS,
            seeds=(7,),
        )
        grad_m, cbf_m = summaries[0], summaries[1]
        self.assertEqual(cbf_m.success_rate_pct, 100.0)
        self.assertEqual(cbf_m.safe_success_rate_pct, 100.0)
        self.assertEqual(cbf_m.mean_collisions, 0.0)
        self.assertGreater(cbf_m.success_rate_pct, grad_m.success_rate_pct)

    def test_cbf_filter_blocks_outward_wall_push(self) -> None:
        env = CardioNavEnv(assets_dir=ASSETS_DIR, load_trimesh=False)
        obs, info = env.reset(seed=1, options={"target_tip": "lad_dist_tip"})
        planner = RiskAwareGraphCBFPlanner(cbf_margin_frac=0.20, cbf_alpha=10.0)
        planner.reset(env, "lad_dist_tip")

        # Synthesize near-wall radial state (at 90% of local_radius, exceeding 80% safe radius)
        r_loc = info["local_radius"]
        fake_r_perp = np.array([0.90 * r_loc, 0.0, 0.0], dtype=np.float64)
        fake_info = dict(info)
        fake_info["radial_vector"] = fake_r_perp

        # Override nominal force to point directly outward (+X)
        planner._compute_nominal_force = lambda _o: np.array([planner._max_force, 0.0, 0.0])  # type: ignore[method-assign]
        fake_obs = obs.copy()
        fake_obs[6:9] = np.array([0.0, 0.0, 0.0], dtype=np.float32)

        action = planner.act(fake_obs, fake_info)
        # Since h(x) < 0 (outside r_safe) and v_flow=0, CBF must push inward (-X)
        self.assertLess(action[0], 0.0)


if __name__ == "__main__":
    unittest.main()
