"""
Tests for Phase 5 Stage 3A MLP-PPO policy, unit-ball projection, and checkpoint rollout.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cardio_env.gym_env import OUTCOMES, CardioNavEnv, DistributionShiftConfig
from cardio_env.planners import CBFSafetyFilter
from cardio_env.rl import PPOPlanner, project_unit_ball

CHECKPOINT_PATH = Path("checkpoints/ppo_mlp_balloon.pt")


def test_project_unit_ball_oracle() -> None:
    # Zero vector and interior vectors are preserved exactly.
    np.testing.assert_allclose(project_unit_ball(np.zeros(3)), np.zeros(3), atol=1e-12)
    interior = np.array([0.3, -0.4, 0.5])  # norm = sqrt(0.5) < 1
    np.testing.assert_allclose(project_unit_ball(interior), interior, rtol=1e-12)

    # Exterior vector is projected onto the unit sphere (norm = 1, same direction).
    exterior = np.array([3.0, 4.0, 0.0])  # norm = 5
    proj = project_unit_ball(exterior)
    np.testing.assert_allclose(proj, np.array([0.6, 0.8, 0.0]), rtol=1e-12)
    assert float(np.linalg.norm(proj)) == pytest.approx(1.0, rel=1e-12)


@pytest.mark.parametrize("use_cbf", [False, True])
def test_mlp_ppo_checkpoint_loads_and_completes_episode(use_cbf: bool) -> None:
    assert CHECKPOINT_PATH.exists(), f"Missing trained checkpoint: {CHECKPOINT_PATH}"
    env = CardioNavEnv(load_trimesh=False)
    base = PPOPlanner(CHECKPOINT_PATH)
    planner = CBFSafetyFilter(base) if use_cbf else base

    shift_cfg = DistributionShiftConfig(flow_scale=0.02)
    target = CardioNavEnv.DISTAL_TARGETS[0]
    obs, info = env.reset(seed=1000, options={"target_tip": target, "shift_cfg": shift_cfg})
    planner.reset(env, target)

    terminated = False
    truncated = False
    steps = 0
    while not (terminated or truncated):
        action = planner.act(obs, info)
        assert action.shape == (3,)
        assert np.all(np.isfinite(action))
        assert float(np.linalg.norm(action)) <= 1.0 + 1e-6
        obs, _, terminated, truncated, info = env.step(action)
        steps += 1

    assert steps >= 1
    assert info["outcome"] in OUTCOMES
    assert np.all(np.isfinite(info["pos"]))
