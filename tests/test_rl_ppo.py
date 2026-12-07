"""
Tests for Phase 5 Stage 3A MLP-PPO policy, unit-ball projection, and checkpoint rollout.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cardio_env.graph_rl import GNNPPOPlanner, VascularGraphObsWrapper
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


def test_dr_cbf_ppo_checkpoint_loads_and_completes_shifted_episode() -> None:
    dr_ckpt = Path("checkpoints/ppo_dr_cbf_balloon.pt")
    assert dr_ckpt.exists(), f"Missing trained DR+CBF checkpoint: {dr_ckpt}"
    env = CardioNavEnv(load_trimesh=False)
    planner = CBFSafetyFilter(PPOPlanner(dr_ckpt, name="PPO (DR+CBF)"))

    shift_cfg = DistributionShiftConfig(
        flow_scale=0.02,
        heart_rate_hz=1.8,
        pulsatility=0.90,
        viscosity_scale=1.20,
        actuation_scale=0.70,
        position_noise_std_m=1.0e-4,
        flow_sense_noise_frac=0.10,
    )
    target = CardioNavEnv.DISTAL_TARGETS[1]
    obs, info = env.reset(seed=1001, options={"target_tip": target, "shift_cfg": shift_cfg})
    planner.reset(env, target)

    terminated = False
    truncated = False
    steps = 0
    while not (terminated or truncated):
        action = planner.act(obs, info)
        assert float(np.linalg.norm(action)) <= 1.0 + 1e-6
        obs, _, terminated, truncated, info = env.step(action)
        steps += 1

    assert steps >= 1
    assert info["outcome"] in OUTCOMES
    assert np.all(np.isfinite(info["pos"]))


def test_vascular_graph_obs_wrapper_oracle_and_non_breaking() -> None:
    base = CardioNavEnv(load_trimesh=False)
    assert base.observation_space.shape == (CardioNavEnv.OBS_DIM,)

    wrapped = VascularGraphObsWrapper(base)
    target = "lad_dist_tip"
    g_obs, _ = wrapped.reset(seed=1000, options={"target_tip": target})

    assert g_obs["obs"].shape == (16,)
    assert g_obs["node_x"].shape == (10, 6)
    assert g_obs["edge_index"].shape == (2, 18)
    assert g_obs["edge_attr"].shape == (18, 4)
    assert g_obs["robot_node_idx"].shape == (1,)

    # Exactly one node is marked as the target tip, and root -> target_tip path has >= 2 nodes.
    assert float(g_obs["node_x"][:, 5].sum()) == pytest.approx(1.0)
    assert float(g_obs["node_x"][:, 4].sum()) >= 2.0

    # Flow splits out of every non-terminal node sum to 1.0 on forward edges (dir_flag == +1).
    fwd_mask = g_obs["edge_attr"][:, 3] > 0.0
    src_fwd = g_obs["edge_index"][0, fwd_mask]
    splits_fwd = g_obs["edge_attr"][fwd_mask, 1]
    for u in np.unique(src_fwd):
        assert float(splits_fwd[src_fwd == u].sum()) == pytest.approx(1.0, rel=1e-6)


@pytest.mark.parametrize("use_cbf", [False, True])
def test_gnn_ppo_checkpoint_loads_and_completes_episode(use_cbf: bool) -> None:
    gnn_ckpt = Path("checkpoints/ppo_gnn_balloon.pt")
    assert gnn_ckpt.exists(), f"Missing trained GNN-PPO checkpoint: {gnn_ckpt}"
    env = CardioNavEnv(load_trimesh=False)
    base = GNNPPOPlanner(gnn_ckpt)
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


def test_seed_splits_pairwise_disjoint() -> None:
    from cardio_env import EVAL_SEEDS, TRAIN_SEEDS, TUNING_SEEDS

    s_train, s_tune, s_eval = set(TRAIN_SEEDS), set(TUNING_SEEDS), set(EVAL_SEEDS)
    assert len(TRAIN_SEEDS) == 900 and len(TUNING_SEEDS) == 10 and len(EVAL_SEEDS) == 20
    assert s_train.isdisjoint(s_tune)
    assert s_train.isdisjoint(s_eval)
    assert s_tune.isdisjoint(s_eval)


def test_residual_wrapper_unit_ball_and_zero_residual_equivalence(tmp_path: Path) -> None:
    from cardio_env.graph_rl import (
        GNNPPOConfig,
        ResidualGNNPlanner,
        ResidualGraphEnvWrapper,
        build_gnn_actor_critic,
        save_gnn_ppo_checkpoint,
    )
    from cardio_env.planners import GraphGuidedPlanner

    # 1. Zero-initialized residual actor matches GraphGuidedPlanner identically.
    cfg = GNNPPOConfig()
    model = build_gnn_actor_critic(cfg, actor_init_std=0.0)
    ckpt = tmp_path / "zero_res.pt"
    save_gnn_ppo_checkpoint(ckpt, model, cfg, metadata={"alpha": 0.5})

    env1 = CardioNavEnv(load_trimesh=False)
    env2 = CardioNavEnv(load_trimesh=False)
    gg = GraphGuidedPlanner()
    res = ResidualGNNPlanner(ckpt)
    shift = DistributionShiftConfig(flow_scale=0.02)
    tip = CardioNavEnv.DISTAL_TARGETS[0]
    o1, i1 = env1.reset(seed=100, options={"target_tip": tip, "shift_cfg": shift})
    o2, i2 = env2.reset(seed=100, options={"target_tip": tip, "shift_cfg": shift})
    gg.reset(env1, tip)
    res.reset(env2, tip)
    for _ in range(10):
        a1 = gg.act(o1, i1)
        a2 = res.act(o2, i2)
        np.testing.assert_allclose(a2, a1, atol=1e-6)
        o1, _, _, _, i1 = env1.step(a1)
        o2, _, _, _, i2 = env2.step(a2)

    # 2. Large residual delta_u is still projected onto the unit ball by ResidualGraphEnvWrapper.
    wrapped = ResidualGraphEnvWrapper(CardioNavEnv(load_trimesh=False), alpha=0.5)
    wrapped.reset(seed=100, options={"target_tip": tip, "shift_cfg": shift})
    _, _, _, _, info = wrapped.step(np.array([10.0, -10.0, 10.0], dtype=np.float32))
    assert float(info["action_effort"]) <= 1.0 + 1e-6


def test_collect_bc_rollouts_on_train_seeds() -> None:
    from cardio_env import TRAIN_SEEDS
    from cardio_env.graph_rl import collect_bc_rollouts

    data = collect_bc_rollouts(seeds=TRAIN_SEEDS[:1], targets=("om1_tip",), max_episodes=1)
    n = data["obs"].shape[0]
    assert n >= 10
    assert data["obs"].shape == (n, 16)
    assert data["node_x"].shape == (n, 10, 6)
    assert data["edge_index"].shape == (n, 2, 18)
    assert data["edge_attr"].shape == (n, 18, 4)
    assert data["robot_node_idx"].shape == (n, 1)
    assert data["actions"].shape == (n, 3)
    assert np.all(np.linalg.norm(data["actions"], axis=1) <= 1.0 + 1e-6)


@pytest.mark.parametrize("use_cbf", [False, True])
def test_residual_gnn_ppo_checkpoint_loads_and_completes_episode(use_cbf: bool) -> None:
    from cardio_env.graph_rl import ResidualGNNPlanner

    res_ckpt = Path("checkpoints/ppo_residual_gnn_balloon.pt")
    assert res_ckpt.exists(), f"Missing trained Residual GNN-PPO checkpoint: {res_ckpt}"
    env = CardioNavEnv(load_trimesh=False)
    base = ResidualGNNPlanner(res_ckpt)
    planner = CBFSafetyFilter(base) if use_cbf else base

    shift_cfg = DistributionShiftConfig(flow_scale=0.02)
    target = CardioNavEnv.DISTAL_TARGETS[0]
    obs, info = env.reset(seed=1000, options={"target_tip": target, "shift_cfg": shift_cfg})
    planner.reset(env, target)

    terminated = truncated = False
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


@pytest.mark.parametrize("use_cbf", [False, True])
def test_bc_gnn_ppo_checkpoint_loads_and_completes_episode(use_cbf: bool) -> None:
    bc_ckpt = Path("checkpoints/ppo_bc_gnn_balloon.pt")
    assert bc_ckpt.exists(), f"Missing trained BC+PPO GNN checkpoint: {bc_ckpt}"
    env = CardioNavEnv(load_trimesh=False)
    base = GNNPPOPlanner(bc_ckpt, name="BC+PPO (GNN)")
    planner = CBFSafetyFilter(base) if use_cbf else base

    shift_cfg = DistributionShiftConfig(flow_scale=0.02)
    target = CardioNavEnv.DISTAL_TARGETS[0]
    obs, info = env.reset(seed=1000, options={"target_tip": target, "shift_cfg": shift_cfg})
    planner.reset(env, target)

    terminated = truncated = False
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
