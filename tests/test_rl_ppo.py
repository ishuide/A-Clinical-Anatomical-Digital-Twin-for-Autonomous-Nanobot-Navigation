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


def _rotate_translate_env(env: CardioNavEnv, rot: np.ndarray, trans: np.ndarray) -> None:
    """Apply an exact rigid SE(3) transformation x' = R @ x + t to vascular geometry in-place."""
    import dataclasses

    de = env.digital_env
    for _, nd in de.graph.nodes(data=True):
        nd["pos"] = (rot @ np.asarray(nd["pos"], dtype=np.float64)) + trans
    # Both the raw segments and the flow-solved `segments` (read by query_geometry,
    # the query index and local_vessel_frame) must be transformed, or the rotated twin
    # is queried against unrotated vessel geometry.
    for seg_dict in (de._raw_segments, de.segments):
        for eid, seg in list(seg_dict.items()):
            seg_dict[eid] = dataclasses.replace(
                seg,
                centerline=(seg.centerline @ rot.T) + trans[None, :],
                tangents=seg.tangents @ rot.T,
                vertex_tangents=(seg.vertex_tangents @ rot.T) if seg.vertex_tangents is not None else None,
                dean_e_out=(seg.dean_e_out @ rot.T) if seg.dean_e_out is not None else None,
                dean_e_perp=(seg.dean_e_perp @ rot.T) if seg.dean_e_perp is not None else None,
            )
    de._build_query_index()
    env.goal_pos = (rot @ env.goal_pos) + trans


def test_se3_invariant_wrapper_invariance_and_action_equivariance() -> None:
    import torch

    from cardio_env.graph_rl import (
        INV_EDGE_DIM,
        INV_NODE_DIM,
        INV_OBS_DIM,
        GNNPPOConfig,
        InvariantVascularGraphObsWrapper,
        build_gnn_actor_critic,
        local_vessel_frame,
    )
    from cardio_env.gym_env import SensedState

    cohort_eval = Path("exported_assets/vmr_cohort/0073_H_CORO_H.json")
    env_a = CardioNavEnv(topology_path=cohort_eval, load_trimesh=False)
    env_b = CardioNavEnv(topology_path=cohort_eval, load_trimesh=False)
    target = env_a.DISTAL_TARGETS[0]
    shift_cfg = DistributionShiftConfig(flow_scale=0.02)
    obs_a, info_a = env_a.reset(seed=100, options={"target_tip": target, "shift_cfg": shift_cfg})
    obs_b, info_b = env_b.reset(seed=100, options={"target_tip": target, "shift_cfg": shift_cfg})

    # Random proper rotation R in SO(3) (QR with det=+1) and arbitrary 3D translation t
    rng = np.random.default_rng(42)
    q, r_qr = np.linalg.qr(rng.standard_normal((3, 3)))
    rot = q @ np.diag(np.sign(np.diag(r_qr)))
    if np.linalg.det(rot) < 0:
        rot[:, 0] *= -1.0
    trans = np.array([0.45, -0.82, 1.37], dtype=np.float64)
    _rotate_translate_env(env_b, rot, trans)

    sensed_a = info_a["sensed"]
    pos_b = (rot @ sensed_a.pos) + trans
    geom_b = env_b.digital_env.query_geometry(pos_b)
    sensed_b = SensedState(
        pos=pos_b,
        goal_delta=rot @ sensed_a.goal_delta,
        v_flow=rot @ sensed_a.v_flow,
        geom=geom_b,
    )

    frame_a = local_vessel_frame(env_a.digital_env, sensed_a)
    frame_b = local_vessel_frame(env_b.digital_env, sensed_b)
    assert np.allclose(frame_a.T @ frame_a, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(frame_a), 1.0, atol=1e-12)
    assert np.allclose(frame_b, rot @ frame_a, atol=1e-5)

    wrap_a = InvariantVascularGraphObsWrapper(env_a)
    wrap_b = InvariantVascularGraphObsWrapper(env_b)
    wrap_a.builder.update_for_episode(env_a, target)
    wrap_b.builder.update_for_episode(env_b, target)
    dict_a = wrap_a.builder.build_dict(env_a, obs_a, sensed_a)
    dict_b = wrap_b.builder.build_dict(env_b, obs_b, sensed_b)

    for key in ("obs", "node_x", "edge_attr", "edge_index", "robot_node_idx"):
        assert np.allclose(dict_a[key], dict_b[key], atol=1e-5), f"Mismatch in {key}"

    # Verify policy forward pass + local-to-world action mapping is SE(3)-equivariant
    torch.manual_seed(7)
    cfg = GNNPPOConfig(
        obs_dim=INV_OBS_DIM,
        node_dim=INV_NODE_DIM,
        edge_dim=INV_EDGE_DIM,
        frame_invariant=True,
    )
    model = build_gnn_actor_critic(cfg, actor_init_std=1.0)
    model.eval()
    with torch.inference_mode():
        a_loc = model.act_deterministic(
            torch.as_tensor(dict_a["obs"]).unsqueeze(0),
            torch.as_tensor(dict_a["node_x"]).unsqueeze(0),
            torch.as_tensor(dict_a["edge_index"], dtype=torch.long).unsqueeze(0),
            torch.as_tensor(dict_a["edge_attr"]).unsqueeze(0),
            torch.as_tensor(dict_a["robot_node_idx"], dtype=torch.long).unsqueeze(0),
        ).squeeze(0).numpy()
        b_loc = model.act_deterministic(
            torch.as_tensor(dict_b["obs"]).unsqueeze(0),
            torch.as_tensor(dict_b["node_x"]).unsqueeze(0),
            torch.as_tensor(dict_b["edge_index"], dtype=torch.long).unsqueeze(0),
            torch.as_tensor(dict_b["edge_attr"]).unsqueeze(0),
            torch.as_tensor(dict_b["robot_node_idx"], dtype=torch.long).unsqueeze(0),
        ).squeeze(0).numpy()

    u_world_a = wrap_a.builder.local_to_world_action(a_loc)
    u_world_b = wrap_b.builder.local_to_world_action(b_loc)
    assert np.allclose(u_world_b, rot @ u_world_a, atol=1e-5)

    # Also verify padded graph (16 nodes, 32 edges) matches unpadded forward pass identically
    wrap_pad = InvariantVascularGraphObsWrapper(env_a, max_nodes=16, max_edges=32)
    wrap_pad.builder.update_for_episode(env_a, target)
    dict_pad = wrap_pad.builder.build_dict(env_a, obs_a, sensed_a)
    with torch.inference_mode():
        a_pad = model.act_deterministic(
            torch.as_tensor(dict_pad["obs"]).unsqueeze(0),
            torch.as_tensor(dict_pad["node_x"]).unsqueeze(0),
            torch.as_tensor(dict_pad["edge_index"], dtype=torch.long).unsqueeze(0),
            torch.as_tensor(dict_pad["edge_attr"]).unsqueeze(0),
            torch.as_tensor(dict_pad["robot_node_idx"], dtype=torch.long).unsqueeze(0),
        ).squeeze(0).numpy()
    assert np.allclose(a_pad, a_loc, atol=1e-5)


@pytest.mark.parametrize("residual_base", [None, "graph_guided"])
def test_multi_anatomy_cardio_env_samples_and_rolls_out(residual_base: str | None) -> None:
    from cardio_env.benchmark import PATIENT_TRAIN_MODELS, TRAIN_SEEDS
    from cardio_env.graph_rl import MultiAnatomyCardioEnv

    env = MultiAnatomyCardioEnv(
        anatomies=("procedural",) + PATIENT_TRAIN_MODELS,
        seeds=TRAIN_SEEDS,
        frame_invariant=True,
        residual_base=residual_base,
        worker_seed=3,
    )
    seen = set()
    for _ in range(20):
        obs_dict, info = env.reset()
        assert env.observation_space.contains(obs_dict)
        seen.add(info["anatomy"])
    assert len(seen) >= 4
    assert "procedural" in seen or any(m in seen for m in PATIENT_TRAIN_MODELS)

    # Complete one full episode step-by-step
    obs_dict, info = env.reset()
    assert env.observation_space.contains(obs_dict)
    term = trunc = False
    steps = 0
    while not (term or trunc) and steps < 50:
        act = np.array([1.0, 0.0, 0.0], dtype=np.float32) if residual_base is None else np.zeros(3, dtype=np.float32)
        obs_dict, rew, term, trunc, info = env.step(act)
        assert env.observation_space.contains(obs_dict)
        assert np.isfinite(rew)
        steps += 1
    assert steps >= 1


def test_multi_anatomy_targets_follow_each_tree_outlets() -> None:
    """Patient trees must sample their own outlets: 0147 has no d2_tip, 0073 adds d3_tip."""
    from cardio_env.graph_rl import MultiAnatomyCardioEnv

    # Oracle: outlet tip names read by hand from exported_assets/vmr_cohort/*.json.
    expected = {
        "procedural": {"lad_dist_tip", "d1_tip", "d2_tip", "lcx_dist_tip", "om1_tip"},
        "0073_H_CORO_H": {"d1_tip", "d2_tip", "d3_tip", "lad_dist_tip", "lcx_dist_tip", "om1_tip"},
        "0147_H_CORO_SVGD": {"d1_tip", "lad_dist_tip", "lcx_dist_tip", "om1_b1_tip", "om1_tip"},
    }
    env = MultiAnatomyCardioEnv(anatomies=tuple(expected), frame_invariant=True, worker_seed=7)
    for anat, tips in expected.items():
        assert set(env.target_pool(anat)) == tips

    seen: dict[str, set[str]] = {a: set() for a in expected}
    for _ in range(90):
        _, info = env.reset()
        seen[info["anatomy"]].add(str(info["target_tip"]))
    for anat, tips in expected.items():
        assert seen[anat] <= tips
    # Every outlet of the 6-outlet tree is reachable within 90 draws (each tree ~30 draws).
    assert seen["0073_H_CORO_H"] == expected["0073_H_CORO_H"]


def test_gnn_checkpoint_with_numpy_metadata_reloads(tmp_path: Path) -> None:
    """np.float64 metadata (from np.mean) must survive torch.load(weights_only=True)."""
    from cardio_env.graph_rl import (
        GNNPPOConfig,
        build_gnn_actor_critic,
        load_gnn_ppo_checkpoint,
        save_gnn_ppo_checkpoint,
    )

    cfg = GNNPPOConfig()
    path = save_gnn_ppo_checkpoint(
        tmp_path / "m.pt",
        build_gnn_actor_critic(cfg),
        cfg,
        metadata={"tune_pct": np.float64(61.25), "curve": [{"step": np.int64(2048)}]},
    )
    _, _, meta = load_gnn_ppo_checkpoint(path)
    assert meta["tune_pct"] == 61.25 and type(meta["tune_pct"]) is float
    assert meta["curve"] == [{"step": 2048}]
