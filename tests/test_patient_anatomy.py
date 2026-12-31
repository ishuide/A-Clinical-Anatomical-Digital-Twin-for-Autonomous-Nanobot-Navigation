"""
Oracle tests for the SimVascular VMR patient-derived left coronary tree (0066_H_CORO_H).
"""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from cardio_env.digital_env import DigitalVascularEnv
from cardio_env.graph_rl import GNNPPOPlanner, ResidualGNNPlanner, VascularGraphObsWrapper
from cardio_env.gym_env import OUTCOMES, CardioNavEnv, DistributionShiftConfig
from cardio_env.planners import GraphGuidedPlanner


@pytest.fixture(scope="module")
def patient_env() -> DigitalVascularEnv:
    return DigitalVascularEnv(assets_dir="exported_assets", anatomy="patient_vmr", load_trimesh=False)


def test_patient_tree_is_single_root_dag_with_physiological_radii(patient_env: DigitalVascularEnv) -> None:
    g = patient_env.graph
    assert nx.is_directed_acyclic_graph(g)
    roots = [n for n in g.nodes if g.in_degree(n) == 0]
    assert roots == ["root"]
    assert g.number_of_nodes() == 12
    assert g.number_of_edges() == 11
    assert len(patient_env.outlet_nodes) == 6

    for seg in patient_env.segments.values():
        assert seg.length > 0.0
        assert np.all(seg.sub_lengths > 0.0)
        assert float(np.min(seg.local_radii)) >= 0.3e-3
        assert float(np.max(seg.local_radii)) <= 4.0e-3


def test_patient_tree_kirchhoff_flow_conservation(patient_env: DigitalVascularEnv) -> None:
    g = patient_env.graph
    for node in g.nodes:
        in_edges = list(g.in_edges(node, data=True))
        out_edges = list(g.out_edges(node, data=True))
        if in_edges and out_edges:
            q_in = sum(float(d["flow_rate"]) for _, _, d in in_edges)
            q_out = sum(float(d["flow_rate"]) for _, _, d in out_edges)
            assert abs(q_out - q_in) <= 1e-10 * q_in


def test_patient_tree_capsule_sdf_sign_checks(patient_env: DigitalVascularEnv) -> None:
    for seg in patient_env.segments.values():
        mid = len(seg.centerline) // 2
        pt_in = seg.centerline[mid]
        q_in = patient_env.query_geometry(pt_in)
        assert q_in.wall_clearance > 0.0

        # Offset radially by 2.0 * local_radius perpendicular to tangent -> strictly outside lumen
        tan = seg.tangents[min(mid, len(seg.tangents) - 1)]
        helper = np.array([1.0, 0.0, 0.0]) if abs(tan[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        ortho = np.cross(tan, helper)
        ortho /= np.linalg.norm(ortho)
        pt_out = pt_in + 2.0 * seg.local_radii[mid] * ortho
        q_out = patient_env.query_geometry(pt_out)
        assert q_out.wall_clearance < 0.0


def test_patient_tree_junctions_non_retrograde(patient_env: DigitalVascularEnv) -> None:
    g = patient_env.graph
    for u, _v, d in g.edges(data=True):
        seg = patient_env.segments[d["id"]]
        c = seg.centerline
        d01 = c[1] - c[0]
        d03 = c[min(3, len(c) - 1)] - c[0]
        d12 = c[2] - c[1]
        assert float(np.dot(d01, d03)) > 0.0
        cos_turn = float(np.dot(d01, d12)) / (float(np.linalg.norm(d01)) * float(np.linalg.norm(d12)))
        assert cos_turn > -0.5  # strictly less than 120 deg turn at vertex 1
        for _, _, pd in g.in_edges(u, data=True):
            p_seg = patient_env.segments[pd["id"]]
            t_par = p_seg.centerline[-1] - p_seg.centerline[-2]
            assert float(np.dot(d01, t_par)) > 0.0


def test_patient_tree_cardionav_and_graph_wrapper_rollout() -> None:
    env = CardioNavEnv(anatomy="patient_vmr", load_trimesh=False)
    wrapped = VascularGraphObsWrapper(env)
    g_obs, info = wrapped.reset(seed=1000, options={"target_tip": "om2_tip"})
    assert g_obs["obs"].shape == (16,)
    assert g_obs["node_x"].shape == (12, 6)
    assert g_obs["edge_index"].shape == (2, 22)
    assert g_obs["edge_attr"].shape == (22, 4)

    # Complete an episode with GraphGuidedPlanner and verify zero-shot RL planners run cleanly
    shift = DistributionShiftConfig(flow_scale=0.02)
    for planner in (
        GraphGuidedPlanner(),
        ResidualGNNPlanner(Path("checkpoints/ppo_residual_gnn_balloon.pt")),
        GNNPPOPlanner(Path("checkpoints/ppo_bc_gnn_balloon.pt")),
    ):
        obs, info = env.reset(seed=1000, options={"target_tip": "d1_tip", "shift_cfg": shift})
        planner.reset(env, "d1_tip")
        term = trunc = False
        steps = 0
        while not (term or trunc):
            act = planner.act(obs, info)
            assert act.shape == (3,) and float(np.linalg.norm(act)) <= 1.0 + 1e-6
            obs, _, term, trunc, info = env.step(act)
            steps += 1
        assert steps >= 1 and info["outcome"] in OUTCOMES
