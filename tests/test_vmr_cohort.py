"""
Oracle tests for the multi-patient SimVascular VMR coronary cohort and train/eval split.
"""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from cardio_env import PATIENT_EVAL_MODELS, PATIENT_TRAIN_MODELS
from cardio_env.digital_env import DigitalVascularEnv
from cardio_env.gym_env import CardioNavEnv

COHORT_DIR = Path("exported_assets/vmr_cohort")
ALL_COHORT_MODELS = PATIENT_TRAIN_MODELS + PATIENT_EVAL_MODELS


def test_patient_cohort_split_disjoint_and_matches_manifest() -> None:
    s_train = set(PATIENT_TRAIN_MODELS)
    s_eval = set(PATIENT_EVAL_MODELS)
    assert len(PATIENT_TRAIN_MODELS) >= 5
    assert "0066_H_CORO_H" in s_eval
    assert "0076_H_CORO_CAD" in s_eval
    assert s_train.isdisjoint(s_eval)

    manifest = json.loads((COHORT_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert tuple(manifest["patient_train_models"]) == PATIENT_TRAIN_MODELS
    assert tuple(manifest["patient_eval_models"]) == PATIENT_EVAL_MODELS
    assert len(manifest["models"]) == len(ALL_COHORT_MODELS)


@pytest.mark.parametrize("model_id", ALL_COHORT_MODELS)
def test_cohort_tree_physics_and_cardionav_step(model_id: str) -> None:
    topo_path = COHORT_DIR / f"{model_id}.json"
    assert topo_path.exists(), f"Missing cohort JSON: {topo_path}"

    de = DigitalVascularEnv(assets_dir="exported_assets", topology_path=topo_path, load_trimesh=False)
    g = de.graph
    assert nx.is_directed_acyclic_graph(g)
    assert [n for n in g.nodes if g.in_degree(n) == 0] == ["root"]
    assert len(de.outlet_nodes) >= 5

    # Physiological radii, non-retrograde junctions, and Kirchhoff conservation.
    for _u, _v, d in g.edges(data=True):
        seg = de.segments[d["id"]]
        assert seg.length > 0.0
        assert float(np.min(seg.local_radii)) >= 0.3e-3
        assert float(np.max(seg.local_radii)) <= 4.5e-3
        c = seg.centerline
        d01 = c[1] - c[0]
        d03 = c[min(3, len(c) - 1)] - c[0]
        d12 = c[2] - c[1]
        assert float(np.dot(d01, d03)) > 0.0
        cos_turn = float(np.dot(d01, d12)) / (float(np.linalg.norm(d01)) * float(np.linalg.norm(d12)))
        assert cos_turn > -0.5

    for node in g.nodes:
        ie = list(g.in_edges(node, data=True))
        oe = list(g.out_edges(node, data=True))
        if ie and oe:
            q_in = sum(float(d["flow_rate"]) for _, _, d in ie)
            q_out = sum(float(d["flow_rate"]) for _, _, d in oe)
            assert abs(q_out - q_in) <= 1e-10 * q_in

    env = CardioNavEnv(topology_path=topo_path, target_tip=de.outlet_nodes[0], load_trimesh=False)
    obs, info = env.reset(seed=0)
    assert obs.shape == (CardioNavEnv.OBS_DIM,)
    obs2, reward, term, trunc, info2 = env.step(np.zeros(3, dtype=np.float32))
    assert obs2.shape == (CardioNavEnv.OBS_DIM,)
    assert np.isfinite(reward) and np.all(np.isfinite(info2["pos"]))
    assert isinstance(term, bool) and isinstance(trunc, bool)
