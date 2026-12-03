"""Shared fixtures: the exported coronary twin and small synthetic vessel trees with exact geometry."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cardio_env import CardioNavEnv, DigitalVascularEnv

ASSETS_DIR = Path(__file__).resolve().parent.parent / "exported_assets"


def _edge(edge_id: str, u: str, v: str, p0, p1, r0: float, r1: float, n: int = 41) -> dict:
    s = np.linspace(0.0, 1.0, n)
    cl = (1.0 - s)[:, None] * np.asarray(p0, float) + s[:, None] * np.asarray(p1, float)
    radii = (1.0 - s) * r0 + s * r1
    return {
        "id": edge_id,
        "u": u,
        "v": v,
        "centerline": cl.tolist(),
        "local_radii": radii.tolist(),
        "radius": r0,
        "has_stenosis": False,
    }


def write_topology(dir_path: Path, nodes: dict, edges: list[dict]) -> Path:
    dir_path.mkdir(parents=True, exist_ok=True)
    (dir_path / "coronary_topology.json").write_text(
        json.dumps({"units": "meters", "nodes": nodes, "edges": edges}), encoding="utf-8"
    )
    return dir_path


@pytest.fixture
def straight_tube_dir(tmp_path: Path) -> Path:
    """Single 40 mm straight tube of constant radius 1 mm along +x."""
    nodes = {"root": {"pos": [0, 0, 0], "type": "inlet"}, "tip": {"pos": [0.04, 0, 0], "type": "outlet"}}
    return write_topology(tmp_path / "straight", nodes, [_edge("T", "root", "tip", [0, 0, 0], [0.04, 0, 0], 1e-3, 1e-3)])


@pytest.fixture
def tapered_tube_dir(tmp_path: Path) -> Path:
    """Single 40 mm tube tapering linearly from 1.0 mm to 0.5 mm radius."""
    nodes = {"root": {"pos": [0, 0, 0], "type": "inlet"}, "tip": {"pos": [0.04, 0, 0], "type": "outlet"}}
    return write_topology(tmp_path / "taper", nodes, [_edge("T", "root", "tip", [0, 0, 0], [0.04, 0, 0], 1e-3, 0.5e-3)])


@pytest.fixture
def y_bifurcation_dir(tmp_path: Path) -> Path:
    """Parent P (R 1.5 mm, 20 mm along +x) splitting symmetrically into A (+y) and B (-y), R 1.0 mm."""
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
        _edge("B", "j", "b", j, [0.035, -0.01, 0.0], 1.0e-3, 1.0e-3),
    ]
    return write_topology(tmp_path / "y", nodes, edges)


@pytest.fixture(scope="session")
def twin() -> DigitalVascularEnv:
    return DigitalVascularEnv(ASSETS_DIR, load_trimesh=False)


@pytest.fixture
def nav_env() -> CardioNavEnv:
    return CardioNavEnv(assets_dir=ASSETS_DIR)
