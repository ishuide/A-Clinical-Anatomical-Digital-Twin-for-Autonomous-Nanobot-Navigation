"""
digital_env.py (Phase 2: Digital Vascular Environment)
======================================================
Converts Blender-exported geometry (`coronary_topology.json` + `coronary_lumen.stl`)
into a structured, navigable vascular network G=(V, E) with:
  - Continuous arc-length spline segments and local vessel radii R(s)
  - Integrated Hagen-Poiseuille hydraulic resistance R_hyd ~ integral(r(s)^-4 ds)
  - Recursive bifurcation flow splitting (Q_parent = sum Q_children)
  - Nodal pressures P(s) from root ostium to distal coronary tips
  - Fast analytical wall-clearance queries + optional Trimesh exact containment
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
import trimesh


@dataclass(frozen=True)
class VascularSegment:
    """Continuous geometric & hydraulic representation of one vessel edge."""

    edge_id: str
    u: str
    v: str
    centerline: np.ndarray        # (N, 3) meters
    local_radii: np.ndarray       # (N,) meters
    tangents: np.ndarray          # (N-1, 3) unit vectors along sub-segments
    sub_lengths: np.ndarray       # (N-1,) sub-segment lengths
    arc_s: np.ndarray             # (N,) cumulative arc length (m)
    length: float                 # total arc length (m)
    has_stenosis: bool
    hydraulic_resistance: float   # Pa * s / m^3
    flow_rate: float = 0.0        # m^3 / s
    p_start_pa: float = 0.0       # Pa at node u
    p_end_pa: float = 0.0         # Pa at node v


@dataclass(frozen=True)
class GeometryQuery:
    """Result of querying a 3D point against the vascular network."""

    segment_id: str
    sub_idx: int
    t_local: float                # interpolation fraction in [0, 1] along sub-segment
    s_arc: float                  # cumulative arc length along segment (m)
    centerline_point: np.ndarray  # closest point on centerline (3,)
    tangent: np.ndarray           # unit flow direction at closest point (3,)
    local_radius: float           # R(s) in meters
    radial_vector: np.ndarray     # pos - centerline_point (3,)
    radial_distance: float        # ||radial_vector|| (m)
    normalized_radius: float      # radial_distance / R(s)
    wall_clearance: float         # R(s) - radial_distance (m; < 0 means outside tube)
    pressure_pa: float            # interpolated hydrostatic blood pressure (Pa)


class DigitalVascularEnv:
    """
    Phase 2 structured vascular network combining NetworkX graph topology,
    continuous spline kinematics, hydraulic tree flow/pressure, and Trimesh collision.
    """

    MMHG_TO_PA = 133.322368

    def __init__(
        self,
        assets_dir: str | Path,
        blood_viscosity: float = 0.0035,   # Pa*s (3.5 mPa*s)
        inlet_mean_speed: float = 0.25,   # m/s in root LMCA
        inlet_pressure_mmhg: float = 100.0,
        load_trimesh: bool = True,
    ) -> None:
        self.assets_dir = Path(assets_dir)
        self.blood_viscosity = float(blood_viscosity)
        self.inlet_mean_speed = float(inlet_mean_speed)
        self.inlet_pressure_pa = float(inlet_pressure_mmhg) * self.MMHG_TO_PA

        topo_path = self.assets_dir / "coronary_topology.json"
        stl_path = self.assets_dir / "coronary_lumen.stl"
        heart_path = self.assets_dir / "heart_myocardium.stl"

        if not topo_path.exists():
            raise FileNotFoundError(f"Missing vascular topology: {topo_path}")
        self.topology: dict = json.loads(topo_path.read_text(encoding="utf-8"))

        self.lumen_mesh: trimesh.Trimesh | None = None
        if load_trimesh and stl_path.exists():
            self.lumen_mesh = trimesh.load(stl_path, force="mesh")
        self.heart_stl_path: Path | None = heart_path if heart_path.exists() else None
        self.lumen_stl_path: Path = stl_path

        self.graph: nx.DiGraph = nx.DiGraph(units=self.topology.get("units", "meters"))
        self.segments: dict[str, VascularSegment] = {}
        self._build_graph_and_hydraulics()

    def _compute_segment_resistance(self, radii: np.ndarray, sub_lengths: np.ndarray) -> float:
        """
        Integrate Hagen-Poiseuille resistance across sub-segments:
            R_hyd = sum_i (8 * mu * dL_i) / (pi * r_i^4)
        Captures stenosis resistance spike accurately.
        """
        r_mid = 0.5 * (radii[:-1] + radii[1:])
        return float(np.sum((8.0 * self.blood_viscosity * sub_lengths) / (math.pi * (r_mid**4))))

    def _build_graph_and_hydraulics(self) -> None:
        """Construct NetworkX DiGraph and solve steady Poiseuille tree flows & pressures."""
        for node_id, attrs in self.topology["nodes"].items():
            self.graph.add_node(
                node_id,
                pos=np.asarray(attrs["pos"], dtype=np.float64),
                type=attrs["type"],
            )

        raw_segments: dict[str, VascularSegment] = {}
        for edge in self.topology["edges"]:
            cl = np.asarray(edge["centerline"], dtype=np.float64)
            radii = np.asarray(edge["local_radii"], dtype=np.float64)
            diffs = np.diff(cl, axis=0)
            sub_lengths = np.linalg.norm(diffs, axis=1)
            tangents = diffs / np.maximum(sub_lengths[:, None], 1e-12)
            arc_s = np.concatenate([[0.0], np.cumsum(sub_lengths)])
            total_len = float(arc_s[-1])
            r_hyd = self._compute_segment_resistance(radii, sub_lengths)

            seg = VascularSegment(
                edge_id=edge["id"],
                u=edge["u"],
                v=edge["v"],
                centerline=cl,
                local_radii=radii,
                tangents=tangents,
                sub_lengths=sub_lengths,
                arc_s=arc_s,
                length=total_len,
                has_stenosis=bool(edge.get("has_stenosis", False)),
                hydraulic_resistance=r_hyd,
            )
            raw_segments[edge["id"]] = seg
            self.graph.add_edge(
                edge["u"],
                edge["v"],
                id=edge["id"],
                radius=float(edge["radius"]),
                length=total_len,
                resistance=r_hyd,
                conductance=1.0 / r_hyd,
            )

        # Compute equivalent subtree conductance bottom-up so bifurcations split Q
        # proportionally to total downstream parallel+series conductance
        equiv_cond: dict[str, float] = {}
        for node in reversed(list(nx.topological_sort(self.graph))):
            out_edges = list(self.graph.out_edges(node, data=True))
            if not out_edges:
                # Distal microvascular bed reference conductance (matched to distal radius)
                in_edges = list(self.graph.in_edges(node, data=True))
                r_tip = raw_segments[in_edges[0][2]["id"]].local_radii[-1] if in_edges else 1e-3
                # Terminal resistance proportional to 1 / r_tip^3 (Murray scaling)
                equiv_cond[node] = (r_tip**3) / (self.blood_viscosity * 80.0)
            else:
                total_g = 0.0
                for _, v, d in out_edges:
                    # Series combination of edge resistance + downstream subtree resistance
                    r_series = d["resistance"] + 1.0 / equiv_cond[v]
                    total_g += 1.0 / r_series
                equiv_cond[node] = total_g

        # Propagate volumetric flow Q and pressure P top-down from root
        root_edge_id = list(self.graph.out_edges("root", data=True))[0][2]["id"]
        r_root = raw_segments[root_edge_id].local_radii[0]
        q_total = self.inlet_mean_speed * math.pi * (r_root**2)

        node_pressure: dict[str, float] = {"root": self.inlet_pressure_pa}

        def _propagate(u: str, q_in: float) -> None:
            out_edges = list(self.graph.out_edges(u, data=True))
            if not out_edges:
                return
            branch_g = []
            for _, v, d in out_edges:
                g_branch = 1.0 / (d["resistance"] + 1.0 / equiv_cond[v])
                branch_g.append((v, d, g_branch))
            g_sum = sum(item[2] for item in branch_g)

            for v, d, g_branch in branch_g:
                q_branch = q_in * (g_branch / g_sum)
                base = raw_segments[d["id"]]
                p_u = node_pressure[u]
                p_v = p_u - q_branch * base.hydraulic_resistance
                node_pressure[v] = p_v

                self.segments[d["id"]] = VascularSegment(
                    edge_id=base.edge_id,
                    u=base.u,
                    v=base.v,
                    centerline=base.centerline,
                    local_radii=base.local_radii,
                    tangents=base.tangents,
                    sub_lengths=base.sub_lengths,
                    arc_s=base.arc_s,
                    length=base.length,
                    has_stenosis=base.has_stenosis,
                    hydraulic_resistance=base.hydraulic_resistance,
                    flow_rate=q_branch,
                    p_start_pa=p_u,
                    p_end_pa=p_v,
                )
                self.graph.edges[u, v]["flow_rate"] = q_branch
                self.graph.edges[u, v]["delta_p_pa"] = p_u - p_v
                self.graph.nodes[v]["pressure_mmhg"] = p_v / self.MMHG_TO_PA
                _propagate(v, q_branch)

        self.graph.nodes["root"]["pressure_mmhg"] = self.inlet_pressure_pa / self.MMHG_TO_PA
        _propagate("root", q_total)

        # Build contiguous lookup arrays for fast vectorized query_geometry()
        self._build_query_index()

    def _build_query_index(self) -> None:
        """Flatten all sub-segments across the tree for fast vectorized projection."""
        p0_list, p1_list, seg_id_list, sub_idx_list = [], [], [], []
        for seg_id, seg in self.segments.items():
            n_sub = len(seg.sub_lengths)
            p0_list.append(seg.centerline[:-1])
            p1_list.append(seg.centerline[1:])
            seg_id_list.extend([seg_id] * n_sub)
            sub_idx_list.extend(range(n_sub))

        self._q_p0 = np.vstack(p0_list)
        self._q_p1 = np.vstack(p1_list)
        self._q_vec = self._q_p1 - self._q_p0
        self._q_len_sq = np.sum(self._q_vec**2, axis=1)
        self._q_seg_ids = seg_id_list
        self._q_sub_idx = np.asarray(sub_idx_list, dtype=np.int64)

    def query_geometry(self, pos: np.ndarray) -> GeometryQuery:
        """Find nearest centerline projection, local radius, tangent, pressure & wall clearance."""
        pt = np.asarray(pos, dtype=np.float64).reshape(3)
        rel = pt[None, :] - self._q_p0
        t_all = np.clip(np.sum(rel * self._q_vec, axis=1) / np.maximum(self._q_len_sq, 1e-18), 0.0, 1.0)
        proj_all = self._q_p0 + t_all[:, None] * self._q_vec
        dist_sq = np.sum((pt[None, :] - proj_all) ** 2, axis=1)

        best = int(np.argmin(dist_sq))
        seg_id = self._q_seg_ids[best]
        sub_idx = int(self._q_sub_idx[best])
        t_loc = float(t_all[best])
        seg = self.segments[seg_id]

        cl_pt = proj_all[best]
        r_loc = float((1.0 - t_loc) * seg.local_radii[sub_idx] + t_loc * seg.local_radii[sub_idx + 1])
        s_arc = float((1.0 - t_loc) * seg.arc_s[sub_idx] + t_loc * seg.arc_s[sub_idx + 1])
        frac_arc = s_arc / max(seg.length, 1e-12)
        pressure_pa = float((1.0 - frac_arc) * seg.p_start_pa + frac_arc * seg.p_end_pa)

        # Smooth tangent interpolation across sub-segment
        tangent = seg.tangents[sub_idx]
        radial_vec = pt - cl_pt
        radial_dist = float(np.linalg.norm(radial_vec))

        return GeometryQuery(
            segment_id=seg_id,
            sub_idx=sub_idx,
            t_local=t_loc,
            s_arc=s_arc,
            centerline_point=cl_pt,
            tangent=tangent,
            local_radius=r_loc,
            radial_vector=radial_vec,
            radial_distance=radial_dist,
            normalized_radius=radial_dist / max(r_loc, 1e-12),
            wall_clearance=r_loc - radial_dist,
            pressure_pa=pressure_pa,
        )

    def shortest_node_path(self, source: str, target: str) -> list[str]:
        """Return shortest topological path in G=(V, E) weighted by vessel length."""
        return nx.shortest_path(self.graph, source=source, target=target, weight="length")

    def path_waypoints(self, source: str, target: str, stride: int = 3) -> np.ndarray:
        """Extract ordered 3D centerline waypoints from source node to target node."""
        node_path = self.shortest_node_path(source, target)
        pts = []
        for u, v in zip(node_path[:-1], node_path[1:]):
            seg_id = self.graph.edges[u, v]["id"]
            cl = self.segments[seg_id].centerline
            pts.append(cl[::stride])
            pts.append(cl[-1:])
        return np.vstack(pts)

    def is_inside_lumen_exact(self, points: np.ndarray) -> np.ndarray:
        """Exact Trimesh ray-containment check against the exported STL lumen."""
        if self.lumen_mesh is None:
            raise RuntimeError("Trimesh lumen_mesh was not loaded.")
        pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
        return self.lumen_mesh.contains(pts)
