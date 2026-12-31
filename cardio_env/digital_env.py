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
    cum_resistance_frac: np.ndarray | None = None  # (N,) cumulative normalized hydraulic resistance [0, 1]
    vertex_tangents: np.ndarray | None = None      # (N, 3) smoothed unit tangents per vertex
    dean_kappa: np.ndarray | None = None           # (M,) precomputed centerline curvature (1/m)
    dean_e_out: np.ndarray | None = None           # (M, 3) precomputed outward bend unit vector
    dean_e_perp: np.ndarray | None = None          # (M, 3) precomputed tangent x dean_e_out unit vector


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
    # Resting LMCA mean speed of the calibrated procedural tree (README: 250 mm/s, ~240 mL/min).
    DEFAULT_INLET_MEAN_SPEED = 0.25
    # Resting left-coronary inflow shared by every patient (VMR) tree: the procedural calibration,
    # 0.25 m/s through its 2.25 mm inlet radius = 3.98 mL/s. Patient trees used to scale inflow
    # with their own inlet area, which gave Kawasaki aneurysm inlets (r ~ 4.2 mm) ~14 mL/s and
    # m/s-scale branch speeds; inflow is set by the myocardial demand, not the ostium width.
    RESTING_PATIENT_INFLOW_M3S = DEFAULT_INLET_MEAN_SPEED * math.pi * 0.00225**2

    def __init__(
        self,
        assets_dir: str | Path,
        blood_viscosity: float = 0.0035,   # Pa*s (3.5 mPa*s)
        inlet_mean_speed: float | None = None,   # m/s at the root inlet; None = anatomy default
        inlet_pressure_mmhg: float = 100.0,
        load_trimesh: bool = True,
        anatomy: str = "procedural",
        topology_path: str | Path | None = None,
        inflow_mode: str = "legacy",
        enable_bypass_grafts: bool | None = None,
        nodal_graft_inflows_m3s: dict[str, float] | None = None,
        surface_mesh_path: str | Path | None = None,
    ) -> None:
        if inflow_mode not in ("legacy", "clinical_realistic"):
            raise ValueError(
                f"Unsupported inflow_mode '{inflow_mode}'; expected 'legacy' or 'clinical_realistic'"
            )
        self.assets_dir = Path(assets_dir)
        self.anatomy = anatomy
        self.inflow_mode = inflow_mode
        self.blood_viscosity = float(blood_viscosity)
        self.inlet_pressure_pa = float(inlet_pressure_mmhg) * self.MMHG_TO_PA

        if topology_path is not None:
            topo_path = Path(topology_path)
        elif anatomy == "procedural":
            topo_path = self.assets_dir / "coronary_topology.json"
        elif anatomy == "patient_vmr":
            topo_path = self.assets_dir / "patient_vmr_coronary_topology.json"
        else:
            raise ValueError(f"Unsupported anatomy '{anatomy}'; expected 'procedural' or 'patient_vmr'")
        self.topology_path = topo_path
        stl_path = self._resolve_lumen_stl_path(surface_mesh_path)
        heart_path = self.assets_dir / "heart_myocardium.stl"

        if not topo_path.exists():
            raise FileNotFoundError(f"Missing vascular topology: {topo_path}")
        self.topology: dict = json.loads(topo_path.read_text(encoding="utf-8"))
        self.clinical_root_flow_fraction: float = 1.0
        use_grafts = (inflow_mode == "clinical_realistic") if enable_bypass_grafts is None else bool(enable_bypass_grafts)
        self._base_graft_inflows_m3s: dict[str, float] = (
            dict(nodal_graft_inflows_m3s)
            if nodal_graft_inflows_m3s is not None
            else (self._resolve_cohort_graft_inflows() if use_grafts else {})
        )
        self.nodal_graft_inflows_m3s: dict[str, float] = dict(self._base_graft_inflows_m3s)
        if inlet_mean_speed is None:
            inlet_mean_speed = self._compute_default_inlet_speed()
        self.inlet_mean_speed = float(inlet_mean_speed)
        self._ref_inlet_mean_speed = self.inlet_mean_speed

        self.lumen_mesh: trimesh.Trimesh | None = None
        if load_trimesh and stl_path is not None and stl_path.exists():
            self.lumen_mesh = trimesh.load(stl_path, force="mesh")
        self.heart_stl_path: Path | None = heart_path if heart_path.exists() else None
        self.lumen_stl_path: Path = stl_path if stl_path is not None else (self.assets_dir / "coronary_lumen.stl")
        self._vtk_sdf = None
        if surface_mesh_path is not None and stl_path is not None and stl_path.exists():
            self._init_surface_sdf(stl_path)
        elif load_trimesh and stl_path is not None and stl_path.exists() and self.lumen_mesh is not None and self.lumen_mesh.is_watertight:
            self._init_surface_sdf(stl_path)

        self.graph: nx.DiGraph = nx.DiGraph(units=self.topology.get("units", "meters"))
        self.segments: dict[str, VascularSegment] = {}
        self._build_graph_and_hydraulics()

    def _resolve_lumen_stl_path(self, surface_mesh_path: str | Path | None) -> Path | None:
        if surface_mesh_path is not None:
            return Path(surface_mesh_path)
        if self.anatomy == "procedural" and self.topology_path == self.assets_dir / "coronary_topology.json":
            return self.assets_dir / "coronary_lumen.stl"
        stem = self.topology_path.stem
        if self.anatomy == "patient_vmr" and stem in ("patient_vmr_coronary_topology", "0066_H_CORO_H"):
            cand = self.assets_dir / "patient_vmr_0066_lumen.stl"
            if cand.exists():
                return cand
        return None

    def _init_surface_sdf(self, stl_path: Path) -> None:
        """Build an exact VTK implicit signed-distance field (< 0 inside lumen, > 0 outside)."""
        import pyvista as pv
        import vtk

        poly = pv.read(stl_path).triangulate().clean()
        poly = poly.compute_normals(auto_orient_normals=True, consistent_normals=True)
        sdf = vtk.vtkImplicitPolyDataDistance()
        sdf.SetInput(poly)
        self._vtk_sdf = sdf

    @property
    def has_surface_sdf(self) -> bool:
        return self._vtk_sdf is not None

    def surface_signed_distance(self, pos: np.ndarray) -> tuple[float, np.ndarray]:
        """Return `(signed_distance_m, outward_unit_normal)` against the watertight CT lumen mesh."""
        if self._vtk_sdf is None:
            raise RuntimeError("No watertight surface SDF loaded on DigitalVascularEnv.")
        p = [float(pos[0]), float(pos[1]), float(pos[2])]
        d = float(self._vtk_sdf.EvaluateFunction(p))
        grad = [0.0, 0.0, 0.0]
        self._vtk_sdf.EvaluateGradient(p, grad)
        g = np.asarray(grad, dtype=np.float64)
        nrm = float(np.linalg.norm(g))
        if nrm > 1e-15:
            g /= nrm
        return d, g

    def _model_id_from_topology(self) -> str | None:
        src = str(self.topology.get("source") or "")
        for tok in src.split():
            if "_H_CORO_" in tok:
                return tok.strip("(),.;")
        if "_H_CORO_" in self.topology_path.stem:
            return self.topology_path.stem
        if self.topology_path.stem == "patient_vmr_coronary_topology":
            return "0066_H_CORO_H"
        return None

    def _load_cohort_inlet_meta(self) -> dict | None:
        mid = self._model_id_from_topology()
        if mid is None:
            return None
        meta_path = self.assets_dir / "vmr_cohort" / "graft_and_inlet_metadata.json"
        if not meta_path.exists():
            return None
        all_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return all_meta.get(mid)

    def _resolve_cohort_graft_inflows(self) -> dict[str, float]:
        """Compute physiological bypass-graft inflows (m^3/s) from segmented graft lumen radii."""
        from cardio_env.clinical_bc import (
            CLINICAL_RESTING_LCA_INFLOW_M3S,
            PHYSIOLOGICAL_ROOT_WSS_PA,
        )

        meta = self._load_cohort_inlet_meta()
        if not meta or not meta.get("bypass_grafts"):
            return {}
        edges_by_id = {e["id"]: e for e in self.topology["edges"]}
        nodes_dict = self.topology["nodes"]
        inflows: dict[str, float] = {}
        for g in meta["bypass_grafts"]:
            eid = g["closest_edge_id"]
            if eid in edges_by_id:
                edge = edges_by_id[eid]
                # If the landing edge terminates at a distal outlet, inject at its upstream junction
                # u so graft flow perfuses the distal vessel rather than exiting directly at v.
                target_node = edge["u"] if nodes_dict.get(edge["v"], {}).get("type") == "outlet" else edge["v"]
            else:
                target_node = g["closest_node_id"]
            if target_node == "root" or target_node not in nodes_dict:
                continue
            r_dist_m = float(g["distal_radius_mm"]) * 1.0e-3
            # Murray physiological shear flow for the distal anastomosis lumen, capped to 45% of LCA flow
            q_graft = min(
                (PHYSIOLOGICAL_ROOT_WSS_PA * math.pi * (r_dist_m**3)) / (4.0 * self.blood_viscosity),
                0.45 * CLINICAL_RESTING_LCA_INFLOW_M3S,
            )
            inflows[target_node] = inflows.get(target_node, 0.0) + float(q_graft)
        return inflows

    def _compute_default_inlet_speed(self) -> float:
        if self.inflow_mode == "legacy":
            return self._default_inlet_mean_speed(self.topology)
        from cardio_env.clinical_bc import (
            CLINICAL_RESTING_LCA_INFLOW_M3S,
            PHYSIOLOGICAL_ROOT_WSS_PA,
        )

        if not str(self.topology.get("source") or "").startswith("NIH SimVascular VMR"):
            return self.DEFAULT_INLET_MEAN_SPEED
        root_edge = next(e for e in self.topology["edges"] if e["u"] == "root")
        r_in = float(root_edge["local_radii"][0])
        q_target = CLINICAL_RESTING_LCA_INFLOW_M3S
        meta = self._load_cohort_inlet_meta()
        if meta and meta.get("ostium_truncated"):
            # Ostium & proximal LMCA were not segmented (e.g. 0076_H_CORO_CAD, r = 1.13 mm):
            # cap native inflow at physiological wall shear stress (~1.5 Pa) instead of forcing
            # full ostial LCA flow through a narrow mid-vessel cross-section.
            q_murray = (PHYSIOLOGICAL_ROOT_WSS_PA * math.pi * (r_in**3)) / (4.0 * self.blood_viscosity)
            q_eff = min(q_target, q_murray)
            self.clinical_root_flow_fraction = float(q_eff / q_target)
            q_target = q_eff
        return float(q_target / (math.pi * (r_in**2)))

    @classmethod
    def _default_inlet_mean_speed(cls, topology: dict) -> float:
        """Procedural / synthetic trees: 0.25 m/s. Patient (VMR) trees: speed giving the shared resting inflow."""
        if not str(topology.get("source") or "").startswith("NIH SimVascular VMR"):
            return cls.DEFAULT_INLET_MEAN_SPEED
        root_edge = next(e for e in topology["edges"] if e["u"] == "root")
        r_in = float(root_edge["local_radii"][0])
        return cls.RESTING_PATIENT_INFLOW_M3S / (math.pi * r_in**2)

    def _compute_segment_resistance_profile(
        self, radii: np.ndarray, sub_lengths: np.ndarray
    ) -> tuple[float, np.ndarray]:
        """
        Integrate Hagen-Poiseuille resistance across sub-segments:
            R_hyd = sum_i (8 * mu * dL_i) / (pi * r_i^4)
        Returns total hydraulic resistance and normalized cumulative resistance profile in [0, 1].
        """
        r_mid = 0.5 * (radii[:-1] + radii[1:])
        if np.any(r_mid <= 0.0):
            raise ValueError("Segment local_radii must be strictly positive.")
        if np.any(sub_lengths <= 0.0):
            raise ValueError("Segment centerline sub-segment lengths must be strictly positive.")
        step_r = (8.0 * self.blood_viscosity * sub_lengths) / (math.pi * (r_mid**4))
        total_r = float(np.sum(step_r))
        cum_r = np.concatenate([[0.0], np.cumsum(step_r)]) / max(total_r, 1e-18)
        return total_r, cum_r

    @staticmethod
    def _compute_vertex_tangents(tangents: np.ndarray) -> np.ndarray:
        """Compute smooth unit tangents at each centerline vertex from adjacent sub-segments."""
        n_verts = len(tangents) + 1
        v_tan = np.zeros((n_verts, 3), dtype=np.float64)
        v_tan[0] = tangents[0]
        v_tan[-1] = tangents[-1]
        if n_verts > 2:
            blended = tangents[:-1] + tangents[1:]
            norms = np.linalg.norm(blended, axis=1, keepdims=True)
            v_tan[1:-1] = blended / np.maximum(norms, 1e-12)
        return v_tan

    @staticmethod
    def _precompute_dean_frames(
        tangents: np.ndarray, v_tangents: np.ndarray, sub_lengths: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Precompute per-subsegment curvature magnitude and unit bend-outward direction."""
        n_sub = len(sub_lengths)
        kappa_arr = np.zeros(n_sub, dtype=np.float64)
        e_out_arr = np.zeros((n_sub, 3), dtype=np.float64)
        e_perp_arr = np.zeros((n_sub, 3), dtype=np.float64)
        ds = np.maximum(sub_lengths, 1e-12)
        kappa_vecs = (v_tangents[1:] - v_tangents[:-1]) / ds[:, None]
        kappas = np.linalg.norm(kappa_vecs, axis=1)
        for i in range(n_sub):
            k = float(kappas[i])
            if k <= 1e-12:
                continue
            k_out = -kappa_vecs[i] / k
            tan = tangents[i]
            kappa_arr[i] = k
            e_out_arr[i] = k_out
            e_perp_arr[i] = np.cross(tan, k_out)
        return kappa_arr, e_out_arr, e_perp_arr

    def set_blood_viscosity(self, blood_viscosity: float) -> None:
        """Update blood viscosity (Pa*s) and re-solve tree hydraulics without reloading meshes."""
        self.set_hydraulics(blood_viscosity=blood_viscosity)

    def set_hydraulics(
        self,
        blood_viscosity: float | None = None,
        inlet_mean_speed: float | None = None,
    ) -> None:
        """
        Update blood viscosity (Pa*s) and/or root inlet mean speed (m/s) and re-solve the tree.

        Scaling `inlet_mean_speed` models proximal balloon occlusion (flow << rest) or
        hyperemia (flow > rest) while keeping the conductance-based branch split unchanged.
        """
        visc = self.blood_viscosity if blood_viscosity is None else float(blood_viscosity)
        speed = self.inlet_mean_speed if inlet_mean_speed is None else float(inlet_mean_speed)
        if not (math.isfinite(visc) and visc > 0.0):
            raise ValueError(f"blood_viscosity must be positive and finite, got {visc}")
        if not (math.isfinite(speed) and speed > 0.0):
            raise ValueError(f"inlet_mean_speed must be positive and finite, got {speed}")
        if abs(visc - self.blood_viscosity) <= 1e-15 and abs(speed - self.inlet_mean_speed) <= 1e-15:
            return
        self.blood_viscosity = visc
        self.inlet_mean_speed = speed
        if self._base_graft_inflows_m3s:
            scale = speed / max(self._ref_inlet_mean_speed, 1e-18)
            self.nodal_graft_inflows_m3s = {
                k: v * scale for k, v in self._base_graft_inflows_m3s.items()
            }
        self._solve_hydraulics()

    @property
    def outlet_nodes(self) -> list[str]:
        """Distal outlet nodes (out-degree 0), in topology order."""
        return [n for n in self.graph.nodes if self.graph.out_degree(n) == 0]

    def inlet_segment_id(self) -> str:
        """Edge id of the single vessel leaving the root ostium."""
        return str(next(iter(self.graph.out_edges("root", data=True)))[2]["id"])

    def terminal_outlet_of(self, segment_id: str) -> str | None:
        """Return the outlet node a segment drains into, or None if the segment ends at a junction."""
        seg = self.segments[segment_id]
        return seg.v if self.graph.out_degree(seg.v) == 0 else None

    def _build_graph_and_hydraulics(self) -> None:
        """Construct NetworkX DiGraph and solve steady Poiseuille tree flows & pressures."""
        for node_id, attrs in self.topology["nodes"].items():
            self.graph.add_node(
                node_id,
                pos=np.asarray(attrs["pos"], dtype=np.float64),
                type=attrs["type"],
            )

        if "root" not in self.graph.nodes:
            raise ValueError("Vascular topology must contain a 'root' node.")

        self._raw_segments: dict[str, VascularSegment] = {}
        for edge in self.topology["edges"]:
            cl = np.asarray(edge["centerline"], dtype=np.float64)
            radii = np.asarray(edge["local_radii"], dtype=np.float64)
            diffs = np.diff(cl, axis=0)
            sub_lengths = np.linalg.norm(diffs, axis=1)
            tangents = diffs / np.maximum(sub_lengths[:, None], 1e-12)
            v_tangents = self._compute_vertex_tangents(tangents)
            arc_s = np.concatenate([[0.0], np.cumsum(sub_lengths)])
            total_len = float(arc_s[-1])
            r_hyd, cum_r_frac = self._compute_segment_resistance_profile(radii, sub_lengths)
            dean_kappa, dean_e_out, dean_e_perp = self._precompute_dean_frames(
                tangents, v_tangents, sub_lengths
            )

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
                cum_resistance_frac=cum_r_frac,
                vertex_tangents=v_tangents,
                dean_kappa=dean_kappa,
                dean_e_out=dean_e_out,
                dean_e_perp=dean_e_perp,
            )
            self._raw_segments[edge["id"]] = seg
            self.graph.add_edge(
                edge["u"],
                edge["v"],
                id=edge["id"],
                radius=float(edge["radius"]),
                length=total_len,
                resistance=r_hyd,
                conductance=1.0 / r_hyd,
            )

        if self.graph.out_degree("root") == 0:
            raise ValueError("Vascular topology 'root' node must have at least one outgoing vessel.")

        self._solve_hydraulics()
        # Build contiguous lookup arrays for fast vectorized query_geometry()
        self._build_query_index()

    def _solve_hydraulics(self) -> None:
        """Solve recursive bottom-up conductance & top-down Poiseuille tree flows/pressures."""
        for _u, _v, d in self.graph.edges(data=True):
            seg = self._raw_segments[d["id"]]
            r_hyd, cum_r_frac = self._compute_segment_resistance_profile(seg.local_radii, seg.sub_lengths)
            self._raw_segments[d["id"]] = VascularSegment(
                edge_id=seg.edge_id,
                u=seg.u,
                v=seg.v,
                centerline=seg.centerline,
                local_radii=seg.local_radii,
                tangents=seg.tangents,
                sub_lengths=seg.sub_lengths,
                arc_s=seg.arc_s,
                length=seg.length,
                has_stenosis=seg.has_stenosis,
                hydraulic_resistance=r_hyd,
                cum_resistance_frac=cum_r_frac,
                vertex_tangents=seg.vertex_tangents,
                dean_kappa=seg.dean_kappa,
                dean_e_out=seg.dean_e_out,
                dean_e_perp=seg.dean_e_perp,
            )
            d["resistance"] = r_hyd
            d["conductance"] = 1.0 / r_hyd

        # Compute equivalent subtree conductance bottom-up so bifurcations split Q
        # proportionally to total downstream parallel+series conductance
        equiv_cond: dict[str, float] = {}
        for node in reversed(list(nx.topological_sort(self.graph))):
            out_edges = list(self.graph.out_edges(node, data=True))
            if not out_edges:
                # Distal microvascular bed reference conductance (matched to distal radius)
                in_edges = list(self.graph.in_edges(node, data=True))
                r_tip = self._raw_segments[in_edges[0][2]["id"]].local_radii[-1] if in_edges else 1e-3
                # Terminal resistance proportional to 1 / r_tip^3 (Murray scaling)
                equiv_cond[node] = (r_tip**3) / (self.blood_viscosity * 80.0)
            else:
                total_g = 0.0
                for _, v, d in out_edges:
                    r_series = d["resistance"] + 1.0 / equiv_cond[v]
                    total_g += 1.0 / r_series
                equiv_cond[node] = total_g

        # Propagate volumetric flow Q and pressure P top-down from root
        root_edge_id = list(self.graph.out_edges("root", data=True))[0][2]["id"]
        r_root = self._raw_segments[root_edge_id].local_radii[0]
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
                base = self._raw_segments[d["id"]]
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
                    cum_resistance_frac=base.cum_resistance_frac,
                    vertex_tangents=base.vertex_tangents,
                    dean_kappa=base.dean_kappa,
                    dean_e_out=base.dean_e_out,
                    dean_e_perp=base.dean_e_perp,
                )
                self.graph.edges[u, v]["flow_rate"] = q_branch
                self.graph.edges[u, v]["delta_p_pa"] = p_u - p_v
                self.graph.nodes[v]["pressure_mmhg"] = p_v / self.MMHG_TO_PA
                _propagate(v, q_branch)

        self.graph.nodes["root"]["pressure_mmhg"] = self.inlet_pressure_pa / self.MMHG_TO_PA
        if not self.nodal_graft_inflows_m3s:
            _propagate("root", q_total)
        else:
            self._solve_kirchhoff_multi_source(q_total, equiv_cond)

    def _solve_kirchhoff_multi_source(self, q_root: float, equiv_cond: dict[str, float]) -> None:
        """Exact nodal Kirchhoff solver supporting native root inflow plus bypass-graft sources."""
        nodes = list(self.graph.nodes)
        n = len(nodes)
        idx_of = {nd: i for i, nd in enumerate(nodes)}
        g_mat = np.zeros((n, n), dtype=np.float64)
        rhs = np.zeros(n, dtype=np.float64)

        for u, v, d in self.graph.edges(data=True):
            iu, iv = idx_of[u], idx_of[v]
            k = 1.0 / d["resistance"]
            g_mat[iu, iu] += k
            g_mat[iv, iv] += k
            g_mat[iu, iv] -= k
            g_mat[iv, iu] -= k

        for nd in self.outlet_nodes:
            i_out = idx_of[nd]
            g_mat[i_out, i_out] += equiv_cond[nd]

        rhs[idx_of["root"]] += q_root
        for g_node, q_g in self.nodal_graft_inflows_m3s.items():
            if g_node in idx_of:
                rhs[idx_of[g_node]] += float(q_g)

        p_raw = np.linalg.solve(g_mat, rhs)
        p_shift = self.inlet_pressure_pa - float(p_raw[idx_of["root"]])
        p_vec = p_raw + p_shift

        for nd, i_nd in idx_of.items():
            self.graph.nodes[nd]["pressure_mmhg"] = float(p_vec[i_nd]) / self.MMHG_TO_PA

        for u, v, d in self.graph.edges(data=True):
            base = self._raw_segments[d["id"]]
            p_u = float(p_vec[idx_of[u]])
            p_v = float(p_vec[idx_of[v]])
            q_branch = (p_u - p_v) / base.hydraulic_resistance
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
                cum_resistance_frac=base.cum_resistance_frac,
                vertex_tangents=base.vertex_tangents,
                dean_kappa=base.dean_kappa,
                dean_e_out=base.dean_e_out,
                dean_e_perp=base.dean_e_perp,
            )
            self.graph.edges[u, v]["flow_rate"] = q_branch
            self.graph.edges[u, v]["delta_p_pa"] = p_u - p_v

    def _build_query_index(self) -> None:
        """Flatten all sub-segments across the tree for fast vectorized projection."""
        p0_list, p1_list, r0_list, r1_list, seg_id_list, sub_idx_list = [], [], [], [], [], []
        vessel_idx_list: list[int] = []
        for v_i, (seg_id, seg) in enumerate(self.segments.items()):
            n_sub = len(seg.sub_lengths)
            p0_list.append(seg.centerline[:-1])
            p1_list.append(seg.centerline[1:])
            r0_list.append(seg.local_radii[:-1])
            r1_list.append(seg.local_radii[1:])
            seg_id_list.extend([seg_id] * n_sub)
            vessel_idx_list.extend([v_i] * n_sub)
            sub_idx_list.extend(range(n_sub))

        self._q_p0 = np.vstack(p0_list)
        self._q_p1 = np.vstack(p1_list)
        self._q_r0 = np.concatenate(r0_list)
        self._q_r1 = np.concatenate(r1_list)
        self._q_vec = self._q_p1 - self._q_p0
        self._q_len_sq = np.sum(self._q_vec**2, axis=1)
        self._q_seg_ids = seg_id_list
        self._q_sub_idx = np.asarray(sub_idx_list, dtype=np.int64)
        self._q_vessel = np.asarray(vessel_idx_list, dtype=np.int64)

    def query_geometry(self, pos: np.ndarray) -> GeometryQuery:
        """
        Locate `pos` in the lumen modelled as the union of variable-radius tube sub-segments.

        The governing sub-segment minimises the signed distance (dist - R), which is the
        signed distance field of the tube union: inside the lumen it picks the tube the point
        lies deepest in (so carina regions are not misread as wall penetration), outside it
        picks the nearest wall surface. Returns radius, tangent, pressure and wall clearance.

        The union decides *which vessel* governs. Within that vessel, if the winner is a
        sub-segment end cap (projection clamped to t = 0 or 1) but some sub-segment of the same
        vessel contains the point's perpendicular projection, that local cross-section is used
        instead: in a tapering vessel the neighbouring sub-segment's wider cap can win the union
        score, and its radial vector would then point partly along the axis. True vessel ends
        (carina pockets, outlet caps) have no such cross-section and keep the cap.
        """
        pt = np.asarray(pos, dtype=np.float64).reshape(3)
        rel = pt[None, :] - self._q_p0
        t_raw = np.sum(rel * self._q_vec, axis=1) / np.maximum(self._q_len_sq, 1e-18)
        t_all = np.clip(t_raw, 0.0, 1.0)
        proj_all = self._q_p0 + t_all[:, None] * self._q_vec
        dist_all = np.sqrt(np.sum((pt[None, :] - proj_all) ** 2, axis=1))
        r_all = (1.0 - t_all) * self._q_r0 + t_all * self._q_r1
        score = dist_all - r_all

        best = int(np.argmin(score))
        if t_raw[best] <= 0.0 or t_raw[best] >= 1.0:
            local = (self._q_vessel == self._q_vessel[best]) & (t_raw > 0.0) & (t_raw < 1.0)
            if np.any(local):
                cand = np.flatnonzero(local)
                best = int(cand[np.argmin(score[cand])])
        seg_id = self._q_seg_ids[best]
        sub_idx = int(self._q_sub_idx[best])
        t_loc = float(t_all[best])
        seg = self.segments[seg_id]

        cl_pt = proj_all[best]
        r_loc = float((1.0 - t_loc) * seg.local_radii[sub_idx] + t_loc * seg.local_radii[sub_idx + 1])
        s_arc = float((1.0 - t_loc) * seg.arc_s[sub_idx] + t_loc * seg.arc_s[sub_idx + 1])
        # Interpolate pressure along cumulative hydraulic resistance so stenoses drop pressure nonlinearly
        if seg.cum_resistance_frac is not None:
            res_frac = float(
                (1.0 - t_loc) * seg.cum_resistance_frac[sub_idx]
                + t_loc * seg.cum_resistance_frac[sub_idx + 1]
            )
        else:
            res_frac = s_arc / max(seg.length, 1e-12)
        pressure_pa = float((1.0 - res_frac) * seg.p_start_pa + res_frac * seg.p_end_pa)

        # Smooth tangent interpolation across sub-segment endpoints
        if seg.vertex_tangents is not None:
            raw_tan = (1.0 - t_loc) * seg.vertex_tangents[sub_idx] + t_loc * seg.vertex_tangents[
                sub_idx + 1
            ]
            tangent = raw_tan / max(float(np.linalg.norm(raw_tan)), 1e-12)
        else:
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

    def radius_gradient(self, geom: GeometryQuery) -> float:
        """Local taper dR/ds (dimensionless) of the sub-segment governing `geom`."""
        seg = self.segments[geom.segment_id]
        i = geom.sub_idx
        return float((seg.local_radii[i + 1] - seg.local_radii[i]) / max(seg.sub_lengths[i], 1e-15))

    def shortest_node_path(self, source: str, target: str) -> list[str]:
        """Return shortest topological path in G=(V, E) weighted by vessel length."""
        return nx.shortest_path(self.graph, source=source, target=target, weight="length")

    def path_waypoints(self, source: str, target: str, stride: int = 3) -> np.ndarray:
        """Extract ordered, deduplicated 3D centerline waypoints from source node to target node."""
        node_path = self.shortest_node_path(source, target)
        if len(node_path) == 1:
            return self.graph.nodes[source]["pos"][None, :].copy()

        pts: list[np.ndarray] = []
        for u, v in zip(node_path[:-1], node_path[1:], strict=True):
            seg_id = self.graph.edges[u, v]["id"]
            cl = self.segments[seg_id].centerline
            sampled = cl[::stride]
            if np.linalg.norm(sampled[-1] - cl[-1]) > 1e-12:
                sampled = np.vstack([sampled, cl[-1:]])
            pts.append(sampled)

        stacked = np.vstack(pts)
        # Drop consecutive duplicate junction points across adjacent edges
        diffs = np.linalg.norm(np.diff(stacked, axis=0), axis=1)
        keep = np.concatenate([[True], diffs > 1e-12])
        return stacked[keep]

    def path_geodesic_length(self, start_pos: np.ndarray, target_tip: str, source: str = "root") -> float:
        """Return remaining geodesic centerline arc length from `start_pos` projection to `target_tip`."""
        wp = self.path_waypoints(source, target_tip, stride=1)
        if len(wp) < 2:
            return 0.0
        pt = np.asarray(start_pos, dtype=np.float64).reshape(3)
        p0, p1 = wp[:-1], wp[1:]
        seg_vecs = p1 - p0
        seg_lens = np.linalg.norm(seg_vecs, axis=1)
        len_sq = np.sum(seg_vecs**2, axis=1)
        t_all = np.clip(np.sum((pt[None, :] - p0) * seg_vecs, axis=1) / np.maximum(len_sq, 1e-18), 0.0, 1.0)
        proj = p0 + t_all[:, None] * seg_vecs
        best = int(np.argmin(np.sum((pt[None, :] - proj) ** 2, axis=1)))
        cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
        s_start = float(cum_s[best] + t_all[best] * seg_lens[best])
        return float(max(0.0, cum_s[-1] - s_start))

    def is_inside_lumen_exact(self, points: np.ndarray) -> np.ndarray:
        """Exact Trimesh ray-containment check against the exported STL lumen."""
        if self.lumen_mesh is None:
            raise RuntimeError("Trimesh lumen_mesh was not loaded.")
        pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
        return self.lumen_mesh.contains(pts)
