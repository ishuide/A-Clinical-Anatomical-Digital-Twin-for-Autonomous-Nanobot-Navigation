"""
Extract self-contained clinical & 3D anatomical reference assets from the raw NIH SimVascular
VMR archive (`data/raw_vmr/`) into `exported_assets/`:

1. `exported_assets/vmr_0066_clinical_bc.json`:
   Exact SimVascular clinical boundary conditions for `0066_H_CORO_H` (63yo Female, CT):
   - Aortic inflow waveform (`inflow.flow`, SI m^3/s, T = 1.0 s, CO = 5.00 L/min)
   - Systemic aortic RCR Windkessel (`rcrt.dat`, SI Pa*s/m^3 and m^3/Pa)
   - All 24 Kim et al. (2010) 5-element intramyocardial coronary outlets (`cort.dat` + `0002_0001.svpre`,
     SI Pa*s^k/m^3, s^k, and P_im(t) in Pa), mapped to RCA vs. the 6 left-coronary territory outlets.
2. `exported_assets/patient_vmr_0066_lumen.stl`:
   Watertight (0 open edges) SimVascular lofted CT lumen surface mesh in meters, aligned to
   `patient_vmr_coronary_topology.json` / `exported_assets/vmr_cohort/0066_H_CORO_H.json`.
3. `exported_assets/vmr_0066_lmca_bifurcation.npz`:
   Connected 3D tetrahedral CFD sub-mesh of the primary LMCA -> LAD + LCx bifurcation of `0066_H_CORO_H`
   clipped from `Simulations/0002_0001/mesh-complete/mesh-complete.mesh.vtu` by planar cross-sections
   orthogonal to the LMCA inlet, LAD daughter, and LCx daughter, with tagged boundary node sets.
4. `exported_assets/vmr_cohort/graft_and_inlet_metadata.json`:
   Per-patient raw-segmentation inlet aortic-wall distance, ostium truncation status, and bypass-graft
   landing edge/node coordinates, graft lumen radii, and Poiseuille resistances.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pyvista as pv

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_vmr_segmentation as cvs  # noqa: E402
import import_vmr_cohort as ivc  # noqa: E402

CGS_PRESSURE_TO_PA = 0.1
CGS_FLOW_TO_M3S = 1.0e-6
CGS_RES_TO_SI = CGS_PRESSURE_TO_PA / CGS_FLOW_TO_M3S  # 1 dyn*s/cm^5 = 1e5 Pa*s/m^3
CGS_CAP_TO_SI = CGS_FLOW_TO_M3S / CGS_PRESSURE_TO_PA  # 1 cm^5/dyn = 1e-5 m^3/Pa


def _territory_tip_for_sv_outlet(sv_name: str) -> str:
    """Map each SimVascular 0066 outlet surface to RCA or its governing 6-outlet LCA territory."""
    if sv_name.startswith("RCA"):
        return "RCA"
    if sv_name.startswith("LAD_b1"):
        return "d1_tip"
    if sv_name.startswith("LAD_b3"):
        return "d2_tip"
    if sv_name.startswith("LAD"):
        return "lad_dist_tip"
    if sv_name.startswith("LCX_b2"):
        return "om1_tip"
    if sv_name.startswith("LCX_b4"):
        return "om2_tip"
    if sv_name.startswith("LCX"):
        return "lcx_dist_tip"
    raise ValueError(f"Unrecognised SimVascular coronary outlet surface: {sv_name}")


def extract_0066_clinical_bc(zip_path: Path, out_path: Path, n_grid: int = 250) -> dict:
    with zipfile.ZipFile(zip_path) as z:
        svpre_lines = (
            z.read("0066_H_CORO_H/Simulations/0002_0001/0002_0001.svpre")
            .decode("utf-8", errors="replace")
            .splitlines()
        )
        cor_surfaces: list[tuple[int, str]] = []
        for line in svpre_lines:
            if line.startswith("set_surface_id_vtp"):
                parts = line.split()
                sid = int(parts[2])
                sname = Path(parts[1]).stem
                if sid >= 4:
                    cor_surfaces.append((sid, sname))

        inflow_raw = np.loadtxt(z.open("0066_H_CORO_H/Simulations/0002_0001/inflow.flow"))
        period_s = float(inflow_raw[-1, 0] - inflow_raw[0, 0])
        t_grid = np.linspace(0.0, period_s, n_grid, endpoint=False)
        q_ao_m3s = -np.interp(t_grid, inflow_raw[:, 0], inflow_raw[:, 1]) * CGS_FLOW_TO_M3S

        rcr_lines = (
            z.read("0066_H_CORO_H/Simulations/0002_0001/rcrt.dat")
            .decode("utf-8", errors="replace")
            .splitlines()
        )
        rp_si = float(rcr_lines[2]) * CGS_RES_TO_SI
        c_ao_si = float(rcr_lines[3]) * CGS_CAP_TO_SI
        rd_si = float(rcr_lines[4]) * CGS_RES_TO_SI

        cort_lines = (
            z.read("0066_H_CORO_H/Simulations/0002_0001/cort.dat")
            .decode("utf-8", errors="replace")
            .splitlines()
        )
        idx = 1
        outlets = []
        for sid, sname in cor_surfaces:
            npts = int(cort_lines[idx])
            idx += 1
            coeffs = [float(x) for x in cort_lines[idx : idx + 11]]
            idx += 11
            q0, q1, q2, p0, p1, p2, b0, b1, b2, _d0, _d1 = coeffs
            pim_rows = np.array(
                [[float(v) for v in cort_lines[idx + k].split()] for k in range(npts)],
                dtype=np.float64,
            )
            idx += npts
            pim_pa = np.interp(t_grid, pim_rows[:, 0], pim_rows[:, 1]) * CGS_PRESSURE_TO_PA
            # Recover underlying physical 5-element Kim et al. (2010) parameters in SI
            q0_si, q1_si, q2_si = q0 * CGS_RES_TO_SI, q1 * CGS_RES_TO_SI, q2 * CGS_RES_TO_SI
            ra_si = q2_si / p2
            ca_si = (p1 - b1) / (q0_si - ra_si)
            ram_si = p2 / (ca_si * b1)
            rv_si = (q0_si - ra_si) - ram_si
            cim_si = b1 / rv_si
            outlets.append(
                {
                    "surface_id": sid,
                    "name": sname,
                    "territory_tip": _territory_tip_for_sv_outlet(sname),
                    "q0": round(q0_si, 4),
                    "q1": round(q1_si, 4),
                    "q2": round(q2_si, 4),
                    "p0": round(p0, 8),
                    "p1": round(p1, 8),
                    "p2": round(p2, 8),
                    "b0": round(b0, 8),
                    "b1": round(b1, 8),
                    "b2": round(b2, 8),
                    "ra_pa_s_m3": round(ra_si, 4),
                    "ram_pa_s_m3": round(ram_si, 4),
                    "rv_pa_s_m3": round(rv_si, 4),
                    "ca_m3_per_pa": float(f"{ca_si:.6e}"),
                    "cim_m3_per_pa": float(f"{cim_si:.6e}"),
                    "pim_pa": [round(float(x), 3) for x in pim_pa],
                }
            )

    payload = {
        "model_id": "0066_H_CORO_H",
        "source": "NIH SimVascular VMR 0066_H_CORO_H (Simulations/0002_0001)",
        "patient": {"sex": "Female", "age_years": 63, "disease": "Healthy", "modality": "CT"},
        "blood_density_kg_m3": 1060.0,
        "blood_viscosity_pa_s": 0.0040,
        "period_s": period_s,
        "heart_rate_hz": 1.0 / period_s,
        "n_grid": n_grid,
        "t_s": [round(float(t), 6) for t in t_grid],
        "aortic_inflow_m3s": [float(f"{q:.8e}") for q in q_ao_m3s],
        "aortic_rcr_si": {
            "rp_pa_s_m3": round(rp_si, 4),
            "c_m3_per_pa": float(f"{c_ao_si:.8e}"),
            "rd_pa_s_m3": round(rd_si, 4),
        },
        "coronary_outlets": outlets,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[1/4] Wrote {out_path} ({len(outlets)} COR outlets, n_grid={n_grid})")
    return payload


def extract_0066_lumen_stl(
    closed_vtp_path: Path, raw_lad_ctgr: Path, out_stl_path: Path
) -> None:
    origin_m = cvs._contours(raw_lad_ctgr)[0].mean(axis=0) / 1000.0
    mesh = pv.read(closed_vtp_path).triangulate().clean()
    mesh.points = mesh.points * 0.01 - origin_m
    dec = mesh.decimate(0.70).clean()
    if dec.n_open_edges != 0:
        raise RuntimeError(f"Expected watertight decimated lumen mesh, got {dec.n_open_edges} open edges")
    dec = dec.compute_normals(auto_orient_normals=True, consistent_normals=True)
    out_stl_path.parent.mkdir(parents=True, exist_ok=True)
    dec.save(out_stl_path, binary=True)
    print(
        f"[2/4] Wrote watertight CT lumen mesh {out_stl_path} "
        f"({dec.n_points} vertices, {dec.n_cells} triangles, 0 open edges)"
    )


def extract_0066_bifurcation_tet_mesh(
    zip_path: Path, raw_lad_ctgr: Path, topo_path: Path, out_npz_path: Path
) -> None:
    """Clip a clean planar-capped 3D tetrahedral sub-mesh around the primary LMCA -> LAD/LCx fork."""
    origin_m = cvs._contours(raw_lad_ctgr)[0].mean(axis=0) / 1000.0
    topo = json.loads(topo_path.read_text(encoding="utf-8"))
    edges = {e["id"]: e for e in topo["edges"]}
    lmca_cl = np.asarray(edges["LMCA"]["centerline"], dtype=np.float64)
    lad_cl = np.asarray(edges["LAD_prox"]["centerline"], dtype=np.float64)
    lcx_cl = np.asarray(edges["LCx_prox"]["centerline"], dtype=np.float64)
    bif_pt = lmca_cl[-1].copy()

    def _point_and_axis_at_dist(cl: np.ndarray, from_end: bool, target_dist: float) -> tuple[np.ndarray, np.ndarray]:
        pts = cl[::-1] if from_end else cl
        dists = np.linalg.norm(pts - bif_pt, axis=1)
        idx = int(np.searchsorted(dists, target_dist))
        idx = max(1, min(idx, len(pts) - 1))
        p_cut = pts[idx]
        # Outward unit normal pointing AWAY from the bifurcation domain
        t_out = p_cut - pts[max(0, idx - 2)]
        t_out = t_out / max(float(np.linalg.norm(t_out)), 1e-12)
        return p_cut, t_out

    p_in, n_in = _point_and_axis_at_dist(lmca_cl, from_end=True, target_dist=0.0060)
    p_lad, n_lad = _point_and_axis_at_dist(lad_cl, from_end=False, target_dist=0.0065)
    p_lcx, n_lcx = _point_and_axis_at_dist(lcx_cl, from_end=False, target_dist=0.0065)

    with zipfile.ZipFile(zip_path) as z, tempfile.TemporaryDirectory() as td:
        vtu_path = Path(td) / "mesh.vtu"
        vtu_path.write_bytes(
            z.read("0066_H_CORO_H/Simulations/0002_0001/mesh-complete/mesh-complete.mesh.vtu")
        )
        ug = pv.read(vtu_path)
        ug.points = ug.points * 0.01 - origin_m

    # Pre-filter to a 13 mm ball around bif_pt, keep largest connected component, then clip by 3 planes
    d_ball = np.linalg.norm(ug.points - bif_pt, axis=1)
    sub = ug.extract_points(d_ball <= 0.013, adjacent_cells=True)
    # Clip planes: keep points with (x - p_cut) . n_out <= 0; clip_box/clip returns unstructured grid
    for p_cut, n_out in ((p_in, n_in), (p_lad, n_lad), (p_lcx, n_lcx)):
        sub = sub.clip(normal=n_out, origin=p_cut, invert=True)
    # Triangulate all 3D cells into pure tetrahedra (clipping tets produces wedges/pyramids)
    sub = sub.connectivity(extraction_mode="largest").triangulate().clean()

    points = np.asarray(sub.points, dtype=np.float64)
    cells_raw = sub.cells_dict[pv.CellType.TETRA]
    tets = np.asarray(cells_raw, dtype=np.int32)

    # Extract exterior surface triangles to classify boundary nodes: inlet, lad_out, lcx_out, wall
    surf = sub.extract_surface(algorithm="dataset_surface")
    surf_orig_ids = np.asarray(surf.point_data["vtkOriginalPointIds"], dtype=np.int32)
    b_pts = points[surf_orig_ids]

    plane_tol = 2.5e-4  # 0.25 mm tolerance for clipped planar caps
    is_inlet = (np.abs((b_pts - p_in) @ n_in) <= plane_tol) & (np.linalg.norm(b_pts - p_in, axis=1) <= 0.0045)
    is_lad = (np.abs((b_pts - p_lad) @ n_lad) <= plane_tol) & (np.linalg.norm(b_pts - p_lad, axis=1) <= 0.0040)
    is_lcx = (np.abs((b_pts - p_lcx) @ n_lcx) <= plane_tol) & (np.linalg.norm(b_pts - p_lcx, axis=1) <= 0.0040)
    is_wall = ~(is_inlet | is_lad | is_lcx)

    # Wall nodes win on rim rings (no-slip at vessel perimeter)
    wall_nodes = surf_orig_ids[is_wall]
    wall_set = set(wall_nodes.tolist())
    inlet_nodes = np.array([i for i in surf_orig_ids[is_inlet] if int(i) not in wall_set], dtype=np.int32)
    lad_nodes = np.array([i for i in surf_orig_ids[is_lad] if int(i) not in wall_set], dtype=np.int32)
    lcx_nodes = np.array([i for i in surf_orig_ids[is_lcx] if int(i) not in wall_set], dtype=np.int32)

    # Also save boundary surface triangles for exact flux integration
    surf_tri = surf.triangulate()
    faces_local = surf_tri.faces.reshape(-1, 4)[:, 1:4]
    b_orig = np.asarray(surf_tri.point_data["vtkOriginalPointIds"], dtype=np.int32)
    b_faces = b_orig[faces_local]

    out_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz_path,
        points=points,
        tets=tets,
        boundary_faces=b_faces,
        wall_nodes=wall_nodes,
        inlet_nodes=inlet_nodes,
        lad_nodes=lad_nodes,
        lcx_nodes=lcx_nodes,
        p_in=p_in,
        n_in=n_in,
        p_lad=p_lad,
        n_lad=n_lad,
        p_lcx=p_lcx,
        n_lcx=n_lcx,
        bif_pt=bif_pt,
    )
    print(
        f"[3/4] Wrote 3D bifurcation tet mesh {out_npz_path}: "
        f"{len(points)} pts, {len(tets)} tets | "
        f"inlet={len(inlet_nodes)}, lad={len(lad_nodes)}, lcx={len(lcx_nodes)}, wall={len(wall_nodes)}"
    )


def extract_cohort_graft_and_inlet_metadata(
    raw_root: Path, cohort_dir: Path, out_json_path: Path, blood_viscosity: float = 0.0040
) -> None:
    models_meta: dict[str, dict] = {}
    for model_id, specs in ivc.COHORT_SPECS.items():
        chk = cvs.check_model(model_id, specs, raw_root)
        topo = json.loads((cohort_dir / f"{model_id}.json").read_text(encoding="utf-8"))
        seg_dir = raw_root / model_id / "Segmentations"
        root_spec = next(sp for sp in specs if sp.parent_ctgr is None)
        origin_mm = cvs._contours(seg_dir / f"{root_spec.ctgr_parts[0]}.ctgr")[0].mean(axis=0)

        root_edge = next(e for e in topo["edges"] if e["u"] == "root")
        r_in_m = float(root_edge["local_radii"][0])
        wall_mm = chk["wall"]
        ostium_truncated = bool(wall_mm is not None and wall_mm > 2.0)

        graft_entries = []
        for g_name, _ctgr_part, edge_prefix, dist_mm in chk["grafts"]:
            if dist_mm > cvs.LANDING_TOL_MM:
                continue
            g_contours = cvs._contours(seg_dir / f"{g_name}.ctgr")
            g_centres_mm, g_radii_mm = cvs._centres_radii(g_contours)
            g_centres_m = (g_centres_mm - origin_mm) / 1000.0
            g_radii_m = np.maximum(g_radii_mm / 1000.0, 2.0e-4)
            ds = np.linalg.norm(np.diff(g_centres_m, axis=0), axis=1)
            r_mid = 0.5 * (g_radii_m[:-1] + g_radii_m[1:])
            r_hyd = float(np.sum((8.0 * blood_viscosity * ds) / (math.pi * (r_mid**4))))

            landing_pt_m = g_centres_m[-1]
            # Find closest topological node in the exported tree
            best_node = min(
                topo["nodes"].items(),
                key=lambda kv: float(np.linalg.norm(np.asarray(kv[1]["pos"]) - landing_pt_m)),
            )[0]
            # Also find closest edge
            best_edge = min(
                topo["edges"],
                key=lambda e: float(np.min(np.linalg.norm(np.asarray(e["centerline"]) - landing_pt_m, axis=1))),
            )["id"]
            graft_entries.append(
                {
                    "graft_name": g_name,
                    "landing_edge_prefix": edge_prefix,
                    "closest_edge_id": best_edge,
                    "closest_node_id": best_node,
                    "landing_gap_mm": round(float(dist_mm), 3),
                    "mean_radius_mm": round(float(np.mean(g_radii_mm)), 3),
                    "distal_radius_mm": round(float(g_radii_mm[-1]), 3),
                    "length_mm": round(float(np.sum(ds) * 1e3), 2),
                    "hydraulic_resistance_pa_s_m3": round(r_hyd, 2),
                }
            )

        models_meta[model_id] = {
            "inlet_radius_mm": round(r_in_m * 1e3, 3),
            "inlet_area_equiv_radius_mm": round(float(chk["area_r"]), 3),
            "aortic_wall_signed_dist_mm": None if wall_mm is None else round(float(wall_mm), 2),
            "ostium_truncated": ostium_truncated,
            "flagged_join_gaps": [
                {
                    "edge_prefix": e,
                    "part_a": a,
                    "part_b": b,
                    "gap_mm": round(float(g), 2),
                    "median_spacing_mm": round(float(m), 2),
                }
                for e, a, b, g, m in chk["gaps"]
                if g > cvs.GAP_FACTOR * m
            ],
            "bypass_grafts": graft_entries,
        }

    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(json.dumps(models_meta, indent=2), encoding="utf-8")
    print(f"[4/4] Wrote cohort graft & inlet metadata {out_json_path} ({len(models_meta)} models)")


def main() -> None:
    zip_0066 = Path("data/raw_vmr/0066_H_CORO_H.zip")
    lad_ctgr_0066 = Path("data/raw_vmr/0066_H_CORO_H/Segmentations/LAD.ctgr")
    closed_vtp = Path("results/ct66/closed.vtp")
    topo_0066 = Path("exported_assets/patient_vmr_coronary_topology.json")

    extract_0066_clinical_bc(zip_0066, Path("exported_assets/vmr_0066_clinical_bc.json"))
    extract_0066_lumen_stl(closed_vtp, lad_ctgr_0066, Path("exported_assets/patient_vmr_0066_lumen.stl"))
    extract_0066_bifurcation_tet_mesh(
        zip_0066, lad_ctgr_0066, topo_0066, Path("exported_assets/vmr_0066_lmca_bifurcation.npz")
    )
    extract_cohort_graft_and_inlet_metadata(
        Path("data/raw_vmr"),
        Path("exported_assets/vmr_cohort"),
        Path("exported_assets/vmr_cohort/graft_and_inlet_metadata.json"),
    )


if __name__ == "__main__":
    main()
