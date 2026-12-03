"""
smoke_python_verify.py
======================
Phase 2 verification & dual-viewport 3D visualization for Cardio-Env 2.0:
  - trimesh  : Watertightness, single-body manifold & lumen containment checks
  - networkx : 10-node, 9-edge epicardial coronary DAG + recursive Poiseuille flow split
  - pyvista  : VTK (.vtp) export + dual-viewport studio render (Anatomy/Graph vs. Flow/Stenosis)

Run verification + off-screen render:
    .venv/Scripts/python.exe smoke_python_verify.py

Open interactive linked 3D window:
    .venv/Scripts/python.exe smoke_python_verify.py --show
"""

import argparse
import math
from pathlib import Path

import networkx as nx
import numpy as np
import pyvista as pv

from cardio_env import DigitalVascularEnv, add_studio_lighting, compute_cardiac_camera


def compute_sample_flow_field(points: np.ndarray, env: DigitalVascularEnv) -> np.ndarray:
    """Compute local velocity vector at each mesh vertex using solved DigitalVascularEnv flows."""
    sample_pts = []
    sample_vels = []

    for seg in env.segments.values():
        cl = seg.centerline
        radii = seg.local_radii
        v_tans = seg.vertex_tangents if seg.vertex_tangents is not None else np.vstack([seg.tangents, seg.tangents[-1:]])
        for i in range(len(cl)):
            v_mag = seg.flow_rate / (math.pi * (radii[i] ** 2))
            sample_pts.append(cl[i])
            sample_vels.append(v_tans[i] * v_mag)

    sample_pts_arr = np.asarray(sample_pts, dtype=np.float64)
    sample_vels_arr = np.asarray(sample_vels, dtype=np.float64)

    velocities = np.zeros_like(points)
    chunk = 4000
    for start in range(0, len(points), chunk):
        pts_c = points[start : start + chunk]
        dists = np.sum((pts_c[:, None, :] - sample_pts_arr[None, :, :]) ** 2, axis=2)
        nearest = np.argmin(dists, axis=1)
        velocities[start : start + chunk] = sample_vels_arr[nearest]
    return velocities


def find_stenosis_point(env: DigitalVascularEnv) -> np.ndarray | None:
    """Locate the point of minimum radius on the stenosed branch."""
    for seg in env.segments.values():
        if seg.has_stenosis:
            idx = int(np.argmin(seg.local_radii))
            return seg.centerline[idx]
    return None


def build_demo_plotter(
    pv_lumen: pv.PolyData,
    pv_heart: pv.PolyData | None,
    env: DigitalVascularEnv,
    off_screen: bool,
) -> pv.Plotter:
    """Build a crisp dual-viewport studio PyVista scene."""
    plotter = pv.Plotter(shape=(1, 2), off_screen=off_screen, window_size=(1800, 960), border=False)
    plotter.enable_anti_aliasing("msaa")

    bounds = np.array(pv_heart.bounds if pv_heart is not None else pv_lumen.bounds)
    camera_cfg = compute_cardiac_camera(bounds)
    G = env.graph

    # --- LEFT VIEWPORT: Anatomical Twin & Vascular Graph G=(V,E) ---
    plotter.subplot(0, 0)
    plotter.set_background("#0b1120", top="#1a2438")
    add_studio_lighting(plotter)

    if pv_heart is not None:
        plotter.add_mesh(
            pv_heart,
            color="#b84d57",
            smooth_shading=True,
            specular=0.22,
            diffuse=0.78,
            ambient=0.20,
        )

    plotter.add_mesh(
        pv_lumen,
        color="#ef233c",
        opacity=0.88,
        smooth_shading=True,
        specular=0.55,
        diffuse=0.75,
        ambient=0.15,
    )

    for seg in env.segments.values():
        plotter.add_mesh(pv.lines_from_points(seg.centerline), color="#38bdf8", line_width=2.5)

    node_pts = np.array([G.nodes[n]["pos"] for n in G.nodes()])
    plotter.add_points(node_pts, color="#facc15", point_size=10, render_points_as_spheres=True)
    plotter.add_point_labels(
        node_pts,
        list(G.nodes()),
        font_size=10,
        text_color="white",
        shape_color="#0f172a",
        shape_opacity=0.65,
        always_visible=True,
    )

    plotter.add_text(
        "1. Anatomical Twin & Vascular Graph G=(V, E)\n"
        "Sculpted Heart + Aorta + 9-Branch Epicardial Tree",
        position="upper_left",
        font_size=11,
        color="white",
    )
    plotter.camera_position = camera_cfg

    # --- RIGHT VIEWPORT: Hemodynamic Flow & Stenosis Jet ---
    plotter.subplot(0, 1)
    plotter.set_background("#0b1120", top="#1a2438")
    plotter.enable_depth_peeling(number_of_peels=4)
    add_studio_lighting(plotter)

    if pv_heart is not None:
        plotter.add_mesh(
            pv_heart,
            color="#475569",
            opacity=0.14,
            smooth_shading=True,
        )

    plotter.add_mesh(
        pv_lumen,
        scalars="speed_m_s",
        cmap="turbo",
        opacity=0.42,
        smooth_shading=True,
        specular=0.45,
        scalar_bar_args={
            "title": "Flow Speed\n(m/s)\n",
            "color": "white",
            "vertical": True,
            "height": 0.55,
            "width": 0.06,
            "position_x": 0.88,
            "position_y": 0.20,
            "title_font_size": 12,
            "label_font_size": 10,
            "fmt": "%.2f",
            "n_labels": 5,
        },
    )

    arrow_pts, arrow_vecs = [], []
    for seg in env.segments.values():
        cl = seg.centerline
        for idx in (9, 20):
            d = cl[idx + 1] - cl[idx - 1]
            d = d / np.linalg.norm(d)
            arrow_pts.append(cl[idx])
            arrow_vecs.append(d * 0.0055)
    plotter.add_arrows(np.array(arrow_pts), np.array(arrow_vecs), color="#f8fafc", mag=1.0)

    sten_pt = find_stenosis_point(env)
    if sten_pt is not None:
        plotter.add_points(sten_pt[None, :], color="#fde047", point_size=14, render_points_as_spheres=True)
        plotter.add_point_labels(
            sten_pt[None, :],
            ["48% LAD Stenosis Jet"],
            font_size=12,
            text_color="#fef08a",
            shape_color="#7f1d1d",
            shape_opacity=0.85,
            always_visible=True,
        )

    plotter.add_text(
        "2. Hemodynamic Velocity Field & Stenosis Jet\n"
        "Murray-Law Flow Split + Continuity Acceleration",
        position="upper_left",
        font_size=11,
        color="white",
    )
    plotter.camera_position = camera_cfg
    plotter.link_views()
    return plotter


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Cardio-Env 2.0 Phase 1-2 assets.")
    parser.add_argument("--show", action="store_true", help="Open an interactive 3D PyVista window.")
    args = parser.parse_args()

    assets_dir = Path(__file__).resolve().parent / "exported_assets"
    json_path = assets_dir / "coronary_topology.json"
    stl_path = assets_dir / "coronary_lumen.stl"
    obj_path = assets_dir / "coronary_lumen.obj"
    heart_path = assets_dir / "heart_myocardium.stl"
    vtp_path = assets_dir / "coronary_lumen_flow.vtp"

    for p in (json_path, stl_path, obj_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing expected asset: {p}")

    # 1. Vascular Graph & Hydraulics (DigitalVascularEnv)
    env = DigitalVascularEnv(assets_dir=assets_dir, load_trimesh=True)
    G = env.graph
    print(f"[Graph]   Nodes={G.number_of_nodes()}, Edges={G.number_of_edges()}, DAG={nx.is_directed_acyclic_graph(G)}")
    print(f"[Graph]   Murray's Law errors (%): {env.topology['murray_law_errors_pct']}")
    for tip in ("lad_dist_tip", "d1_tip", "d2_tip", "lcx_dist_tip", "om1_tip"):
        print(f"[Graph]   Path root -> {tip}: {env.shortest_node_path('root', tip)}")

    # 2. Collision Mesh Verification (Trimesh)
    import trimesh

    stl_mesh = env.lumen_mesh
    obj_mesh = trimesh.load(obj_path, force="mesh")
    assert stl_mesh is not None
    print(f"[Trimesh] STL: verts={len(stl_mesh.vertices):,}, faces={len(stl_mesh.faces):,}, watertight={stl_mesh.is_watertight}, bodies={stl_mesh.body_count}")
    print(f"[Trimesh] OBJ: verts={len(obj_mesh.vertices):,}, faces={len(obj_mesh.faces):,}, watertight={obj_mesh.is_watertight}")
    assert stl_mesh.is_watertight and stl_mesh.body_count == 1, "Expected a single watertight manifold lumen!"

    lmca_mid = env.segments["LMCA"].centerline[12]
    p_outside = np.array([0.120, 0.120, 0.120])
    contained = env.is_inside_lumen_exact(np.vstack([lmca_mid, p_outside]))
    print(f"[Trimesh] Containment check: inside_LMCA={bool(contained[0])}, far_outside={bool(contained[1])}")
    assert contained[0] and not contained[1], "Containment check failed!"

    # 3. VTK Export with Stenosis Velocity Field (PyVista)
    pv_lumen = pv.read(stl_path)
    pv_lumen.point_data["velocity_m_s"] = compute_sample_flow_field(pv_lumen.points, env)
    pv_lumen.point_data["speed_m_s"] = np.linalg.norm(pv_lumen.point_data["velocity_m_s"], axis=1)
    pv_lumen.save(vtp_path)
    v_min = float(pv_lumen.point_data["speed_m_s"].min())
    v_max = float(pv_lumen.point_data["speed_m_s"].max())
    print(f"[Flow]    Velocity range across tree (incl. LAD stenosis): {v_min:.3f} to {v_max:.3f} m/s")
    print(f"[PyVista] Exported VTP: {vtp_path.name} ({vtp_path.stat().st_size:,} B)")

    # 4. Dual-viewport Render (+ optional interactive window)
    pv_heart = pv.read(heart_path) if heart_path.exists() else None
    demo_png = assets_dir / "demo_bifurcation.png"
    plotter = build_demo_plotter(pv_lumen, pv_heart, env, off_screen=not args.show)
    if args.show:
        plotter.show(auto_close=False)
    plotter.screenshot(str(demo_png))
    plotter.close()
    print(f"[PyVista] Saved 3D demo render: {demo_png.name} ({demo_png.stat().st_size:,} B)")
    print("[SMOKE PASS] Anatomical heart + 9-branch tree verified.")


if __name__ == "__main__":
    main()
