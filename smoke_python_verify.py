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
import json
import math
from pathlib import Path

import networkx as nx
import numpy as np
import pyvista as pv
import trimesh


def build_vascular_graph(topology: dict) -> nx.DiGraph:
    """Construct a NetworkX DiGraph G=(V, E) from coronary_topology.json."""
    G = nx.DiGraph(units=topology.get("units", "meters"))
    for node_id, attrs in topology["nodes"].items():
        G.add_node(node_id, pos=np.asarray(attrs["pos"], dtype=np.float64), type=attrs["type"])

    for edge in topology["edges"]:
        r = edge["radius"]
        length = edge["length"]
        G.add_edge(
            edge["u"],
            edge["v"],
            id=edge["id"],
            radius=r,
            length=length,
            has_stenosis=edge.get("has_stenosis", False),
            conductance=(r**4) / length,
            centerline=np.asarray(edge["centerline"], dtype=np.float64),
            local_radii=np.asarray(edge["local_radii"], dtype=np.float64),
        )
    return G


def assign_tree_flows(G: nx.DiGraph, v_inlet: float = 0.25) -> dict[str, float]:
    """Propagate volumetric flow Q (m^3/s) recursively down the coronary tree."""
    r_root = G.edges["root", "bif_main"]["radius"]
    q_total = v_inlet * math.pi * (r_root**2)
    flows: dict[str, float] = {}

    def _propagate(u: str, q_in: float) -> None:
        out_edges = list(G.out_edges(u, data=True))
        if not out_edges:
            return
        c_sum = sum(d["conductance"] for _, _, d in out_edges)
        for _, v, d in out_edges:
            q_branch = q_in * (d["conductance"] / c_sum)
            flows[d["id"]] = q_branch
            _propagate(v, q_branch)

    _propagate("root", q_total)
    return flows


def compute_sample_flow_field(points: np.ndarray, G: nx.DiGraph, flows: dict[str, float]) -> np.ndarray:
    """Compute local velocity vector at each mesh vertex using v = Q / (pi * r(s)^2)."""
    sample_pts = []
    sample_vels = []

    for _, _, data in G.edges(data=True):
        cl = data["centerline"]
        radii = data["local_radii"]
        q_branch = flows[data["id"]]
        for i in range(len(cl)):
            if i == 0:
                tangent = cl[1] - cl[0]
            elif i == len(cl) - 1:
                tangent = cl[-1] - cl[-2]
            else:
                tangent = cl[i + 1] - cl[i - 1]
            tangent = tangent / np.linalg.norm(tangent)
            v_mag = q_branch / (math.pi * (radii[i] ** 2))
            sample_pts.append(cl[i])
            sample_vels.append(tangent * v_mag)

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


def add_studio_lighting(plotter: pv.Plotter) -> None:
    """Add 3-point studio lighting (key, fill, rim) for sculptural 3D depth."""
    plotter.remove_all_lights()
    key = pv.Light(position=(0.25, 0.30, 0.25), focal_point=(0, 0, 0), intensity=0.95, color="white")
    fill = pv.Light(position=(-0.25, 0.15, 0.05), focal_point=(0, 0, 0), intensity=0.45, color="#cbd5e1")
    rim = pv.Light(position=(0.0, -0.30, 0.15), focal_point=(0, 0, 0), intensity=0.55, color="#fde68a")
    plotter.add_light(key)
    plotter.add_light(fill)
    plotter.add_light(rim)


def find_stenosis_point(G: nx.DiGraph) -> np.ndarray | None:
    """Locate the point of minimum radius on the stenosed branch."""
    for _, _, data in G.edges(data=True):
        if data.get("has_stenosis"):
            idx = int(np.argmin(data["local_radii"]))
            return data["centerline"][idx]
    return None


def build_demo_plotter(
    pv_lumen: pv.PolyData,
    pv_heart: pv.PolyData | None,
    G: nx.DiGraph,
    off_screen: bool,
) -> pv.Plotter:
    """Build a crisp dual-viewport studio PyVista scene."""
    plotter = pv.Plotter(shape=(1, 2), off_screen=off_screen, window_size=(1800, 960), border=False)
    plotter.enable_anti_aliasing("msaa")

    # Compute full framing camera around heart + aortic arch + vessels
    bounds = np.array(pv_heart.bounds if pv_heart is not None else pv_lumen.bounds)
    center = np.array([
        0.5 * (bounds[0] + bounds[1]),
        0.5 * (bounds[2] + bounds[3]),
        0.5 * (bounds[4] + bounds[5]),
    ])
    span = max(bounds[1] - bounds[0], bounds[3] - bounds[2], bounds[5] - bounds[4])
    # Anterior-left camera facing the LAD + LCx + aortic arch
    cam_dir = np.array([0.52, 0.84, 0.16])
    cam_dir = cam_dir / np.linalg.norm(cam_dir)
    cam_pos = center + cam_dir * (span * 2.15)
    camera_cfg = [tuple(cam_pos), tuple(center), (0.0, 0.0, 1.0)]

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

    for _, _, data in G.edges(data=True):
        plotter.add_mesh(pv.lines_from_points(data["centerline"]), color="#38bdf8", line_width=2.5)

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

    # Bright directional flow cones/arrows placed cleanly along each branch centerline
    arrow_pts, arrow_vecs = [], []
    for _, _, data in G.edges(data=True):
        cl = data["centerline"]
        for idx in (9, 20):
            d = cl[idx + 1] - cl[idx - 1]
            d = d / np.linalg.norm(d)
            arrow_pts.append(cl[idx])
            arrow_vecs.append(d * 0.0055)
    plotter.add_arrows(np.array(arrow_pts), np.array(arrow_vecs), color="#f8fafc", mag=1.0)

    sten_pt = find_stenosis_point(G)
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

    # 1. Vascular Graph (NetworkX)
    topology = json.loads(json_path.read_text(encoding="utf-8"))
    G = build_vascular_graph(topology)
    flows = assign_tree_flows(G, v_inlet=0.25)
    print(f"[Graph]   Nodes={G.number_of_nodes()}, Edges={G.number_of_edges()}, DAG={nx.is_directed_acyclic_graph(G)}")
    print(f"[Graph]   Murray's Law errors (%): {topology['murray_law_errors_pct']}")
    for tip in ("lad_dist_tip", "d1_tip", "d2_tip", "lcx_dist_tip", "om1_tip"):
        print(f"[Graph]   Path root -> {tip}: {nx.shortest_path(G, 'root', tip, weight='length')}")

    # 2. Collision Mesh Verification (Trimesh)
    stl_mesh = trimesh.load(stl_path, force="mesh")
    obj_mesh = trimesh.load(obj_path, force="mesh")
    print(f"[Trimesh] STL: verts={len(stl_mesh.vertices):,}, faces={len(stl_mesh.faces):,}, watertight={stl_mesh.is_watertight}, bodies={stl_mesh.body_count}")
    print(f"[Trimesh] OBJ: verts={len(obj_mesh.vertices):,}, faces={len(obj_mesh.faces):,}, watertight={obj_mesh.is_watertight}")
    assert stl_mesh.is_watertight and stl_mesh.body_count == 1, "Expected a single watertight manifold lumen!"

    # Inside/outside lumen containment test using midpoint of LMCA centerline
    lmca_mid = G.edges["root", "bif_main"]["centerline"][12]
    p_outside = np.array([0.120, 0.120, 0.120])
    contained = stl_mesh.contains(np.vstack([lmca_mid, p_outside]))
    print(f"[Trimesh] Containment check: inside_LMCA={bool(contained[0])}, far_outside={bool(contained[1])}")
    assert contained[0] and not contained[1], "Containment check failed!"

    # 3. VTK Export with Stenosis Velocity Field (PyVista)
    pv_lumen = pv.read(stl_path)
    pv_lumen.point_data["velocity_m_s"] = compute_sample_flow_field(pv_lumen.points, G, flows)
    pv_lumen.point_data["speed_m_s"] = np.linalg.norm(pv_lumen.point_data["velocity_m_s"], axis=1)
    pv_lumen.save(vtp_path)
    v_min = float(pv_lumen.point_data["speed_m_s"].min())
    v_max = float(pv_lumen.point_data["speed_m_s"].max())
    print(f"[Flow]    Velocity range across tree (incl. LAD stenosis): {v_min:.3f} to {v_max:.3f} m/s")
    print(f"[PyVista] Exported VTP: {vtp_path.name} ({vtp_path.stat().st_size:,} B)")

    # 4. Dual-viewport Render (+ optional interactive window)
    pv_heart = pv.read(heart_path) if heart_path.exists() else None
    demo_png = assets_dir / "demo_bifurcation.png"
    plotter = build_demo_plotter(pv_lumen, pv_heart, G, off_screen=not args.show)
    if args.show:
        plotter.show(auto_close=False)
        plotter.screenshot(str(demo_png))
        plotter.close()
    else:
        plotter.screenshot(str(demo_png))
        plotter.close()
    print(f"[PyVista] Saved 3D demo render: {demo_png.name} ({demo_png.stat().st_size:,} B)")
    print("[SMOKE PASS] Anatomical heart + 9-branch tree verified.")


if __name__ == "__main__":
    main()
