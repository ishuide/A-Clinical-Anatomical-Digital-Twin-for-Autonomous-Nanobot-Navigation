"""
smoke_blender_export.py
=======================
Clinical-grade Phase 1 -> Phase 2 generator for Cardio-Env 2.0.
Creates a sculpted anatomical heart + aortic root in Blender, projects a
multi-generation NURBS coronary arterial tree (LMCA -> LAD + LCx -> D1, D2,
OM1) onto the epicardial surface with a localized stenosis on LAD_dist, and
exports:
  1. exported_assets/coronary_lumen.stl      (single watertight manifold lumen)
  2. exported_assets/coronary_lumen.obj      (surface mesh)
  3. exported_assets/heart_myocardium.stl    (sculpted heart + aortic root mesh)
  4. exported_assets/coronary_topology.json  (vascular graph G=(V, E) + centerlines)

Run headlessly:
    D:/Blender/blender.exe --background --python smoke_blender_export.py
"""

import json
import math
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector


def clear_scene() -> None:
    """Reset Blender scene for reproducible headless execution."""
    bpy.ops.wm.read_factory_settings(use_empty=True)


def create_ventricle_mesh() -> bpy.types.Object:
    """
    Sculpt the muscular ventricular myocardium (separate from great vessels)
    so coronary centerlines project cleanly onto the epicardial wall.
    """
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=5, radius=1.0)

    for v in bm.verts:
        x, y, z = v.co.x, v.co.y, v.co.z
        rx, ry, rz = 0.035, 0.030, 0.045

        taper = 1.0 - 0.44 * max(0.0, -z) ** 1.25 + 0.05 * max(0.0, z)
        z_shaped = z * rz
        if z > 0.50:
            z_shaped -= 0.009 * ((z - 0.50) / 0.50) ** 2

        px = x * rx * taper
        py = y * ry * taper
        pz = z_shaped

        # Anatomical apex tilt toward left-anterior-inferior (+X, +Y, -Z)
        apex_weight = max(0.0, 0.35 - z) / 1.35
        px += 0.015 * (apex_weight ** 1.35)
        py += 0.008 * (apex_weight ** 1.35)

        # Gentle anterior interventricular sulcus groove
        if y > 0.15 and -0.75 < z < 0.55:
            groove = math.exp(-((x - 0.10) / 0.22) ** 2) * (y ** 0.7)
            py -= 0.0020 * groove

        v.co = Vector((px, py, pz))

    heart_mesh = bpy.data.meshes.new("Ventricle_Data")
    bm.to_mesh(heart_mesh)
    bm.free()
    ventricle_obj = bpy.data.objects.new("VentricleBase", heart_mesh)
    bpy.context.collection.objects.link(ventricle_obj)
    return ventricle_obj


def add_great_vessels_to_heart(ventricle_obj: bpy.types.Object) -> bpy.types.Object:
    """Attach sculpted Ascending Aorta & Pulmonary Trunk onto the ventricular base."""
    # Duplicate ventricle so coronary projection can keep using the clean ventricle if needed
    # (here we join into heart_obj after centerlines are projected)
    aorta_curve = bpy.data.curves.new("AortaCurve", type="CURVE")
    aorta_curve.dimensions = "3D"
    aorta_curve.bevel_depth = 0.0110
    aorta_curve.bevel_resolution = 20
    aorta_curve.use_fill_caps = True

    sp = aorta_curve.splines.new("NURBS")
    aorta_pts = [
        (-0.002, 0.001, 0.022, 0.95),   # Aortic root seated in base
        (0.000, 0.002, 0.038, 1.02),    # Sinuses of Valsalva
        (0.003, 0.000, 0.056, 0.96),    # Ascending aorta
        (0.012, -0.007, 0.068, 0.92),   # Proximal arch
        (0.024, -0.015, 0.064, 0.86),   # Arch crest curving posteriorly
    ]
    sp.points.add(len(aorta_pts) - 1)
    for i, (ax, ay, az, ar) in enumerate(aorta_pts):
        sp.points[i].co = (ax, ay, az, 1.0)
        sp.points[i].radius = ar
    sp.use_endpoint_u = True
    sp.order_u = 4

    aorta_obj = bpy.data.objects.new("AortaArch", aorta_curve)
    bpy.context.collection.objects.link(aorta_obj)
    bpy.ops.object.select_all(action="DESELECT")
    aorta_obj.select_set(True)
    bpy.context.view_layer.objects.active = aorta_obj
    bpy.ops.object.convert(target="MESH")
    aorta_mesh_obj = bpy.context.active_object

    pulm_curve = bpy.data.curves.new("PulmonaryCurve", type="CURVE")
    pulm_curve.dimensions = "3D"
    pulm_curve.bevel_depth = 0.0092
    pulm_curve.bevel_resolution = 20
    pulm_curve.use_fill_caps = True

    psp = pulm_curve.splines.new("NURBS")
    pulm_pts = [
        (-0.009, 0.010, 0.020, 0.95),
        (-0.004, 0.013, 0.036, 1.00),
        (0.006, 0.009, 0.050, 0.92),
        (0.017, 0.002, 0.053, 0.84),
    ]
    psp.points.add(len(pulm_pts) - 1)
    for i, (px, py, pz, pr) in enumerate(pulm_pts):
        psp.points[i].co = (px, py, pz, 1.0)
        psp.points[i].radius = pr
    psp.use_endpoint_u = True
    psp.order_u = 4

    pulm_obj = bpy.data.objects.new("PulmonaryTrunk", pulm_curve)
    bpy.context.collection.objects.link(pulm_obj)
    bpy.ops.object.select_all(action="DESELECT")
    pulm_obj.select_set(True)
    bpy.context.view_layer.objects.active = pulm_obj
    bpy.ops.object.convert(target="MESH")
    pulm_mesh_obj = bpy.context.active_object

    bpy.ops.object.select_all(action="DESELECT")
    ventricle_obj.select_set(True)
    aorta_mesh_obj.select_set(True)
    pulm_mesh_obj.select_set(True)
    bpy.context.view_layer.objects.active = ventricle_obj
    bpy.ops.object.join()

    remesh = ventricle_obj.modifiers.new(name="HeartRemesh", type="REMESH")
    remesh.mode = "VOXEL"
    remesh.voxel_size = 0.00070
    remesh.use_smooth_shade = True
    bpy.ops.object.modifier_apply(modifier=remesh.name)

    smooth = ventricle_obj.modifiers.new(name="HeartSmooth", type="CORRECTIVE_SMOOTH")
    smooth.factor = 0.55
    smooth.iterations = 8
    bpy.ops.object.modifier_apply(modifier=smooth.name)

    ventricle_obj.name = "HeartMyocardium"
    return ventricle_obj


def surface_point_from_angles(
    heart_obj: bpy.types.Object,
    theta: float,
    phi: float,
    radial_offset: float,
) -> Vector:
    """Cast a ray/query closest point on the sculpted heart surface and offset outward."""
    # Direction from cardiac center (0, 0, 0.004)
    center = Vector((0.0, 0.0, 0.004))
    direction = Vector((
        math.sin(phi) * math.cos(theta),
        math.sin(phi) * math.sin(theta),
        math.cos(phi),
    )).normalized()

    probe = center + direction * 0.12
    hit, loc, normal, _ = heart_obj.closest_point_on_mesh(probe)
    if hit:
        return loc + normal.normalized() * radial_offset
    return center + direction * 0.035


def create_epicardial_branch(
    name: str,
    ventricle_obj: bpy.types.Object,
    ang_start: tuple[float, float],
    ang_end: tuple[float, float],
    r_start: float,
    r_end: float,
    bend: tuple[float, float] = (0.0, 0.0),
    stenosis: tuple[float, float, float] | None = None,
    start_override: Vector | None = None,
    n_pts: int = 29,
    bevel_resolution: int = 18,
) -> tuple[bpy.types.Object, float, list[list[float]], list[float]]:
    """Create a smooth NURBS vessel hugging the sculpted epicardium."""
    pts: list[Vector] = []
    local_radii: list[float] = []

    for i in range(n_pts):
        t = i / (n_pts - 1)
        s_bend = math.sin(math.pi * t)
        theta = (1.0 - t) * ang_start[0] + t * ang_end[0] + bend[0] * s_bend
        phi = (1.0 - t) * ang_start[1] + t * ang_end[1] + bend[1] * s_bend

        r = (1.0 - t) * r_start + t * r_end
        if stenosis is not None:
            t_c, width, severity = stenosis
            r *= 1.0 - severity * math.exp(-(((t - t_c) / width) ** 2))

        epicard_pt = surface_point_from_angles(ventricle_obj, theta, phi, radial_offset=r * 0.90)
        if start_override is not None:
            # Smoothly blend from aortic ostium onto epicardium
            w = math.sin(min(1.0, t / 0.85) * (math.pi / 2.0))
            pos = start_override.lerp(epicard_pt, w)
        else:
            pos = epicard_pt

        pts.append(pos)
        local_radii.append(round(r, 7))

    # 3-pass Laplacian smoothing on interior centerline points to remove surface ripples
    for _ in range(3):
        smoothed = [pts[0]]
        for i in range(1, len(pts) - 1):
            avg = (pts[i - 1] + pts[i] * 2.0 + pts[i + 1]) * 0.25
            if start_override is None:
                hit, loc, normal, _ = ventricle_obj.closest_point_on_mesh(avg)
                if hit:
                    avg = loc + normal.normalized() * (local_radii[i] * 0.90)
            smoothed.append(avg)
        smoothed.append(pts[-1])
        pts = smoothed

    curve_data = bpy.data.curves.new(f"{name}_Curve", type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.resolution_u = 24
    curve_data.bevel_depth = r_start
    curve_data.bevel_resolution = bevel_resolution
    curve_data.use_fill_caps = True

    spline = curve_data.splines.new("NURBS")
    spline.points.add(n_pts - 1)
    spline.use_endpoint_u = True
    spline.order_u = 4

    for i, pos in enumerate(pts):
        spline.points[i].co = (pos.x, pos.y, pos.z, 1.0)
        spline.points[i].radius = local_radii[i] / r_start

    # Extract true evaluated NURBS centerline (rather than raw control polygon)
    eval_curve = curve_data.copy()
    eval_curve.bevel_depth = 0.0
    eval_curve.use_fill_caps = False
    eval_obj = bpy.data.objects.new(f"{name}_EvalCL", eval_curve)
    bpy.context.collection.objects.link(eval_obj)
    bpy.ops.object.select_all(action="DESELECT")
    eval_obj.select_set(True)
    bpy.context.view_layer.objects.active = eval_obj
    bpy.ops.object.convert(target="MESH")
    dense_pts = [v.co.copy() for v in eval_obj.data.vertices]
    bpy.data.objects.remove(eval_obj, do_unlink=True)
    bpy.data.curves.remove(eval_curve)

    centerline: list[list[float]] = []
    if len(dense_pts) >= 2:
        for i in range(n_pts):
            idx_f = (i / (n_pts - 1)) * (len(dense_pts) - 1)
            k0 = min(int(math.floor(idx_f)), len(dense_pts) - 2)
            alpha = idx_f - k0
            p_eval = dense_pts[k0].lerp(dense_pts[k0 + 1], alpha)
            centerline.append([round(p_eval.x, 6), round(p_eval.y, 6), round(p_eval.z, 6)])
    else:
        centerline = [[round(p.x, 6), round(p.y, 6), round(p.z, 6)] for p in pts]

    obj = bpy.data.objects.new(name, curve_data)
    bpy.context.collection.objects.link(obj)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.convert(target="MESH")

    arc_len = 0.0
    for i in range(1, len(centerline)):
        p0, p1 = centerline[i - 1], centerline[i]
        arc_len += math.sqrt(sum((p1[k] - p0[k]) ** 2 for k in range(3)))

    return bpy.context.active_object, arc_len, centerline, local_radii


def union_and_smooth_lumen(base_obj: bpy.types.Object, others: list[bpy.types.Object]) -> bpy.types.Object:
    """Join all branches and voxel-remesh into a single smooth watertight manifold."""
    bpy.ops.object.select_all(action="DESELECT")
    base_obj.select_set(True)
    for other in others:
        other.select_set(True)
    bpy.context.view_layer.objects.active = base_obj
    bpy.ops.object.join()

    remesh = base_obj.modifiers.new(name="WatertightRemesh", type="REMESH")
    remesh.mode = "VOXEL"
    remesh.voxel_size = 0.00020  # 0.20 mm smooth manifold
    remesh.use_smooth_shade = True
    bpy.ops.object.modifier_apply(modifier=remesh.name)

    smooth = base_obj.modifiers.new(name="ArterialSmooth", type="CORRECTIVE_SMOOTH")
    smooth.factor = 0.50
    smooth.iterations = 5
    bpy.ops.object.modifier_apply(modifier=smooth.name)

    # Remove any tiny stray voxel islands so the lumen is strictly a single manifold body
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="DESELECT")
    bpy.ops.mesh.select_mode(type="VERT")
    bm = bmesh.from_edit_mesh(base_obj.data)
    bm.verts.ensure_lookup_table()
    visited = set()
    components = []
    for v in bm.verts:
        if v.index in visited:
            continue
        comp = []
        stack = [v]
        visited.add(v.index)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for e in cur.link_edges:
                other = e.other_vert(cur)
                if other.index not in visited:
                    visited.add(other.index)
                    stack.append(other)
        components.append(comp)
    if len(components) > 1:
        components.sort(key=len, reverse=True)
        to_delete = [v for comp in components[1:] for v in comp]
        bmesh.ops.delete(bm, geom=to_delete, context="VERTS")
        bmesh.update_edit_mesh(base_obj.data)
    bpy.ops.object.mode_set(mode="OBJECT")

    base_obj.name = "CoronaryLumen_Mesh"
    return base_obj


def murray_error(r_parent: float, r_d1: float, r_d2: float) -> float:
    """Percentage deviation from Murray's Law r0^3 = r1^3 + r2^3."""
    expected = (r_d1**3 + r_d2**3) ** (1.0 / 3.0)
    return round(abs(r_parent - expected) / r_parent * 100.0, 3)


def build_coronary_tree() -> tuple[bpy.types.Object, bpy.types.Object, dict]:
    """Build the sculpted heart + 9-branch Murray-compliant epicardial coronary tree."""
    ventricle_obj = create_ventricle_mesh()

    # Anterior-left epicardium angles (theta around +Z from +X; phi from +Z; +Y is anterior)
    ang_ostium = (1.35, 0.72)      # Projection reference near aortic root
    ang_bif_main = (1.28, 0.92)    # LMCA -> LAD + LCx cleanly below great vessels
    ang_bif_lad1 = (1.12, 1.32)    # LAD -> LAD_mid + D1
    ang_bif_lad2 = (1.02, 1.74)    # LAD_mid -> LAD_dist + D2
    ang_lad_dist = (1.06, 2.24)    # Distal LAD reaching apex
    ang_d1 = (0.48, 1.58)          # First Diagonal (D1)
    ang_d2 = (0.54, 2.04)          # Second Diagonal (D2)
    ang_bif_lcx = (1.88, 1.10)     # LCx -> LCx_dist + OM1
    ang_lcx_dist = (2.68, 1.42)    # Distal LCx wrapping left lateral wall
    ang_om1 = (2.05, 1.82)         # First Obtuse Marginal (OM1)

    # Left coronary ostium emerging directly from the left Sinus of Valsalva
    ostium_pos = Vector((0.008, 0.009, 0.036))

    r_lmca = 0.00225
    r_lad_p = 0.00180
    r_lcx_p = 0.00176
    r_lad_m = 0.00152
    r_d1 = 0.00130
    r_lad_d = 0.00126
    r_d2 = 0.00112
    r_lcx_d = 0.00144
    r_om1 = 0.00132

    branches_spec = [
        ("LMCA", ang_ostium, ang_bif_main, r_lmca, r_lmca * 0.97, (0.0, 0.0), None, ostium_pos, "root", "bif_main"),
        ("LAD_prox", ang_bif_main, ang_bif_lad1, r_lad_p, r_lad_p * 0.95, (0.04, 0.02), None, None, "bif_main", "bif_lad1"),
        ("LAD_mid", ang_bif_lad1, ang_bif_lad2, r_lad_m, r_lad_m * 0.94, (-0.04, 0.02), None, None, "bif_lad1", "bif_lad2"),
        # 48% localized stenosis along LAD_dist
        ("LAD_dist", ang_bif_lad2, ang_lad_dist, r_lad_d, r_lad_d * 0.80, (0.05, 0.02), (0.45, 0.13, 0.48), None, "bif_lad2", "lad_dist_tip"),
        ("D1", ang_bif_lad1, ang_d1, r_d1, r_d1 * 0.78, (-0.06, -0.03), None, None, "bif_lad1", "d1_tip"),
        ("D2", ang_bif_lad2, ang_d2, r_d2, r_d2 * 0.78, (-0.05, -0.02), None, None, "bif_lad2", "d2_tip"),
        ("LCx_prox", ang_bif_main, ang_bif_lcx, r_lcx_p, r_lcx_p * 0.95, (0.05, 0.02), None, None, "bif_main", "bif_lcx"),
        ("LCx_dist", ang_bif_lcx, ang_lcx_dist, r_lcx_d, r_lcx_d * 0.80, (0.05, 0.04), None, None, "bif_lcx", "lcx_dist_tip"),
        ("OM1", ang_bif_lcx, ang_om1, r_om1, r_om1 * 0.78, (-0.06, 0.03), None, None, "bif_lcx", "om1_tip"),
    ]

    mesh_objs = []
    edges_meta = []
    for name, a0, a1, r0, r1, bend, sten, s_over, u, v in branches_spec:
        obj, length, cl, radii = create_epicardial_branch(
            name, ventricle_obj, a0, a1, r0, r1, bend=bend, stenosis=sten, start_override=s_over
        )
        mesh_objs.append(obj)
        edges_meta.append({
            "id": name,
            "u": u,
            "v": v,
            "radius": r0,
            "length": round(length, 6),
            "has_stenosis": sten is not None,
            "centerline": cl,
            "local_radii": radii,
        })

    lumen_mesh = union_and_smooth_lumen(mesh_objs[0], mesh_objs[1:])
    heart_obj = add_great_vessels_to_heart(ventricle_obj)

    # Node coordinates match exact start/end of exported centerlines
    nodes_meta: dict[str, dict] = {}
    for edge in edges_meta:
        u, v = edge["u"], edge["v"]
        if u not in nodes_meta:
            nodes_meta[u] = {"pos": edge["centerline"][0], "type": "inlet" if u == "root" else "junction"}
        if v not in nodes_meta:
            is_tip = v.endswith("_tip")
            nodes_meta[v] = {"pos": edge["centerline"][-1], "type": "outlet" if is_tip else "junction"}

    graph = {
        "units": "meters",
        "murray_law_errors_pct": {
            "bif_main": murray_error(r_lmca * 0.97, r_lad_p, r_lcx_p),
            "bif_lad1": murray_error(r_lad_p * 0.95, r_lad_m, r_d1),
            "bif_lad2": murray_error(r_lad_m * 0.94, r_lad_d, r_d2),
            "bif_lcx": murray_error(r_lcx_p * 0.95, r_lcx_d, r_om1),
        },
        "nodes": nodes_meta,
        "edges": edges_meta,
        "mesh_stats": {
            "vertices": len(lumen_mesh.data.vertices),
            "polygons": len(lumen_mesh.data.polygons),
        },
    }
    return lumen_mesh, heart_obj, graph


def export_selected(obj: bpy.types.Object, filepath: Path, fmt: str) -> None:
    """Export a single Blender object as STL or OBJ."""
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    if fmt == "stl":
        bpy.ops.wm.stl_export(filepath=str(filepath), export_selected_objects=True)
    elif fmt == "obj":
        bpy.ops.wm.obj_export(filepath=str(filepath), export_selected_objects=True)


def export_assets(
    lumen_mesh: bpy.types.Object,
    heart_mesh: bpy.types.Object,
    graph: dict,
    out_dir: Path,
) -> None:
    """Export lumen STL/OBJ, myocardium STL, and topology JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "coronary_topology.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(graph, f, indent=2)

    export_selected(lumen_mesh, out_dir / "coronary_lumen.stl", "stl")
    export_selected(lumen_mesh, out_dir / "coronary_lumen.obj", "obj")
    export_selected(heart_mesh, out_dir / "heart_myocardium.stl", "stl")

    print(f"[Blender] Exported 9-branch anatomical tree ({graph['mesh_stats']})")
    print(f"[Blender] Murray errors (%): {graph['murray_law_errors_pct']}")


if __name__ == "__main__":
    clear_scene()
    output_dir = Path(__file__).resolve().parent / "exported_assets"
    lumen, heart, topology = build_coronary_tree()
    export_assets(lumen, heart, topology, output_dir)
    print("[Blender] Anatomical heart + coronary tree export complete.")
