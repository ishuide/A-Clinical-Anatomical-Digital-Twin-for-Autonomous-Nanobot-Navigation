"""
Build the complete heart model: four-chamber heart with BOTH coronary trees (runs inside Blender).

Separate from the benchmark tree (exported_assets/coronary_topology.json stays untouched). Built in a
right-handed patient frame: +X patient right, +Y anterior, +Z superior (RAS), so the anatomy is correct
without display mirroring. The ventricles and great-vessel roots are the same sculpt as
smoke_blender_export.py, mirrored into this frame.

Coronary trees (each entered by its own catheter, so each is its own topology with its own root):
  left : LMCA -> LAD (prox, mid, distal with a 48% stenosis) + diagonals D1, D2;
         circumflex (LCx) in the left atrioventricular groove + obtuse marginal OM1
  right: RCA in the right atrioventricular groove -> acute marginal (AM);
         distal RCA to the crux -> posterior descending (PDA) + posterolateral (PL)

Exports to exported_assets/complete_heart/ (metres):
  complete_left_topology.json, complete_right_topology.json   centrelines + radii (simulation input)
  complete_left_lumen.stl, complete_right_lumen.stl           watertight lumen per tree
  complete_heart_body.stl                                     ventricles + aortic root + pulmonary trunk
and checks that the atria and great vessels added for the render (build_extras) cover no artery.

    D:\\Blender\\blender.exe --background --python scripts/build_complete_heart.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import blender_full_heart as bfh  # noqa: E402  (tube and mesh helpers)

import smoke_blender_export as sbe  # noqa: E402  (ventricle sculpt, branch drawing, lumen union)

OUT = ROOT / "exported_assets" / "complete_heart"
FRAME = "RAS: +X patient right, +Y anterior, +Z superior"

# Radii (m). Left tree as in smoke_blender_export.py; right tree sized for Murray's law at each split.
R = {"lmca": 0.00225, "lad_p": 0.00180, "lcx_p": 0.00176, "lad_m": 0.00152, "d1": 0.00130, "lad_d": 0.00126,
     "d2": 0.00112, "lcx_d": 0.00144, "om1": 0.00132,
     "rca_p": 0.00195, "am": 0.00105, "rca_d": 0.00165, "pda": 0.00125, "pl": 0.00118}

# Epicardial angles (theta around +Z from +X = patient right, towards +Y = anterior; phi from +Z).
A = {
    # left: the original sculpt's anterior tree, mirrored into RAS (theta -> pi - theta)
    "l_ostium": (1.79, 0.72), "bif_main": (1.86, 0.92), "bif_lad1": (2.02, 1.32), "bif_lad2": (2.12, 1.74),
    "lad_tip": (2.08, 2.24), "d1_tip": (2.66, 1.58), "d2_tip": (2.60, 2.04),
    # circumflex: left atrioventricular groove, round to the posterior-left wall
    "bif_lcx": (2.75, 1.00), "lcx_tip": (3.75, 1.12), "om1_tip": (3.15, 1.90),
    # right coronary: right atrioventricular groove to the acute margin, then posterior to the crux
    "r_ostium": (1.05, 0.90), "bif_am": (0.05, 1.15), "am_tip": (0.20, 1.95),
    "crux": (-1.05, 1.22), "pda_tip": (-1.20, 2.25), "pl_tip": (-1.95, 1.28),  # PL continues along the groove
}
OSTIUM = {"left": Vector((-0.008, 0.009, 0.036)), "right": Vector((0.0065, 0.0105, 0.030))}

# (name, start, end, r0, r1, bend, stenosis, from_ostium, u, v, n_pts)
TREES = {
    "left": [
        ("LMCA", "l_ostium", "bif_main", R["lmca"], R["lmca"] * 0.97, (0.0, 0.0), None, True, "root", "bif_main", 29),
        ("LAD_prox", "bif_main", "bif_lad1", R["lad_p"], R["lad_p"] * 0.95, (-0.04, 0.02), None, False,
         "bif_main", "bif_lad1", 29),
        ("LAD_mid", "bif_lad1", "bif_lad2", R["lad_m"], R["lad_m"] * 0.94, (0.04, 0.02), None, False,
         "bif_lad1", "bif_lad2", 29),
        ("LAD_dist", "bif_lad2", "lad_tip", R["lad_d"], R["lad_d"] * 0.80, (-0.05, 0.02), (0.45, 0.13, 0.48), False,
         "bif_lad2", "lad_dist_tip", 29),
        ("D1", "bif_lad1", "d1_tip", R["d1"], R["d1"] * 0.78, (0.06, -0.03), None, False, "bif_lad1", "d1_tip", 29),
        ("D2", "bif_lad2", "d2_tip", R["d2"], R["d2"] * 0.78, (0.05, -0.02), None, False, "bif_lad2", "d2_tip", 29),
        ("LCx_prox", "bif_main", "bif_lcx", R["lcx_p"], R["lcx_p"] * 0.95, (0.0, 0.05), None, False,
         "bif_main", "bif_lcx", 33),
        ("LCx_dist", "bif_lcx", "lcx_tip", R["lcx_d"], R["lcx_d"] * 0.80, (0.0, 0.05), None, False,
         "bif_lcx", "lcx_dist_tip", 41),
        ("OM1", "bif_lcx", "om1_tip", R["om1"], R["om1"] * 0.78, (0.08, 0.0), None, False, "bif_lcx", "om1_tip", 33),
    ],
    "right": [
        ("RCA_prox", "r_ostium", "bif_am", R["rca_p"], R["rca_p"] * 0.92, (0.0, 0.06), None, True, "root", "bif_am", 45),
        ("AM", "bif_am", "am_tip", R["am"], R["am"] * 0.78, (-0.05, 0.0), None, False, "bif_am", "am_tip", 33),
        ("RCA_dist", "bif_am", "crux", R["rca_d"], R["rca_d"] * 0.90, (0.0, 0.04), None, False, "bif_am", "bif_crux", 45),
        ("PDA", "crux", "pda_tip", R["pda"], R["pda"] * 0.78, (0.05, 0.0), None, False, "bif_crux", "pda_tip", 33),
        ("PL", "crux", "pl_tip", R["pl"], R["pl"] * 0.80, (0.0, 0.0), None, False, "bif_crux", "pl_tip", 33),
    ],
}
MURRAY = {  # bifurcation: (parent radius at the split, daughter, daughter)
    "left": {"bif_main": (R["lmca"] * 0.97, R["lad_p"], R["lcx_p"]),
             "bif_lad1": (R["lad_p"] * 0.95, R["lad_m"], R["d1"]),
             "bif_lad2": (R["lad_m"] * 0.94, R["lad_d"], R["d2"]),
             "bif_lcx": (R["lcx_p"] * 0.95, R["lcx_d"], R["om1"])},
    "right": {"bif_am": (R["rca_p"] * 0.92, R["rca_d"], R["am"]),
              "bif_crux": (R["rca_d"] * 0.90, R["pda"], R["pl"])},
}


def mirror_x(ob: bpy.types.Object) -> bpy.types.Object:
    """Mirror a mesh across x = 0 in place, keeping normals outward."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    for v in bm.verts:
        v.co.x = -v.co.x
    bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.update()
    return ob


def build_tree(side: str, ventricle: bpy.types.Object) -> tuple[bpy.types.Object, dict]:
    objs, edges = [], []
    for name, a0, a1, r0, r1, bend, sten, from_ostium, u, v, n_pts in TREES[side]:
        ob, length, cl, radii = sbe.create_epicardial_branch(
            f"{side}_{name}", ventricle, A[a0], A[a1], r0, r1, bend=bend, stenosis=sten,
            start_override=OSTIUM[side] if from_ostium else None, n_pts=n_pts)
        objs.append(ob)
        edges.append({"id": name, "u": u, "v": v, "radius": r0, "length": round(length, 6),
                      "has_stenosis": sten is not None, "centerline": cl, "local_radii": radii})
    lumen = sbe.union_and_smooth_lumen(objs[0], objs[1:])
    lumen.name = f"{side.capitalize()} coronary lumen"
    nodes: dict[str, dict] = {}
    for e in edges:
        if e["u"] not in nodes:
            nodes[e["u"]] = {"pos": e["centerline"][0], "type": "inlet" if e["u"] == "root" else "junction"}
        if e["v"] not in nodes:
            nodes[e["v"]] = {"pos": e["centerline"][-1], "type": "outlet" if e["v"].endswith("_tip") else "junction"}
    graph = {
        "units": "meters",
        "frame": FRAME,
        "tree": side,
        "source": "procedural complete heart (scripts/build_complete_heart.py)",
        "murray_law_errors_pct": {k: sbe.murray_error(*v) for k, v in MURRAY[side].items()},
        "nodes": nodes,
        "edges": edges,
        "mesh_stats": {"vertices": len(lumen.data.vertices), "polygons": len(lumen.data.polygons)},
    }
    return lumen, graph


def build_extras() -> dict[str, list[bpy.types.Object]]:
    """Atria, venae cavae, aortic arch and branches, pulmonary arteries and veins (mm, RAS). Render only."""
    atrium = bfh.brs._material("Atrial wall", "#b4544a")
    arterial = bfh.brs._material("Systemic arteries", "#c62f2f")
    venous = bfh.brs._material("Venous blood vessels", "#4b6fa8")
    mb = bpy.data.metaballs.new("Atria")
    mb.resolution, mb.render_resolution, mb.threshold = 1.2, 0.8, 0.6
    for co, size, radius in (
        ((30.0, -6.0, 42.0), (1.0, 1.0, 1.0), 19.0),    # right atrium
        ((23.0, 5.0, 46.0), (1.05, 0.8, 0.8), 12.0),    # right auricle
        ((-5.0, -23.0, 41.0), (1.4, 0.8, 0.8), 17.0),   # left atrium
        ((-23.0, 2.0, 41.0), (1.0, 0.85, 0.85), 11.0),  # left auricle
    ):
        el = mb.elements.new(type="ELLIPSOID")
        el.co, el.radius = co, radius
        el.size_x, el.size_y, el.size_z = size
    atria = bpy.data.objects.new("Atria", mb)
    bpy.context.collection.objects.link(atria)
    atria = bfh._as_mesh(atria)
    atria.data.materials.clear()
    atria.data.materials.append(atrium)
    out = {"atria": [atria], "arterial": [], "venous": []}
    for name, pts, r in (
        ("Aortic arch + descending aorta",
         [(-12, -7, 66), (-22, -14, 66), (-31, -26, 58), (-33, -33, 38), (-31, -33, 0), (-28, -31, -45)], 9.6),
        ("Brachiocephalic trunk", [(-9, -5, 66), (-4, -6, 84), (2, -7, 102)], 6.0),
        ("Left common carotid artery", [(-16, -10, 67), (-17, -12, 86), (-18, -13, 104)], 4.2),
        ("Left subclavian artery", [(-23, -16, 65), (-29, -19, 84), (-38, -20, 100)], 4.8),
        ("Left upper pulmonary vein", [(-14, -26, 44), (-28, -33, 48), (-42, -36, 50)], 5.0),
        ("Left lower pulmonary vein", [(-14, -26, 34), (-28, -33, 31), (-42, -36, 29)], 5.0),
        ("Right upper pulmonary vein", [(2, -26, 44), (12, -34, 48), (24, -38, 50)], 5.0),
        ("Right lower pulmonary vein", [(2, -26, 34), (12, -34, 31), (24, -38, 29)], 5.0),
    ):
        out["arterial"].append(bfh._as_mesh(bfh._vessel(name, pts, r, arterial)))
    for name, pts, r in (
        ("Left pulmonary artery", [(-15, 2, 52), (-28, -6, 57), (-42, -14, 52)], 7.0),
        ("Right pulmonary artery", [(-11, 0, 51), (2, -12, 54), (16, -16, 52), (34, -17, 48)], 7.0),
        ("Superior vena cava", [(30, -9, 52), (29, -10, 75), (28, -10, 100)], 9.5),
        ("Inferior vena cava", [(34, -20, 32), (37, -33, 22), (38, -36, -25)], 11.0),
    ):
        out["venous"].append(bfh._as_mesh(bfh._vessel(name, pts, r, venous)))
    for ob in (o for group in out.values() for o in group):
        bpy.ops.object.select_all(action="DESELECT")
        ob.select_set(True)
        bpy.context.view_layer.objects.active = ob
        bpy.ops.object.shade_smooth()
    return out


def clearance(graphs: dict, added: list[bpy.types.Object]) -> tuple[int, int, float, dict]:
    """Centreline points (both trees) inside, or within their lumen radius of, an added part."""
    n = bad = 0
    worst = math.inf
    where: dict[str, int] = {}
    for g in graphs.values():
        for e in g["edges"]:
            for p, r in zip(e["centerline"], e["local_radii"], strict=True):
                q, rr = Vector(p) * 1000.0, r * 1000.0
                gap, culprit = math.inf, ""
                for ob in added:
                    ok, loc, nor, _ = ob.closest_point_on_mesh(q)
                    if ok:
                        d = (q - loc).length
                        g_ob = -d if (q - loc).dot(nor) < 0 else d
                        if g_ob < gap:
                            gap, culprit = g_ob, ob.name
                n += 1
                worst = min(worst, gap - rr)
                if gap < rr:
                    bad += 1
                    key = f"{g['tree']}:{e['id']} / {culprit}"
                    where[key] = where.get(key, 0) + 1
    return bad, n, worst, where


def main() -> None:
    sbe.clear_scene()
    ventricle = mirror_x(sbe.create_ventricle_mesh())  # clean epicardium for projecting the arteries
    lumens, graphs = {}, {}
    for side in ("left", "right"):
        lumens[side], graphs[side] = build_tree(side, ventricle)
    body = mirror_x(sbe.add_great_vessels_to_heart(mirror_x(ventricle)))  # sculpt in its own frame, then RAS
    body.name = "Ventricles + aortic root + pulmonary trunk"

    OUT.mkdir(parents=True, exist_ok=True)
    for side in ("left", "right"):
        (OUT / f"complete_{side}_topology.json").write_text(json.dumps(graphs[side], indent=2), encoding="utf-8")
        sbe.export_selected(lumens[side], OUT / f"complete_{side}_lumen.stl", "stl")
        g = graphs[side]
        print(f"[complete] {side}: {len(g['nodes'])} nodes, {len(g['edges'])} edges, "
              f"outlets {sorted(k for k, v in g['nodes'].items() if v['type'] == 'outlet')}, "
              f"Murray errors % {g['murray_law_errors_pct']}, lumen {g['mesh_stats']}")
    sbe.export_selected(body, OUT / "complete_heart_body.stl", "stl")

    extras = build_extras()
    bad, n, worst, where = clearance(graphs, [o for group in extras.values() for o in group])
    for key, count in sorted(where.items()):
        print(f"[complete]   covered: {key}: {count} points")
    print(f"[complete] coronary centreline points covered by atria/great vessels: {bad} of {n} "
          f"(smallest clearance beyond the lumen wall: {worst:.1f} mm)")
    print(f"[complete] exported to {OUT}")


if __name__ == "__main__":
    main()
