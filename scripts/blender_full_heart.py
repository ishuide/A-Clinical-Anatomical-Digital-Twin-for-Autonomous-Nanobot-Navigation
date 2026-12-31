"""
Four-chamber heart scene with animated microrobots in its coronary arteries (runs inside Blender).

Keeps the exported anatomy unchanged: exported_assets/heart_myocardium.stl (ventricles, aortic root,
pulmonary trunk) and exported_assets/coronary_lumen.stl (the coronary tree the simulation uses) are
imported as they are. Added around them, for appearance only: right and left atria with their
auricles, superior and inferior venae cavae, aortic arch with its three branches and the descending
aorta, left and right pulmonary arteries, and four pulmonary veins. The script checks that none of
the added parts covers a coronary artery.

Robots come from results/animations/full_heart_runs.json (scripts/simulate_full_heart.py): Graph-
Guided sent to each outlet, and one Passive Drift robot, all released from the same point.
Frame: +X patient left, +Y anterior, +Z superior; 1 Blender unit = 1 mm; 1 frame = 0.1 s.

Open in the Blender app (builds, saves results/animations/full_heart_scene.blend, starts playback):
    D:\\Blender\\blender.exe --python scripts/blender_full_heart.py
Headless with a test render of one frame:
    D:\\Blender\\blender.exe --background --python scripts/blender_full_heart.py -- --render-frame 120 out.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import blender_robot_scene as brs  # noqa: E402  (shared material/text helpers)

HOLD_FRAMES = 30
OUTLET_COLORS = {"d1_tip": "#2563eb", "d2_tip": "#16a34a", "lad_dist_tip": "#db2777",
                 "lcx_dist_tip": "#ea580c", "om1_tip": "#7c3aed"}
OUTLET_NAMES = {"d1_tip": "first diagonal (D1)", "d2_tip": "second diagonal (D2)",
                "lad_dist_tip": "distal LAD (past the stenosis)", "lcx_dist_tip": "distal circumflex (LCx)",
                "om1_tip": "obtuse marginal (OM1)"}
OUTCOME_TEXT = {"success": "reached", "wrong_outlet": "wrong outlet", "exited_inlet": "exited inlet",
                "timeout": "timed out"}


def _vessel(name: str, pts: list, radius: float, mat, taper: list | None = None) -> bpy.types.Object:
    """Smooth NURBS tube through `pts` (mm) with `radius` (mm), optionally tapered per point."""
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = radius
    cu.bevel_resolution = 8
    cu.use_fill_caps = True
    sp = cu.splines.new("NURBS")
    sp.points.add(len(pts) - 1)
    for i, p in enumerate(pts):
        sp.points[i].co = (*p, 1.0)
        sp.points[i].radius = taper[i] if taper else 1.0
    sp.use_endpoint_u = True
    sp.order_u = min(4, len(pts))
    ob = bpy.data.objects.new(name, cu)
    ob.data.materials.append(mat)
    bpy.context.collection.objects.link(ob)
    return ob


def _atria(mat) -> bpy.types.Object:
    """Both atria and auricles as one organic metaball body, posterior-superior to the ventricles."""
    mb = bpy.data.metaballs.new("Atria")
    mb.resolution = 1.2
    mb.render_resolution = 0.8
    mb.threshold = 0.6
    for co, size, radius in (
        ((-30.0, -6.0, 40.0), (1.0, 1.0, 1.1), 19.0),   # right atrium
        ((-23.0, 5.0, 45.0), (1.05, 0.8, 0.85), 12.0),  # right auricle, toward the aortic root
        ((5.0, -23.0, 40.0), (1.4, 0.8, 0.8), 17.0),    # left atrium, behind the aortic root
        ((23.0, 2.0, 41.0), (1.0, 0.85, 0.85), 11.0),   # left auricle, left of the pulmonary trunk
    ):
        el = mb.elements.new(type="ELLIPSOID")
        el.co = co
        el.radius = radius
        el.size_x, el.size_y, el.size_z = size
    ob = bpy.data.objects.new("Atria", mb)
    bpy.context.collection.objects.link(ob)
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.convert(target="MESH")
    ob = bpy.context.active_object
    bpy.ops.object.shade_smooth()
    ob.data.materials.clear()
    ob.data.materials.append(mat)
    return ob


def _import_stl(path: Path, name: str, mat) -> bpy.types.Object:
    bpy.ops.wm.stl_import(filepath=str(path))
    ob = bpy.context.active_object
    ob.name = name
    ob.scale = (1000.0, 1000.0, 1000.0)  # metres -> mm
    bpy.ops.object.shade_smooth()
    ob.data.materials.append(mat)
    return ob


def _as_mesh(ob: bpy.types.Object) -> bpy.types.Object:
    if ob.type == "MESH":
        return ob
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.convert(target="MESH")
    return bpy.context.active_object


def check_arteries_clear(added: list[bpy.types.Object]) -> tuple[int, int, float]:
    """Count coronary centreline points that lie inside, or closer than their lumen radius to, an added part."""
    topo = json.loads((ROOT / "exported_assets" / "coronary_topology.json").read_text(encoding="utf-8"))
    n = bad = 0
    worst = float("inf")
    for e in topo["edges"]:
        for p, r in zip(e["centerline"], e["local_radii"], strict=True):
            q = Vector(p) * 1000.0
            rr = r * 1000.0
            n += 1
            gap = float("inf")
            for ob in added:
                ok, loc, nor, _ = ob.closest_point_on_mesh(q)
                if ok:
                    d = (q - loc).length
                    gap = min(gap, -d if (q - loc).dot(nor) < 0 else d)
            worst = min(worst, gap - rr)
            if gap < rr:
                bad += 1
    return bad, n, worst


def build(runs: dict) -> None:
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    scene = bpy.context.scene
    world = bpy.data.worlds.new("World")
    world.color = (0.93, 0.93, 0.95)
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.93, 0.93, 0.95, 1.0)
    scene.world = world
    scene.view_settings.view_transform = "Standard"
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 0.001
    scene.unit_settings.length_unit = "MILLIMETERS"
    scene.render.resolution_x, scene.render.resolution_y = 1600, 1200

    muscle = brs._material("Myocardium", "#9b3b34")
    atrium = brs._material("Atrial wall", "#b4544a")
    arterial = brs._material("Systemic arteries", "#c62f2f")
    venous = brs._material("Venous blood vessels", "#4b6fa8")
    _import_stl(ROOT / "exported_assets" / "heart_myocardium.stl", "Ventricles + aortic root + pulmonary trunk",
                muscle)
    _import_stl(ROOT / "exported_assets" / "coronary_lumen.stl", "Coronary arteries (simulated)",
                brs._material("Coronary lumen", "#ff4d6d", alpha=0.42))

    added = [_atria(atrium)]
    # Aortic arch continues from the exported ascending aorta, then descends behind the heart
    added.append(_vessel("Aortic arch + descending aorta",
                         [(12, -7, 66), (22, -14, 66), (31, -26, 58), (33, -33, 38), (31, -33, 0), (28, -31, -45)],
                         9.6, arterial))
    for name, pts, r in (
        ("Brachiocephalic trunk", [(9, -5, 66), (4, -6, 84), (-2, -7, 102)], 6.0),
        ("Left common carotid artery", [(16, -10, 67), (17, -12, 86), (18, -13, 104)], 4.2),
        ("Left subclavian artery", [(23, -16, 65), (29, -19, 84), (38, -20, 100)], 4.8),
    ):
        added.append(_vessel(name, pts, r, arterial))
    for name, pts, r in (
        ("Left pulmonary artery", [(15, 2, 52), (28, -6, 57), (42, -14, 52)], 7.0),
        ("Right pulmonary artery", [(11, 0, 51), (-2, -12, 54), (-16, -16, 52), (-34, -17, 48)], 7.0),
    ):
        added.append(_vessel(name, pts, r, venous))
    added.append(_vessel("Superior vena cava", [(-30, -9, 50), (-29, -10, 75), (-28, -10, 100)], 9.5, venous))
    added.append(_vessel("Inferior vena cava", [(-31, -13, 28), (-33, -17, 5), (-34, -19, -25)], 11.0, venous))
    for name, pts in (
        ("Left upper pulmonary vein", [(14, -26, 44), (28, -33, 48), (42, -36, 50)]),
        ("Left lower pulmonary vein", [(14, -26, 34), (28, -33, 31), (42, -36, 29)]),
        ("Right upper pulmonary vein", [(-2, -26, 44), (-12, -34, 48), (-24, -38, 50)]),
        ("Right lower pulmonary vein", [(-2, -26, 34), (-12, -34, 31), (-24, -38, 29)]),
    ):
        added.append(_vessel(name, pts, 5.0, arterial))
    added = [_as_mesh(ob) for ob in added]
    for ob in added:
        bpy.ops.object.select_all(action="DESELECT")
        ob.select_set(True)
        bpy.context.view_layer.objects.active = ob
        bpy.ops.object.shade_smooth()
    bad, n, worst = check_arteries_clear(added)
    print(f"[full_heart] coronary centreline points covered by added anatomy: {bad} of {n} "
          f"(smallest clearance beyond the lumen wall: {worst:.1f} mm)")

    # Robots: Graph-Guided to every outlet plus one Passive Drift, same release point
    n_frames = max(len(t["t"]) for t in runs["tracks"])
    scene.frame_start, scene.frame_end = 1, n_frames + HOLD_FRAMES
    scene.render.fps = 20  # 2x simulated speed
    lines = []
    for tr in runs["tracks"]:
        if tr["target"] is None:
            color, label, bot_r, trail_r = "#334155", "Passive Drift (no steering)", 1.15, 0.45
        else:
            color, label = OUTLET_COLORS[tr["target"]], f"Graph-Guided to {OUTLET_NAMES[tr['target']]}"
            bot_r, trail_r = 0.95, 0.3
        mat = brs._material(label, color, emit=0.6)
        k = len(tr["p"])
        trail = brs._curve(f"Trail - {label}", [(tr["p"], 1.0)], trail_r, mat)
        trail.data.bevel_factor_mapping_end = "SEGMENTS"
        for frame, fac in ((1, 0.0), (k, 1.0)):
            trail.data.bevel_factor_end = fac
            trail.data.keyframe_insert("bevel_factor_end", frame=frame)
        bot = brs._sphere(f"Robot - {label}", tr["p"][0], bot_r, mat)
        for i, p in enumerate(tr["p"]):
            bot.location = p
            bot.keyframe_insert("location", frame=i + 1)
        lines.append((f"{label}: {OUTCOME_TEXT[tr['outcome']]} at {tr['t'][-1]:.1f} s", mat))
    for name, p in runs["outlets"].items():
        brs._sphere(f"Outlet {name}", p, 1.6, brs._material(f"Outlet {name}", OUTLET_COLORS[name], alpha=0.6))

    # The procedural model is built in a mirrored (left-handed) frame: seen from the front, its apex
    # points to the viewer's left. Mirror X for display only, so the anterior view reads like a real
    # heart (apex and descending aorta on the viewer's right, venae cavae on the left). Data unchanged.
    mirror = bpy.data.objects.new("Display mirror (X flipped for anterior view)", None)
    bpy.context.collection.objects.link(mirror)
    mirror.scale = (-1.0, 1.0, 1.0)
    for ob in list(bpy.data.objects):
        if ob is not mirror and ob.parent is None and ob.type in {"MESH", "CURVE", "META"}:
            ob.parent = mirror

    # Camera: anterior view, heart on the left, legend on the right
    cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    cam.data.lens = 50
    cam.data.clip_start, cam.data.clip_end = 1.0, 5000.0
    bpy.context.collection.objects.link(cam)
    cam.location = (-48.0, 340.0, 28.0)
    cam.rotation_euler = (1.5708, 0.0, 3.14159)
    scene.camera = cam
    for rot, energy in (((0.9, 0.0, 2.6), 3.5), ((1.2, 0.0, -0.6), 1.5)):
        sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
        sun.data.energy = energy
        sun.rotation_euler = rot
        bpy.context.collection.objects.link(sun)

    ink = brs._material("Ink", "#1e293b", emit=1.0)
    brs._text("Four-chamber heart (anterior view) with microrobots in the left coronary tree", cam,
              -3.45, 2.42, 0.15, ink)
    brs._text(f"Blood flow 2% of rest (balloon), seed {runs['seed']}.  1 frame = 0.1 s, plays at 2x.",
              cam, -3.45, 2.2, 0.1, ink)
    for j, (text, mat) in enumerate(lines):
        brs._text(text, cam, 0.55, 1.6 - 0.2 * j, 0.095, mat)
    y0 = 1.6 - 0.2 * len(lines) - 0.12
    for j, text in enumerate((
        "Simulated: coronary arteries only (pink, see-through).",
        "Atria, venae cavae, aortic arch, pulmonary arteries and veins",
        "are added for anatomy and are not simulated. Static heart (no beat).",
        "Red = oxygenated, blue = deoxygenated blood vessels.",
        "Robots drawn enlarged (true diameter 10 um).",
        "Display mirrored left-right so the view matches real anatomy.",
    )):
        brs._text(text, cam, 0.55, y0 - 0.16 * j, 0.075, ink)
    scene.frame_set(1)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    runs_path = Path(argv[argv.index("--runs") + 1]) if "--runs" in argv else (
        ROOT / "results" / "animations" / "full_heart_runs.json")
    runs = json.loads(runs_path.read_text(encoding="utf-8"))
    edit = bpy.context.preferences.edit
    old = edit.keyframe_new_interpolation_type
    edit.keyframe_new_interpolation_type = "LINEAR"
    try:
        build(runs)
    finally:
        edit.keyframe_new_interpolation_type = old
    blend = ROOT / "results" / "animations" / "full_heart_scene.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend))
    print(f"[full_heart] saved {blend}")
    if "--render-frame" in argv:
        k = argv.index("--render-frame")
        scene = bpy.context.scene
        scene.frame_set(int(argv[k + 1]))
        scene.render.filepath = str(Path(argv[k + 2]).resolve())
        bpy.ops.render.render(write_still=True)
        print(f"[full_heart] rendered frame {argv[k + 1]}")
    if not bpy.app.background:
        bpy.app.timers.register(brs._start_viewport, first_interval=1.0)


if __name__ == "__main__":
    main()
