"""Blender 5.3. Orthographic coronary atlas with frame-matched LCx coordinates."""

import json
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

out = Path(__file__).resolve().parents[1] / "results/animations"
lines = json.loads((out / "source0073.json").read_text())
track = json.loads((out / "lcx_refined.json").read_text())
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.samples = 18
sc.cycles.use_denoising = True
sc.render.resolution_x = sc.render.resolution_y = 1080
sc.render.resolution_percentage = 100
sc.render.fps = 24
sc.frame_end = len(track)
sc.world = bpy.data.worlds.new("Midnight")
sc.world.use_nodes = True
sc.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.003, 0.009, 0.017, 1)
sc.view_settings.view_transform = "AgX"


def material(name, color):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    tree = m.node_tree
    bs = tree.nodes["Principled BSDF"]
    bs.inputs["Base Color"].default_value = (*color, 1)
    bs.inputs["Roughness"].default_value = 0.34
    bs.inputs["Coat Weight"].default_value = 0.22
    noise = tree.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 48
    bump = tree.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.14
    bump.inputs["Distance"].default_value = 0.09
    tree.links.new(noise.outputs[0], bump.inputs["Height"])
    tree.links.new(bump.outputs[0], bs.inputs["Normal"])
    return m


red = material("Coronary", (0.48, 0.065, 0.052))
root = material("Aortic root", (0.36, 0.088, 0.064))
tree = json.loads((out.parents[1] / "exported_assets/vmr_cohort/0073_H_CORO_H.json").read_text())
lines = {k: v for k, v in lines.items() if not k.startswith("lc")}
for e in tree["edges"]:
    lines[e["id"]] = [
        [x * 1000, y * 1000, z * 1000, r * 1000]
        for (x, y, z), r in zip(e["centerline"], e["local_radii"], strict=True)
    ]
for name, pts in lines.items():
    if len(pts) < 2:
        continue
    curve = bpy.data.curves.new(name, "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = 1
    curve.bevel_resolution = 6
    sp = curve.splines.new("BEZIER")
    sp.bezier_points.add(len(pts) - 1)
    for p, row in zip(sp.bezier_points, pts, strict=True):
        p.co = row[:3]
        p.radius = row[3]
        p.handle_left_type = p.handle_right_type = "AUTO"
    curve.materials.append(root if name.startswith("Aorta") else red)
    obj = bpy.data.objects.new(name, curve)
    sc.collection.objects.link(obj)
    solid = obj.modifiers.new("Cut wall", "SOLIDIFY")
    solid.thickness = 0.23
center = Vector((-12, 9, -35))


def look(ob, offset):
    ob.location = center + Vector(offset)
    ob.rotation_euler = (center - ob.location).to_track_quat("-Z", "Y").to_euler()


bpy.ops.object.camera_add()
cam = sc.camera = bpy.context.object
cam.data.type = "ORTHO"
cam.data.ortho_scale = 147
cam.data.clip_end = 1000
look(cam, (-190, 175, 65))
for pos, power, color in [
    ((-55, -70, 100), 220000, (1, 0.86, 0.77)),
    ((70, 45, 40), 300000, (0.54, 0.8, 1)),
    ((-76, 38, -24), 105000, (1, 0.42, 0.29)),
]:
    bpy.ops.object.light_add(type="AREA")
    ob = bpy.context.object
    ob.data.energy = power
    ob.data.color = color
    ob.data.shape = "DISK"
    ob.data.size = 75
    look(ob, pos)
bpy.ops.object.empty_add(type="SPHERE")
marker = bpy.context.object
marker.name = "LCx | position in mm | overlay in dashboard"
marker.empty_display_size = 2
marker.show_in_front = True
bpy.context.view_layer.update()
for row in track:
    marker.location = row["position_mm"]
    marker.keyframe_insert("location", frame=row["frame"])
    x, y, _ = world_to_camera_view(sc, cam, Vector(marker.location))
    row["uv"] = [x, 1 - y]
    assert 0 < x < 1 and 0 < y < 1
(out / "atlas_track.json").write_text(json.dumps(track))
sc.frame_set(1)
sc.render.filepath = str(out / "Atlas0073.png")
bpy.ops.wm.save_as_mainfile(filepath=str(out / "Atlas0073.blend"))
bpy.ops.render.render(write_still=True)
