"""Blender 5.3. A single CT snapshot, synthetic twist and a recorded LAD replay."""

import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

d = Path(__file__).resolve().parents[1] / "results/ct66"
data = json.loads((d / "constrained.json").read_text())
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.get_devices()
for dev in prefs.devices:
    dev.use = dev.type == "OPTIX"
sc.cycles.device = "GPU"
sc.cycles.samples = 6
sc.cycles.use_denoising = True
sc.render.resolution_x = 1280
sc.render.resolution_y = 720
sc.render.resolution_percentage = 100
sc.render.fps = 24
sc.frame_end = 121
sc.world = bpy.data.worlds.new("Night")
sc.world.use_nodes = True
sc.world.node_tree.nodes["Background"].inputs[0].default_value = (0.005, 0.014, 0.025, 1)
sc.view_settings.view_transform = "AgX"


def mat(name, color):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    tree = m.node_tree
    bs = tree.nodes["Principled BSDF"]
    bs.inputs["Base Color"].default_value = (*color, 1)
    bs.inputs["Roughness"].default_value = 0.44
    bs.inputs["Coat Weight"].default_value = 0.2
    noise = tree.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 53
    bump = tree.nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.48
    bump.inputs["Strength"].default_value = 0.36
    mix = tree.nodes.new("ShaderNodeMixRGB")
    mix.inputs[1].default_value = (*(x * 0.45 for x in color), 1)
    mix.inputs[2].default_value = (*(x * 1.4 for x in color), 1)
    tree.links.new(noise.outputs[0], mix.inputs[0])
    tree.links.new(mix.outputs[0], bs.inputs["Base Color"])
    tree.links.new(noise.outputs[0], bump.inputs["Height"])
    tree.links.new(bump.outputs[0], bs.inputs["Normal"])
    return m


center = Vector((-33, 193, -164))


def look(ob, offset):
    ob.location = center + Vector(offset)
    ob.rotation_euler = (center - ob.location).to_track_quat("-Z", "Y").to_euler()


bpy.ops.object.camera_add()
cam = sc.camera = bpy.context.object
cam.data.type = "ORTHO"
cam.data.ortho_scale = 300
cam.data.shift_x = -0.125
look(cam, (-202, 355, 29))
for pos, power, color in [
    ((-135, 115, 180), 510000, (1, 0.87, 0.78)),
    ((110, -95, 100), 640000, (0.47, 0.76, 1)),
    ((110, 145, -25), 210000, (1, 0.45, 0.4)),
]:
    bpy.ops.object.light_add(type="AREA")
    ob = bpy.context.object
    ob.data.energy = power
    ob.data.color = color
    ob.data.shape = "DISK"
    ob.data.size = 115
    look(ob, pos)


def twist(p):
    q = p - np.array(center)
    w = np.clip((19 - q[..., 2]) / 84, 0, 1)
    theta = w * 0.13
    a, b = np.cos(theta) * (1 - 0.115 * w), np.sin(theta) * (1 - 0.115 * w)
    return np.stack(
        [a * q[..., 0] - b * q[..., 1], b * q[..., 0] + a * q[..., 1], q[..., 2] + w * 8], axis=-1
    ) + np.array(center)


keys = []
for name, color in [
    ("shell", (0.31, 0.075, 0.066)),
    ("arteries", (0.66, 0.07, 0.04)),
    ("pool", (0.35, 0.15, 0.12)),
]:
    bpy.ops.wm.stl_import(filepath=str(d / (name + ".stl")))
    ob = bpy.context.object
    ob.data.materials.append(mat(name, color))
    bpy.ops.object.shade_smooth()
    ob.shape_key_add(name="CT rest")
    k = ob.shape_key_add(name="Synthetic contraction")
    a = np.empty(len(ob.data.vertices) * 3, dtype="f")
    ob.data.vertices.foreach_get("co", a)
    k.data.foreach_set("co", twist(a.reshape(-1, 3)).astype("f").ravel())
    keys.append(k)
    if name == "pool":
        ob.hide_render = True
        ob.hide_set(True)
bpy.ops.mesh.primitive_uv_sphere_add(radius=1.65)
dot = bpy.context.object
dot.name = "Projected locator | enlarged"


def emissive(name, col, power):
    m = mat(name, col)
    bs = m.node_tree.nodes["Principled BSDF"]
    bs.inputs["Emission Color"].default_value = (*col, 1)
    bs.inputs["Emission Strength"].default_value = power
    return m


dot.data.materials.append(emissive("Locator", (0.03, 1, 0.88), 4))
bpy.ops.object.empty_add(type="SPHERE")
actual = bpy.context.object
actual.name = "Robot | deformed coordinates mm"
actual.show_in_front = True
white = emissive("White", (0.76, 0.87, 0.96), 1.15)
mint = emissive("Mint", (0.15, 0.77, 0.71), 1.2)


def label(x, y, size, body, material=white):
    bpy.ops.object.text_add()
    ob = bpy.context.object
    ob.parent = cam
    ob.location = (x, y, -25)
    ob.data.body = body
    ob.data.size = size
    ob.data.materials.append(material)
    ob.visible_shadow = False
    return ob


label(-172, 62, 4, "CARDIO ENV    /    VMR 0066", mint)
label(-172, 46, 9, "Coronary transit")
label(-172, 35, 4.7, "Left anterior descending artery")
label(-172, 20, 4, "RESTING FLOW     /     SEED 1000", mint)
label(-172, 9, 4.4, "10 µm robot   •   enlarged locator")
label(-172, -58, 4, "CT reconstruction   /   simulated contraction")
label(-172, -67, 3.8, "Graph-guided steering   •   planned release", mint)
p = np.array(data["p"])
t = np.array(data["t"])
offset = (cam.location - center).normalized() * 130
for frame, clock in enumerate(np.linspace(t[0], t[-1], sc.frame_end), 1):
    ph = clock * data["hz"] % 1
    amp = 0.5 - 0.5 * np.cos(np.pi * min(ph / 0.36, (1 - ph) / 0.64))
    for key in keys:
        key.value = amp
        key.keyframe_insert("value", frame=frame)
    pos = np.array([np.interp(clock, t, c) for c in p.T])
    actual.location = Vector(pos + amp * (twist(pos) - pos))
    actual.keyframe_insert("location", frame=frame)
    dot.location = actual.location + offset
    dot.keyframe_insert("location", frame=frame)
sc.render.filepath = str(d / "frames" / "f")
sc.frame_set(55)
bpy.ops.wm.save_as_mainfile(filepath=str(d / "Heart0066.blend"))
if "--movie" in sys.argv:
    sc.render.use_overwrite = False
    bpy.ops.render.render(animation=True)
else:
    sc.render.filepath = str(d / "Heart0066.png")
    bpy.ops.render.render(write_still=True)
