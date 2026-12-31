"""Blender 5.3 close-up. Scene coordinates in mm, paths from capture_lcx.py."""

import json
import math
import random
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

out = Path(__file__).resolve().parents[1] / "results/animations"
samples = json.loads((out / "lcx_samples.json").read_text())["samples"]
times = np.array([q["t"] for q in samples])


def vec(t, key):
    return Vector([np.interp(t, times, [q[key][j] for q in samples]) for j in range(3)])


bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
s = bpy.context.scene
s.render.engine = "CYCLES"
s.cycles.samples = 6
s.cycles.max_bounces = 2
s.cycles.use_denoising = True
s.cycles.use_adaptive_sampling = False
s.render.use_persistent_data = True
s.render.resolution_x, s.render.resolution_y = 1920, 1080
s.render.resolution_percentage = 100
s.render.fps = 24
s.frame_end = 264
s.unit_settings.system = "METRIC"
s.unit_settings.scale_length = 0.001
s.world = bpy.data.worlds.new("Plasma")
s.world.color = (0.05, 0.002, 0.002)
s.view_settings.view_transform = "AgX"
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.refresh_devices()
for device in prefs.devices:
    device.use = device.type == "OPTIX"
if any(d.use for d in prefs.devices):
    s.cycles.device = "GPU"
    s.cycles.denoiser = "OPTIX"


def surface(name, color, rough, metal=0, texture=False):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    bs = nodes.get("Principled BSDF")
    bs.inputs["Base Color"].default_value = (*color, 1)
    bs.inputs["Roughness"].default_value = rough
    bs.inputs["Metallic"].default_value = metal
    if texture:
        link = mat.node_tree.links.new
        coord = nodes.new("ShaderNodeTexCoord")
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 3.5
        noise.inputs["Detail"].default_value = 6
        link(coord.outputs["Object"], noise.inputs["Vector"])
        ramp = nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = (0.085, 0.003, 0.006, 1)
        ramp.color_ramp.elements[1].color = (0.68, 0.145, 0.109, 1)
        link(noise.outputs["Fac"], ramp.inputs[0])
        link(ramp.outputs[0], bs.inputs["Base Color"])
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.34
        bump.inputs["Distance"].default_value = 0.032
        link(noise.outputs["Fac"], bump.inputs["Height"])
        link(bump.outputs[0], bs.inputs["Normal"])
    return mat


bpy.ops.wm.stl_import(filepath=str(out / "lcx_wall.stl"))
wall = bpy.context.object
wall.name = "0073 | lumen reconstructed from centreline and radii"
wall.data.materials.append(surface("Intima", (0.33, 0.036, 0.03), 0.36, texture=True))
bpy.ops.object.shade_smooth()
gold = surface("Illustrative gold finish", (0.96, 0.51, 0.102), 0.24, 0.74)
blue = surface("Blue ceramic", (0.012, 0.09, 0.13), 0.21, 0.38)
rim = surface("Identification band", (0.05, 0.78, 0.82), 0.22, 0.18)
bs = rim.node_tree.nodes.get("Principled BSDF")
bs.inputs["Emission Color"].default_value = (0.02, 0.7, 1, 1)
bs.inputs["Emission Strength"].default_value = 1.4
bpy.ops.mesh.primitive_uv_sphere_add(segments=72, ring_count=48, radius=0.005)
bot = bpy.context.object
bot.name = "10 um sphere | enlarged 32x outside macro shot"
for mat in [gold, blue, rim]:
    bot.data.materials.append(mat)
for face in bot.data.polygons:
    a = abs(face.center.z) / 0.005
    face.material_index = 2 if 0.16 < a < 0.22 else 1 if a < 0.43 or 0.67 < a < 0.76 else 0
    face.use_smooth = True


def empty(name):
    ob = bpy.data.objects.new(name, None)
    s.collection.objects.link(ob)
    return ob


rig = empty("Tracking frame")
cam = bpy.data.objects.new("Tracking camera", bpy.data.cameras.new("Scope"))
s.collection.objects.link(cam)
s.camera = cam
cam.parent = rig
cam.data.clip_start = 0.0001
cam.data.clip_end = 500
cam.data.lens = 26
cam.data.dof.use_dof = True
cam.data.dof.focus_object = bot
lights = []
for x, y, z, p, col in [
    (-0.53, 0.62, 0.59, 32, (1, 0.82, 0.71)),
    (0.52, 0.15, 0.28, 12, (0.67, 0.85, 1)),
    (0.15, -0.3, -0.83, 27, (1, 0.36, 0.22)),
]:
    lamp = bpy.data.lights.new("Softbox", "POINT")
    ob = bpy.data.objects.new("Softbox", lamp)
    s.collection.objects.link(ob)
    ob.parent = rig
    ob.location = (x, y, z)
    lamp.color = col
    lights.append((lamp, p))
# Biconcave illustrative cells, diameter 8 um, local flow cues only.
red = surface("Erythrocyte", (0.46, 0.009, 0.014), 0.4)
verts = []
faces = []
for i in range(25):
    theta = math.pi * i / 24
    r = math.sin(theta)
    z = 0.0013 * math.cos(theta) * (0.32 + 1.95 * r * r)
    for j in range(36):
        a = math.tau * j / 36
        verts.append((0.004 * r * math.cos(a), 0.004 * r * math.sin(a), z))
        if i:
            k = (i - 1) * 36 + j
            next_index = (i - 1) * 36 + (j + 1) % 36
            faces.append((k, k + 36, next_index + 36, next_index))
mesh = bpy.data.meshes.new("Cell")
mesh.from_pydata(verts, [], faces)
mesh.materials.append(red)
for face in mesh.polygons:
    face.use_smooth = True
random.seed(341)
for j in range(56):
    ob = bpy.data.objects.new("Illustrative red cell", mesh)
    s.collection.objects.link(ob)
    ob.parent = rig
    a = j * 2.39996
    rho = 0.012 + random.random() * 0.036
    z = random.uniform(-0.08, 0.025)
    for f in (1, 84, 85, 180, 181, 264):
        ob.hide_render = not 85 <= f <= 180
        ob.keyframe_insert("hide_render", frame=f)
    for f in (85, 180):
        ob.location = (
            rho * math.cos(a) / 0.032,
            rho * math.sin(a) / 0.032,
            (z + (f - 85) * 0.00023) / 0.032,
        )
        ob.scale = (1 / 0.032,) * 3
        ob.rotation_euler = (a + f * 0.01, j * 0.7, f * 0.006)
        ob.keyframe_insert("location", frame=f)
        ob.keyframe_insert("rotation_euler", frame=f)

old = None
for f in range(1, 265):
    macro = 85 <= f <= 180
    t = float(np.interp(f, [1, 84, 85, 180, 181, 264], [0, 0.18, 0.18, 0.21, 0.21, 0.60]))
    p = vec(t, "p")
    tangent = (vec(min(0.6, t + 0.006), "p") - vec(max(0, t - 0.006), "p")).normalized()
    if old is None:
        rot = tangent.to_track_quat("-Z", "Y")
    else:
        rot = (old @ Vector((0, 0, -1))).rotation_difference(tangent) @ old
    old = rot.copy()
    rig.location = bot.location = p
    rig.rotation_mode = "QUATERNION"
    rig.rotation_quaternion = rot
    rig.keyframe_insert("rotation_quaternion", frame=f)
    rig.keyframe_insert("location", frame=f)
    bot.keyframe_insert("location", frame=f)
    bot.rotation_euler = (0.51, 0.32, 0.003 * f)
    bot.keyframe_insert("rotation_euler", frame=f)
    distance = 0.032 if macro else min(1.35, 0.69 * np.interp(t, times, [q["r"] for q in samples]))
    rig.scale = (distance,) * 3
    rig.keyframe_insert("scale", frame=f)
    cam.location = (0, 0, 1)
    cam.data.dof.aperture_fstop = 21 if macro else 6
    cam.data.dof.keyframe_insert("aperture_fstop", frame=f)
    bot.scale = (1 if macro else 32,) * 3
    bot.keyframe_insert("scale", frame=f)
    for lamp, power in lights:
        lamp.energy = power * distance**2
        lamp.shadow_soft_size = 0.25 * distance
        lamp.keyframe_insert("energy", frame=f)
        lamp.keyframe_insert("shadow_soft_size", frame=f)
for name, f in [("Approach", 1), ("True scale", 85), ("Distal LCx", 181)]:
    s.timeline_markers.new(name, frame=f)
s.frame_set(1)
s.render.filepath = str(out / "lcx_frames" / "shot")
s.render.image_settings.file_format = "PNG"
s.render.image_settings.color_mode = "RGB"
if "--video" in sys.argv:
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "CoronaryCloseup.blend"))
    bpy.ops.render.render(animation=True)
else:
    s.render.resolution_percentage = 38
    for f in [12, 31, 110, 215, 260]:
        s.frame_set(f)
        s.render.filepath = str(out / f"macro{f}.png")
        bpy.ops.render.render(write_still=True)
