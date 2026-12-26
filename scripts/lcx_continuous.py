"""Open CoronaryCloseup.blend in Blender and rebuild a single uninterrupted camera take."""

import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

out = Path(__file__).resolve().parents[1] / "results/animations"
refined = "--refined" in sys.argv
scene = bpy.context.scene
scene.timeline_markers.clear()
bot = next(o for o in scene.objects if o.name.startswith("10 um sphere"))
cam = scene.camera
rig = cam.parent
for ob in list(scene.objects):
    if ob.name.startswith("Illustrative red cell"):
        bpy.data.objects.remove(ob, do_unlink=True)
for obj in (rig, bot, cam, cam.data):
    obj.animation_data_clear()
bot.name = "10 um sphere | enlarged 28x throughout"
bot.scale = (28,) * 3
cam.data.dof.use_dof = False
cam.data.lens = 23
distance = 1.06
if refined:
    cam.data.shift_x = 0.12
    cam.data.shift_y = -0.03
    gold = bpy.data.materials["Illustrative gold finish"].node_tree
    shader = gold.nodes["Principled BSDF"]
    anisotropic = shader.inputs.get("Anisotropic")
    if anisotropic is not None:
        anisotropic.default_value = 0.38
    shader.inputs["Roughness"].default_value = 0.31
    coordinates = gold.nodes.new("ShaderNodeTexCoord")
    grain = gold.nodes.new("ShaderNodeTexWave")
    grain.bands_direction = "Z"
    grain.inputs["Scale"].default_value = 66
    grain.inputs["Distortion"].default_value = 1.3
    gold.links.new(coordinates.outputs["Generated"], grain.inputs["Vector"])
    bump = gold.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.19
    bump.inputs["Distance"].default_value = 0.00018
    gold.links.new(grain.outputs["Fac"], bump.inputs["Height"])
    gold.links.new(bump.outputs["Normal"], shader.inputs["Normal"])
    bpy.data.materials["Identification band"].node_tree.nodes["Principled BSDF"].inputs[
        "Emission Strength"
    ].default_value = 0.42
    wall = bpy.data.materials["Intima"].node_tree
    tissue = wall.nodes["Principled BSDF"]
    tissue.inputs["Roughness"].default_value = 0.43
    tissue.inputs["Coat Weight"].default_value = 0.20
    tissue.inputs["Coat Roughness"].default_value = 0.36
    wall.nodes["Bump"].inputs["Distance"].default_value = 0.019
rig.scale = (distance,) * 3
for ob in scene.objects:
    if ob.type == "LIGHT":
        lamp = ob.data
        lamp.animation_data_clear()
        lamp.energy = (32 if ob.location.x < 0 else 12 if ob.location.z > 0 else 27) * distance**2
        lamp.shadow_soft_size = (0.39 if refined else 0.25) * distance
        if refined and ob.location.z < 0:
            lamp.energy *= 1.65
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.refresh_devices()
for dev in prefs.devices:
    dev.use = dev.type == "OPTIX"
scene.cycles.device = "GPU" if any(dev.use for dev in prefs.devices) else "CPU"
scene.cycles.samples = 8 if refined else 5
scene.render.use_persistent_data = True
scene.render.fps = 24
scene.frame_end = 241
bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
samples = json.loads((out / "lcx_samples.json").read_text())["samples"]
ts = np.array([r["t"] for r in samples])
path = np.array([r["p"] for r in samples])
assert np.all(np.diff(ts) > 0)
clock = np.linspace(ts[0], ts[-1], scene.frame_end)
positions = np.column_stack([np.interp(clock, ts, axis) for axis in path.T])
# Only the camera heading is smoothed. Leave the measured positions intact.
tangents = np.gradient(positions, axis=0)
tangents /= np.linalg.norm(tangents, axis=1)[:, None]
rot = None
manifest = []
for i, (t, p) in enumerate(zip(clock, positions, strict=True)):
    frame = i + 1
    weights = np.exp(-0.5 * ((clock - t) / 0.005) ** 2)
    direction = Vector(weights @ tangents).normalized()
    rot = (
        direction.to_track_quat("-Z", "Y")
        if rot is None
        else (rot @ Vector((0, 0, -1))).rotation_difference(direction) @ rot
    )
    rig.rotation_quaternion = rot
    rig.location = bot.location = Vector(p)
    bot.rotation_euler = (0.51, 0.32, 0.003 * frame)
    for ob, attr in (
        (bot, "location"),
        (bot, "rotation_euler"),
        (rig, "location"),
        (rig, "rotation_quaternion"),
    ):
        ob.keyframe_insert(attr, frame=frame)
    manifest.append(dict(frame=frame, time_s=t, position_mm=p.tolist()))
scene.frame_set(1)
folder = "lcx_refined" if refined else "lcx_continuous"
scene.render.filepath = str(out / folder / "frame")
(out / f"{folder}.json").write_text(json.dumps(manifest))
bpy.ops.wm.save_as_mainfile(
    filepath=str(out / ("CoronaryRefined.blend" if refined else "CoronaryContinuous.blend"))
)
bpy.ops.render.render(animation=True)

