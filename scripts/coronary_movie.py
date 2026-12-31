"""Blender -b -P scripts/coronary_movie.py [-- --video]."""

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_complete_heart as source  # noqa: E402

out = source.ANIM
data = json.loads((out / "verified_tracks.json").read_text())
bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
source.build(data)
s = bpy.context.scene
cam = s.camera
cam.data.shift_x = cam.data.shift_y = 0
cam.location.y = 550
s.render.engine = "BLENDER_WORKBENCH"
s.render.resolution_x, s.render.resolution_y = 1920, 1080
s.render.resolution_percentage = 100
s.display.render_aa = "8"
sh = s.display.shading
sh.light = "STUDIO"
sh.color_type = "MATERIAL"
sh.show_cavity = True
sh.cavity_type = "WORLD"
sh.show_specular_highlight = True
s.world.color = (0.006, 0.013, 0.028)
s.world.use_nodes = False
frame_root = bpy.data.objects.new("Laboratory frame - synthetic 2 mm motion", None)
s.collection.objects.link(frame_root)
root = bpy.data.objects.new("Illustrative contraction", None)
s.collection.objects.link(root)
root.parent = frame_root
for ob in list(s.objects):
    if ob.type == "FONT":
        bpy.data.objects.remove(ob, do_unlink=True)
    elif ob.type in ("MESH", "CURVE"):
        ob.parent = root
        if "coronary tree" in ob.name:
            ob.active_material.diffuse_color = (0.52, 0.045, 0.055, 1)
        if ob.name.startswith("Robot"):
            ob.scale *= 1.7
            ob.show_in_front = True
        if ob.name.startswith("Trail"):
            ob.show_in_front = True
            ob.data.bevel_depth *= 1.7
        if ob.name.startswith("Outlet"):
            ob.scale *= 1.4
for m in bpy.data.materials:
    if m.name in source.NAMES.values():
        c = m.diffuse_color
        m.diffuse_color = tuple(min(1.0, v * 2 + 0.03) for v in c[:3]) + (1.0,)
tracks = data["trees"]["left"]["tracks"]
inside = bpy.data.objects.new("Intraluminal", bpy.data.cameras.new("Intraluminal"))
s.collection.objects.link(inside)
inside.parent = root
inside.data.clip_start = 0.006
inside.data.lens = 14
s.timeline_markers.new("Overview", frame=1).camera = cam
s.frame_end = 501
for f in range(1, 502):
    tr = tracks[3 if f <= 421 else 4]
    t = min(30, (f - 1) * 0.1) if f <= 341 else ((f - 342) % 80) * 0.04
    phase = (tr["phase"] + t / tr["period_s"]) % 1
    pulse = math.sin(math.pi * phase / 0.35) ** 2 if phase < 0.35 else 0
    if f <= 341:
        frame_root.location = tracks[0]["translation_mm"][min(f - 1, 300)]
    else:
        frame_root.location = (0, 0, 2 * math.sin(math.tau * phase))
    frame_root.keyframe_insert("location", frame=f)
    root.scale = (1 - 0.045 * pulse, 1 - 0.045 * pulse, 1 - 0.025 * pulse)
    root.keyframe_insert("scale", frame=f)


def visibility(ob, start, end):
    for f, value in [(1, True), (start, False), (end + 1, True)]:
        ob.hide_render = value
        ob.keyframe_insert("hide_render", frame=f)


for ob in list(root.children):
    if ob != inside and not ob.name.startswith("Left coronary tree"):
        visibility(ob, 1, 341)
for start, tr in [(342, tracks[3]), (422, tracks[4])]:
    s.timeline_markers.new(tr["target"], frame=start).camera = inside
    mat = source.brs._material("Probe " + str(start), "#ffdf55" if start == 342 else "#45fff4")
    probe = source.brs._sphere("Magnified probe", (0, 0, 0), 0.18, mat)
    probe.parent = root
    visibility(probe, start, start + 79)
    beads = []
    for _ in range(6):
        bead = source.brs._sphere(
            "Flow cue", (0, 0, 0), 0.042, source.brs._material("Tracer", "#ff9960")
        )
        bead.parent = root
        visibility(bead, start, start + 79)
        beads.append(bead)
    pts = list(map(Vector, tr["integration_mm"]))
    centres = list(map(Vector, tr["centres_mm"]))
    prev = None
    for i in range(80):
        f = start + i
        p = pts[2 * i]
        idx = int(i * 0.4)
        c = centres[idx].lerp(centres[idx + 1], i * 0.4 - idx)
        tangent = (centres[idx + 2] - centres[max(idx - 1, 0)]).normalized()
        inside.location = c - tangent * 1.05
        rot = (p - inside.location).to_track_quat("-Z", "Y")
        inside.rotation_mode = "QUATERNION"
        if prev and rot.dot(prev) < 0:
            rot.negate()
        prev = rot.copy()
        inside.rotation_quaternion = rot
        inside.keyframe_insert("rotation_quaternion", frame=f)
        inside.keyframe_insert("location", frame=f)
        probe.location = p
        probe.keyframe_insert("location", frame=f)
        for j, bead in enumerate(beads):
            a = j * 2.4
            bead.location = c + rot @ Vector(
                (0.55 * math.cos(a), 0.55 * math.sin(a), 0.9 - (i * 0.09 + j * 0.6) % 3.6)
            )
            bead.keyframe_insert("location", frame=f)
for tree in data["trees"].values():
    for tr in tree["tracks"]:
        if tr["target"]:
            marker = bpy.data.objects["Robot - " + source.NAMES[tr["target"]]]
            marker.animation_data_clear()
            for t, p in zip(tr["t"], tr["p"], strict=True):
                marker.location = p
                marker.keyframe_insert("location", frame=1 + 10 * t)
for f in (1, 17, 80, 141, 301):
    s.frame_set(f)
    ob = bpy.data.objects["Robot - " + source.NAMES["lad_dist_tip"]]
    assert (
        ob.matrix_world.translation
        - root.matrix_world @ Vector(tracks[3]["p"][min(f - 1, len(tracks[3]["p"]) - 1)])
    ).length < 0.001
s.frame_set(1)
s.render.filepath = str(out / "orbit_raw.mp4")
s.render.image_settings.media_type = "VIDEO"
s.render.image_settings.file_format = "FFMPEG"
s.render.ffmpeg.format = "MPEG4"
s.render.ffmpeg.codec = "H264"
s.render.ffmpeg.constant_rate_factor = "HIGH"
bpy.ops.wm.save_as_mainfile(filepath=str(out / "CoronaryOrbit.blend"))
if "--video" in sys.argv:
    bpy.ops.render.render(animation=True)
else:
    s.render.image_settings.media_type = "IMAGE"
    s.render.image_settings.file_format = "PNG"
    s.render.resolution_percentage = 35
    for f in [1, 95, 170, 341, 380, 461]:
        s.frame_set(f)
        s.render.filepath = str(out / f"preview{f}.png")
        bpy.ops.render.render(write_still=True)
