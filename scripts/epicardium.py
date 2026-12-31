"""Build a layered procedural heart in Blender and project one replay through its camera."""

import bisect
import json
import math
import random
import sys
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_complete_heart as src  # noqa: E402

out = src.ANIM
random.seed(197)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.render.film_transparent = True
scene.render.resolution_x = 2400
scene.render.resolution_y = 3000
scene.render.resolution_percentage = 100
scene.render.fps = 25
scene.unit_settings.system = "METRIC"
scene.unit_settings.scale_length = 0.001
scene.render.image_settings.color_mode = "RGBA"
scene.cycles.samples = 28
scene.cycles.max_bounces = 4
scene.cycles.use_denoising = True
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.refresh_devices()
for dev in prefs.devices:
    dev.use = dev.type == "OPTIX"
if any(d.use for d in prefs.devices):
    scene.cycles.device = "GPU"
    scene.cycles.denoiser = "OPTIX"
scene.world = bpy.data.worlds.new("Soft fill")
scene.world.color = (0.18, 0.19, 0.24)
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Medium High Contrast"


def material(name, c1, c2, scale, rough, depth):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*c2, 1)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    link = mat.node_tree.links.new
    b = nodes.get("Principled BSDF")
    b.inputs["Roughness"].default_value = rough
    b.inputs["Coat Weight"].default_value = 0.16
    b.inputs["Coat Roughness"].default_value = 0.26
    tc = nodes.new("ShaderNodeTexCoord")
    n = nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = 5
    n.inputs["Distortion"].default_value = 0.38
    link(tc.outputs["Object"], n.inputs["Vector"])
    ramp = nodes.new("ShaderNodeValToRGB")
    for e, c, v in zip(ramp.color_ramp.elements, [c1, c2], [0.23, 0.77], strict=True):
        e.position = v
        e.color = (*c, 1)
    link(n.outputs["Fac"], ramp.inputs[0])
    link(ramp.outputs[0], b.inputs["Base Color"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.38
    bump.inputs["Distance"].default_value = depth
    link(n.outputs["Fac"], bump.inputs["Height"])
    link(bump.outputs[0], b.inputs["Normal"])
    return mat


muscle = material("Myocardium", (0.095, 0.008, 0.013), (0.46, 0.093, 0.066), 0.38, 0.42, 0.33)
artery = material(
    "Coronary arteries", (0.29, 0.009, 0.012), (0.85, 0.095, 0.052), 0.52, 0.31, 0.066
)
vein = material("Cardiac veins", (0.016, 0.023, 0.086), (0.095, 0.19, 0.34), 0.5, 0.34, 0.052)
fat = material("Epicardial fat", (0.36, 0.126, 0.032), (0.99, 0.699, 0.345), 1.25, 0.53, 0.32)
large = material("Great vessels", (0.23, 0.036, 0.025), (0.73, 0.23, 0.13), 0.35, 0.37, 0.15)


def loadmesh(part, name, mat):
    ob = src.bfh._import_stl(src.ASSETS / part, name, mat)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return ob


body = loadmesh("complete_heart_body.stl", "Myocardium | branching sulci", muscle)
edges = {}
for side in ("left", "right"):
    loadmesh(f"complete_{side}_lumen.stl", f"{side} coronary system", artery)
    for e in json.loads((src.ASSETS / f"complete_{side}_topology.json").read_text())["edges"]:
        edges[e["id"]] = (
            [Vector(p) * 1000 for p in e["centerline"]],
            [r * 1000 for r in e["local_radii"]],
        )
extras = src.bch.build_extras()
for key, objects in extras.items():
    for ob in objects:
        ob.data.materials[0] = {"atria": muscle, "arterial": large, "venous": vein}[key]
        if key != "atria":
            bevel = ob.modifiers.new("Rounded rim", "BEVEL")
            bevel.width = 0.48
            bevel.segments = 3


dark = material("Open lumen", (0.004, 0.0002, 0.0004), (0.026, 0.002, 0.003), 1, 0.68, 0)
for end, prev, r in [
    ((28, -10, 100), (29, -10, 75), 9.5),
    ((2, -7, 102), (-4, -6, 84), 6),
    ((-18, -13, 104), (-17, -12, 86), 4.2),
    ((-38, -20, 100), (-29, -19, 84), 4.8),
    ((-42, -14, 52), (-28, -6, 57), 7),
    ((-28, -31, -45), (-31, -33, 0), 9.6),
]:
    axis = (Vector(end) - Vector(prev)).normalized()
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=64, radius=0.81 * r, depth=0.06, location=Vector(end) + axis * 0.08
    )
    disc = bpy.context.object
    disc.rotation_euler = axis.to_track_quat("Z", "Y").to_euler()
    disc.data.materials.append(dark)
mesh = body.data
bvh = BVHTree.FromPolygons([v.co for v in mesh.vertices], [p.vertices[:] for p in mesh.polygons])


def surface(point):
    base, n, _, _ = bvh.find_nearest(point)
    if n.dot(base - Vector((0, 0, 0))) < 0:
        n = -n
    return base, n


# Raise the flanks of a trough around the modelled lumen, keeping its coordinates unchanged.
samples = [
    (p, r)
    for name, (points, radii) in edges.items()
    if name != "LMCA"
    for p, r in zip(points, radii, strict=True)
]
tree = KDTree(len(samples))
for i, (p, _) in enumerate(samples):
    tree.insert(p, i)
tree.balance()
normals = [v.normal.copy() for v in mesh.vertices]
for vertex, n in zip(mesh.vertices, normals, strict=True):
    _, idx, dist = tree.find(vertex.co)
    r = samples[idx][1]
    if dist < 10:
        vertex.co += n * (0.87 * r * math.exp(-(((dist - 2.0 * r) / (1.2 * r + 0.45)) ** 2)))
mesh.update()
smooth = body.modifiers.new("Soft groove shoulders", "SMOOTH")
smooth.factor = 0.43
smooth.iterations = 3
sub = body.modifiers.new("Epicardial curvature", "SUBSURF")
sub.render_levels = 1
sub.levels = 1


def tube(name, pts, rs, mat):
    ob = src.brs._curve(name, [(pts, rs)], 1.0, mat)
    ob.data.bevel_resolution = 3
    return ob


pads = bpy.data.metaballs.new("Lobules")
pads.resolution = 0.38
pads.render_resolution = 0.25
pads.threshold = 0.62
lobes = bpy.data.objects.new("Epicardial adipose tissue", pads)
scene.collection.objects.link(lobes)
pads.materials.append(fat)


def pad(p, r):
    el = pads.elements.new()
    el.co = p
    el.radius = r
    el.stiffness = 1.65


def frame(line, i):
    p = line[i]
    base, n = surface(p)
    along = (line[min(len(line) - 1, i + 1)] - line[max(0, i - 1)]).normalized()
    return base, n, along, n.cross(along).normalized()


def branch(start, direction, length, radius, mat, name, split=True):
    pts = [start]
    rs = [radius]
    base, n = surface(start)
    across = n.cross(direction).normalized()
    bend = random.uniform(-0.18, 0.18)
    for j in range(1, 17):
        u = j / 16
        q = base + length * (
            direction * u + across * (bend * math.sin(math.pi * u) + 0.023 * math.sin(7 * u))
        )
        foot, normal = surface(q)
        depth = (radius + 0.19) * (1 - u) + 0.19 - 2.6 * max(0, (u - 0.69) / 0.31) ** 2
        pts.append(foot + normal * depth)
        rs.append(radius * (1 - 0.89 * u))
    tube(name, pts, rs, mat)
    if split:
        for i, sign in [(5, 1), (9, -1)]:
            branch(
                pts[i],
                (direction + 0.85 * sign * across).normalized(),
                length * 0.5,
                radius * 0.48,
                mat,
                name,
                False,
            )


veins = {}
for key, (line, rs) in edges.items():
    if key == "LMCA":
        continue
    major = key.startswith(("LAD", "LCx", "RCA", "PDA"))
    points = []
    widths = []
    for i, (_, r) in enumerate(zip(line, rs, strict=True)):
        base, n, t, b = frame(line, i)
        lateral = -1 if key.startswith(("LAD", "RCA")) else 1
        q, vn = surface(base + lateral * b * (1.90 * r + 0.74))
        points.append(q + vn * (1.12 * r + 0.24))
        widths.append(r * (0.71 if major else 0.52))
        if i % 2 == 0 and (key != "LAD_dist" or i < len(line) - 4):
            for sign in (-1, 1):
                width = random.uniform(1.3, 2.35) if major else random.uniform(0.85, 1.5)
                if key.startswith(("RCA", "LCx")):
                    width *= 1.06
                for k in range(3 if major else 2):
                    d = r + width * (0.52 + 0.68 * k) + (1.15 * r if sign == lateral else 0)
                    loc, nv = surface(base + b * sign * d + t * random.uniform(-0.8, 0.8))
                    pad(loc + nv * (0.48 * r + 0.14), width * random.uniform(0.92, 1.48))
    veins[key] = (points, widths)
    for j in range(4, len(line) - 3, 6):
        base, n, t, b = frame(line, j)
        sign = 1 if (j // 6) % 2 == 0 else -1
        d = (t * 0.68 + b * sign).normalized()
        branch(line[j], d, random.uniform(9, 20), rs[j] * 0.34, artery, "Penetrating arteriole")
        branch(
            points[j],
            (t * 0.51 - b * sign).normalized(),
            random.uniform(8, 17),
            widths[j] * 0.38,
            vein,
            "Venous tributary",
        )

for key, (points, widths) in veins.items():
    if key in ("LAD_mid", "LAD_dist", "LCx_dist", "RCA_dist"):
        prev = {
            "LAD_mid": "LAD_prox",
            "LAD_dist": "LAD_mid",
            "LCx_dist": "LCx_prox",
            "RCA_dist": "RCA_prox",
        }[key]
        points[0] = veins[prev][0][-1]
    tube("Cardiac vein | " + key, points, widths, vein)
for key, parent in [
    ("D1", "LAD_prox"),
    ("D2", "LAD_mid"),
    ("OM1", "LCx_prox"),
    ("AM", "RCA_prox"),
    ("PDA", "RCA_dist"),
    ("PL", "RCA_dist"),
    ("LAD_prox", "LCx_prox"),
]:
    p, w = veins[key]
    dst = min(veins[parent][0], key=lambda v: (v - p[0]).length)
    tube("Venous confluence", [p[0], dst], [w[0], w[0]], vein)
p0 = veins["LCx_dist"][0][-1]
p1 = veins["PDA"][0][0]
src.bfh._vessel(
    "Coronary sinus",
    [p0, Vector((-12, -26, 24)), Vector((3, -28, 22)), p1, Vector((22, -13, 34))],
    2.55,
    vein,
)
# Convert once so the high-resolution lobules are also available when the file is reopened.
pads.resolution = pads.render_resolution
lobes = src.bfh._as_mesh(lobes)
for face in lobes.data.polygons:
    face.use_smooth = True
print("Fat mesh", len(lobes.data.vertices), flush=True)


def point(ob, target):
    ob.rotation_euler = (Vector(target) - ob.location).to_track_quat("-Z", "Y").to_euler()


for pos, target, power, size, color in [
    ((64, 95, 122), (0, 0, 12), 240000, 85, (1, 0.84, 0.71)),
    ((-75, 35, 25), (0, 0, 7), 90000, 70, (0.69, 0.79, 1)),
    ((-45, -45, 92), (0, 0, 30), 220000, 50, (0.83, 0.92, 1)),
    ((20, 42, -65), (0, 0, 0), 36000, 50, (1, 0.44, 0.32)),
]:
    bpy.ops.object.light_add(type="AREA", location=pos)
    lamp = bpy.context.object
    lamp.data.energy = power
    lamp.data.shape = "DISK"
    lamp.data.size = size
    lamp.data.color = color
    point(lamp, target)

bpy.ops.object.camera_add(location=(-98, 325, 94))
cam = bpy.context.object
scene.camera = cam
point(cam, (0, 0, 27))
cam.data.type = "ORTHO"
cam.data.ortho_scale = 165
bpy.context.view_layer.update()
data = json.loads((out / "lad_replay.json").read_text())


def project(p):
    v = world_to_camera_view(scene, cam, Vector(p))
    return [v.x, 1 - v.y]


for row in data["samples"]:
    row["uv"] = project(row["p"])
(out / "lad_camera.json").write_text(json.dumps(data))
# Marker is editable in the viewport. The movie uses its projected centre for both views.

rows = data["samples"]
times = [r["t"] for r in rows]
bot = src.brs._sphere(
    "10 um robot | viewport marker enlarged 130x",
    rows[0]["p"],
    0.65,
    src.brs._material("Marker", "#58f4de"),
)
bot.hide_render = True
bot.show_in_front = True
bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
scene.frame_end = 201
for f in range(201):
    t = f * times[-1] / 200
    i = max(1, bisect.bisect_left(times, t))
    bot.location = Vector(rows[i - 1]["p"]).lerp(
        Vector(rows[i]["p"]), (t - times[i - 1]) / (times[i] - times[i - 1])
    )
    bot.keyframe_insert("location", frame=f + 1)
    actual = project(bot.location)
    expected = [
        rows[i - 1]["uv"][k]
        + (rows[i]["uv"][k] - rows[i - 1]["uv"][k]) * (t - times[i - 1]) / (times[i] - times[i - 1])
        for k in range(2)
    ]
    assert max(abs(a - b) for a, b in zip(actual, expected, strict=True)) < 1e-5
scene.frame_set(1)
scene.render.filepath = str(out / "Epicardium.png")
if "--final" in sys.argv:
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "Epicardium.blend"))
else:
    scene.render.resolution_percentage = 25
    scene.cycles.samples = 5
    scene.render.filepath = str(out / "heart_preview.png")
bpy.ops.render.render(write_still=True)
