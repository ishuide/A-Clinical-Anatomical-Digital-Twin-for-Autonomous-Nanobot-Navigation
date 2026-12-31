"""
Build an animated Blender scene of real microrobot runs (runs inside Blender).

Input is the run data written by scripts/render_robot_motion.py
(results/animations/robot_motion_<model>_<target>.json): the patient tree's centrelines and radii,
the outlets, and each controller's simulated path sampled every 0.1 s. Units are millimetres
(1 Blender unit = 1 mm). One animation frame is 0.1 s of simulated time.

Open in the Blender app (builds the scene, saves a .blend next to the JSON, starts playback):
    D:\\Blender\\blender.exe --python scripts/blender_robot_scene.py -- results/animations/<file>.json
Headless, also rendering one frame to check the look:
    D:\\Blender\\blender.exe --background --python scripts/blender_robot_scene.py -- <file>.json --render-frame 150 out.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy

FRAME_S = 0.1  # simulated seconds per frame (matches the sampling in render_robot_motion.py)
HOLD_FRAMES = 30  # pause on the final state before the loop restarts
# Per controller (Passive, Graph-Guided, Residual PPO, Inv. PPO): trail radius mm, robot radius mm, opacity.
# The three steering controllers share a route, so they are nested: wider layers are see-through.
# Robot sizes are drawn only; the true robot diameter is 10 um.
STYLE = ((0.6, 1.8, 1.0), (1.4, 2.7, 0.35), (0.95, 2.1, 0.5), (0.5, 1.4, 1.0))


def _args() -> tuple[Path, int | None, Path | None]:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if not argv:
        raise SystemExit("usage: blender --python blender_robot_scene.py -- <scene.json> [--render-frame N out.png]")
    frame = out = None
    if "--render-frame" in argv:
        k = argv.index("--render-frame")
        frame, out = int(argv[k + 1]), Path(argv[k + 2]).resolve()
    return Path(argv[0]).resolve(), frame, out


def _linear(hex_color: str) -> tuple[float, float, float]:
    def ch(v: float) -> float:
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
    h = hex_color.lstrip("#")
    return tuple(ch(int(h[i:i + 2], 16) / 255) for i in (0, 2, 4))


def _material(name: str, hex_color: str, alpha: float = 1.0, emit: float = 0.0) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    rgb = _linear(hex_color)
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.45
    bsdf.inputs["Alpha"].default_value = alpha
    if emit > 0:
        bsdf.inputs["Emission Color"].default_value = (*rgb, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emit
    mat.diffuse_color = (*rgb, alpha)  # solid-mode colour
    if alpha < 1.0:
        mat.surface_render_method = "BLENDED"
    return mat


def _curve(name: str, splines: list[tuple[list, list | float]], bevel: float, mat) -> bpy.types.Object:
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = bevel
    cu.bevel_resolution = 4
    cu.use_fill_caps = True
    for pts, radii in splines:
        sp = cu.splines.new("POLY")
        sp.points.add(len(pts) - 1)
        for i, p in enumerate(pts):
            sp.points[i].co = (*p, 1.0)
            sp.points[i].radius = radii[i] if isinstance(radii, list) else radii
    ob = bpy.data.objects.new(name, cu)
    ob.data.materials.append(mat)
    bpy.context.collection.objects.link(ob)
    return ob


def _sphere(name: str, loc, radius: float, mat) -> bpy.types.Object:
    bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, location=loc, segments=32, ring_count=16)
    ob = bpy.context.active_object
    ob.name = name
    bpy.ops.object.shade_smooth()
    ob.data.materials.append(mat)
    return ob


def _text(body: str, cam, x: float, y: float, size: float, mat) -> bpy.types.Object:
    cu = bpy.data.curves.new("Label", "FONT")
    cu.body = body
    cu.size = size
    ob = bpy.data.objects.new("Label", cu)
    ob.data.materials.append(mat)
    bpy.context.collection.objects.link(ob)
    ob.parent = cam
    ob.location = (x, y, -10.0)  # in front of the camera, facing it
    return ob


def build(d: dict) -> None:
    for ob in list(bpy.data.objects):  # start from an empty scene (keeps the user's preferences)
        bpy.data.objects.remove(ob, do_unlink=True)
    scene = bpy.context.scene
    n_frames = max(len(t["t"]) for t in d["tracks"])
    scene.frame_start, scene.frame_end = 1, n_frames + HOLD_FRAMES
    scene.render.fps = int(round(2 / FRAME_S))  # plays at 2x simulated speed
    scene.render.resolution_x, scene.render.resolution_y = 1600, 1000
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 0.001
    scene.unit_settings.length_unit = "MILLIMETERS"
    world = bpy.data.worlds.new("World")
    world.color = (0.9, 0.9, 0.92)
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.9, 0.9, 0.92, 1.0)
    scene.world = world
    scene.view_settings.view_transform = "Standard"

    # Arteries at their measured radius, inlet at the top
    _curve("Arteries", [(v["p"], v["r"]) for v in d["vessels"]], 1.0, _material("Artery", "#f2a0a0", alpha=0.28))
    grey = _material("Outlet", "#475569")
    for name, p in d["outlets"].items():
        if name != d["target"]:
            _sphere(f"Outlet {name}", p, 1.0, grey)
    _sphere(f"Target {d['target']}", d["goal"], 3.2, _material("Target", "#facc15", alpha=0.8, emit=0.6))

    # Robots and their growing trails
    for j, tr in enumerate(d["tracks"]):
        trail_r, bot_r, alpha = STYLE[j % 4]
        _material(tr["name"], tr["color"], emit=0.25)  # opaque, for the legend text
        mat = _material(f"{tr['name']} path", tr["color"], alpha=alpha, emit=0.25)
        n = len(tr["p"])
        trail = _curve(f"Trail - {tr['name']}", [(tr["p"], 1.0)], trail_r, mat)
        trail.data.bevel_factor_mapping_end = "SEGMENTS"
        for frame, fac in ((1, 0.0), (n, 1.0)):
            trail.data.bevel_factor_end = fac
            trail.data.keyframe_insert("bevel_factor_end", frame=frame)
        bot = _sphere(f"Robot - {tr['name']}", tr["p"][0], bot_r, mat)
        for i, p in enumerate(tr["p"]):
            bot.location = p
            bot.keyframe_insert("location", frame=i + 1)

    # Camera on +Z looking down -Z with +Y up (the JSON is already rotated to this view)
    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = 50
    cam_data.clip_end = 5000
    cam = bpy.data.objects.new("Camera", cam_data)
    bpy.context.collection.objects.link(cam)
    cam.location = (22.0, -3.0, 330.0)
    scene.camera = cam
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    sun.data.energy = 3.0
    sun.rotation_euler = (0.5, 0.3, 0.2)
    bpy.context.collection.objects.link(sun)

    # Legend fixed to the camera
    ink = _material("Ink", "#1e293b", emit=1.0)
    _text(f"Patient {d['model']} (held out), target {d['target']}", cam, -3.45, 2.0, 0.17, ink)
    _text(f"Blood flow 2% of rest (balloon), seed {d['seed']}.  1 frame = {FRAME_S} s, plays at 2x.",
          cam, -3.45, 1.78, 0.11, ink)
    for j, tr in enumerate(d["tracks"]):
        t_end = tr["t"][-1]
        _text(f"{tr['name']}: {tr['outcome']} ({t_end:.1f} s)", cam, 1.15, 1.2 - 0.24 * j, 0.11,
              bpy.data.materials[tr["name"]])
    _text("yellow = target outlet, grey = other outlets", cam, 1.15, 0.16, 0.09, ink)
    _text("robots drawn enlarged (true diameter 10 um)", cam, 1.15, 0.0, 0.09, ink)
    scene.frame_set(1)


def _start_viewport() -> None:
    win = bpy.context.window_manager.windows[0]
    for area in win.screen.areas:
        if area.type == "VIEW_3D":
            space = area.spaces.active
            space.shading.type = "MATERIAL"
            space.region_3d.view_perspective = "CAMERA"
            space.overlay.show_overlays = False
            region = next(r for r in area.regions if r.type == "WINDOW")
            with bpy.context.temp_override(window=win, area=area, region=region):
                bpy.ops.view3d.view_center_camera()
                bpy.ops.screen.animation_play()
            break
    return None


def main() -> None:
    json_path, frame, out = _args()
    edit = bpy.context.preferences.edit
    old_interp = edit.keyframe_new_interpolation_type
    edit.keyframe_new_interpolation_type = "LINEAR"  # constant-speed motion between 0.1 s samples
    try:
        build(json.loads(json_path.read_text(encoding="utf-8")))
    finally:
        edit.keyframe_new_interpolation_type = old_interp
    blend = json_path.with_name(json_path.stem + "_scene.blend")
    bpy.ops.wm.save_as_mainfile(filepath=str(blend))
    print(f"[blender_robot_scene] saved {blend}")
    if frame is not None:
        scene = bpy.context.scene
        scene.frame_set(frame)
        scene.render.filepath = str(out)
        bpy.ops.render.render(write_still=True)
        print(f"[blender_robot_scene] rendered frame {frame} to {out}")
    if not bpy.app.background:
        bpy.app.timers.register(_start_viewport, first_interval=1.0)


if __name__ == "__main__":
    main()
