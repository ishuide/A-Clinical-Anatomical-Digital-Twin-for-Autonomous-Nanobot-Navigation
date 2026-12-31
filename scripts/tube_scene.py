"""Load synthetic SI wall and particle samples in Blender, scaled to millimetres."""

import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blender_robot_scene as brs  # noqa: E402

root = Path(__file__).resolve().parents[1] / "results"
cases = json.loads((root / "tube_study.json").read_text())
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
s = bpy.context.scene
s.unit_settings.system = "METRIC"
s.unit_settings.scale_length = 0.001
s.render.engine = "BLENDER_WORKBENCH"
s.display.shading.color_type = "MATERIAL"
s.world = bpy.data.worlds.new("Midnight")
s.world.color = (0.008, 0.015, 0.028)
s.view_settings.view_transform = "Standard"
s.render.fps = 25
s.frame_end = 226
bpy.ops.object.camera_add(location=(15, -70, 0), rotation=(1.57079632679, 0, 0))
cam = bpy.context.object
cam.data.type = "ORTHO"
cam.data.ortho_scale = 66
s.camera = cam
ink = brs._material("Type", "#ffffff")
brs._text("Wall motion and passive transport", cam, -29, 15, 1.65, ink)
brs._text(
    "Synthetic 40 mm tube   /   enlarged markers   /   one frame per 5 ms until arrival",
    cam,
    -29,
    -16,
    1.05,
    ink,
)
for j, mode in enumerate(("rigid", "translation", "compliance", "combined")):
    rows = cases[mode + "0.005"]
    z = 10.5 - 7 * j
    brs._text(mode.capitalize(), cam, -29, z, 1.25, ink)
    tube = brs._curve(mode, [([(0, 0, 0), (40, 0, 0)], 1.0)], 1, brs._material(mode, "#bf5961"))
    bot = brs._sphere("Tracer " + mode, (0, 0, 0), 0.42, brs._material("Gold", "#ffe278"))
    bot.show_in_front = True
    for r in rows:
        f = 1 + r["t"] * 200
        tube.location = Vector(r["centre"]) * 1000 + Vector((0, 0, z))
        tube.keyframe_insert("location", frame=f)
        tube.data.bevel_depth = r["radius"] * 1000
        tube.data.keyframe_insert("bevel_depth", frame=f)
        bot.location = Vector(r["pos"]) * 1000 + Vector((0, 0, z))
        bot.keyframe_insert("location", frame=f)
s.frame_set(1)
bpy.ops.wm.save_as_mainfile(filepath=str(root / "animations/TubeStudy.blend"))
s.frame_set(71)
s.render.resolution_percentage = 40
s.render.filepath = str(root / "animations/tube_preview.png")
bpy.ops.render.render(write_still=True)
