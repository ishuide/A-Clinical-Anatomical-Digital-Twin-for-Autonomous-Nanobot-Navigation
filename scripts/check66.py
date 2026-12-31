"""Blender projection check for the recorded animated marker."""

import json
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view

sc = bpy.context.scene
cam = sc.camera
d = Path(__file__).resolve().parents[1] / "results/ct66"
r = json.loads((d / "constrained.json").read_text())
robot = sc.objects["Robot | deformed coordinates mm"]
dot = sc.objects["Projected locator | enlarged"]
assert sc.frame_end == 121 and sc.render.fps == 24
projected = []
for f in range(1, sc.frame_end + 1):
    sc.frame_set(f)
    a, b = [world_to_camera_view(sc, cam, o.matrix_world.translation) for o in (robot, dot)]
    assert 0 < a.x < 1 and 0 < a.y < 1 and max(abs(a.x - b.x), abs(a.y - b.y)) < 1e-5
    projected.append(
        dict(
            frame=f,
            x=a.x * 1280,
            y=(1 - a.y) * 720,
            time_ms=1000 * (r["t"][-1] - r["t"][0]) * (f - 1) / 120,
        )
    )
(d / "projection.json").write_text(json.dumps(projected))
print("Checked frames", len(projected))
