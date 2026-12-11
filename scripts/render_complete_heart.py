"""
Render the complete heart model with its simulated microrobots as a video (runs inside Blender).

Inputs: exported_assets/complete_heart/ (scripts/build_complete_heart.py) and
results/animations/complete_heart_runs.json (scripts/simulate_complete_heart.py).
Shows the four-chamber heart, both coronary trees (see-through), Graph-Guided robots sent to every outlet
of both trees plus one Passive Drift robot per tree, all at Balloon (2%) flow, seed 1000. The camera
orbits once so the posterior arteries (RCA, PDA, PL, circumflex) come into view. 1 frame = 0.1 s simulated.

Video (writes results/animations/complete_heart.mp4 and saves complete_heart_scene.blend):
    D:\\Blender\\blender.exe --background --python scripts/render_complete_heart.py -- --video
Test stills:      ... -- --stills 1 150 300 <out_dir>
Open in the app:  D:\\Blender\\blender.exe --python scripts/render_complete_heart.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import blender_full_heart as bfh  # noqa: E402
import build_complete_heart as bch  # noqa: E402

brs = bfh.brs
ASSETS = ROOT / "exported_assets" / "complete_heart"
ANIM = ROOT / "results" / "animations"
HOLD_FRAMES = 40
COLORS = {"d1_tip": "#2563eb", "d2_tip": "#16a34a", "lad_dist_tip": "#db2777", "lcx_dist_tip": "#ea580c",
          "om1_tip": "#7c3aed", "am_tip": "#0d9488", "pda_tip": "#b45309", "pl_tip": "#0284c7"}
NAMES = {"d1_tip": "D1 (first diagonal)", "d2_tip": "D2 (second diagonal)",
         "lad_dist_tip": "distal LAD (past stenosis)", "lcx_dist_tip": "distal circumflex",
         "om1_tip": "OM1 (obtuse marginal)", "am_tip": "acute marginal", "pda_tip": "posterior descending",
         "pl_tip": "posterolateral"}
OUTCOME = {"success": "reached", "wrong_outlet": "wrong outlet", "exited_inlet": "exited inlet",
           "timeout": "timed out"}


def _clock(scene, _depsgraph=None) -> None:
    ob = bpy.data.objects.get("Clock")
    if ob is not None:
        ob.data.body = f"t = {(scene.frame_current - 1) * 0.1:4.1f} s"


def build(runs: dict) -> int:
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    scene = bpy.context.scene
    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.93, 0.93, 0.95, 1.0)
    scene.world = world
    scene.view_settings.view_transform = "Standard"
    scene.unit_settings.system, scene.unit_settings.scale_length = "METRIC", 0.001
    scene.unit_settings.length_unit = "MILLIMETERS"
    scene.render.resolution_x, scene.render.resolution_y = 1280, 960

    bfh._import_stl(ASSETS / "complete_heart_body.stl", "Ventricles + aortic root + pulmonary trunk",
                    brs._material("Myocardium", "#9b3b34"))
    lumen_mat = brs._material("Coronary lumen", "#ff4d6d", alpha=0.42)
    for side in ("left", "right"):
        bfh._import_stl(ASSETS / f"complete_{side}_lumen.stl", f"{side.capitalize()} coronary tree (simulated)",
                        lumen_mat)
    bch.build_extras()

    legend = []
    n_frames = 1
    for side, tree in runs["trees"].items():
        for tr in tree["tracks"]:
            if tr["target"] is None:
                color, label, bot_r, trail_r = "#334155", f"{side.capitalize()} tree, Passive Drift", 1.15, 0.45
            else:
                color, label, bot_r, trail_r = COLORS[tr["target"]], NAMES[tr["target"]], 0.95, 0.3
            mat = brs._material(label, color, emit=0.6)
            k = len(tr["p"])
            n_frames = max(n_frames, k)
            trail = brs._curve(f"Trail - {label}", [(tr["p"], 1.0)], trail_r, mat)
            trail.data.bevel_factor_mapping_end = "SEGMENTS"
            for frame, fac in ((1, 0.0), (k, 1.0)):
                trail.data.bevel_factor_end = fac
                trail.data.keyframe_insert("bevel_factor_end", frame=frame)
            bot = brs._sphere(f"Robot - {label}", tr["p"][0], bot_r, mat)
            for i, p in enumerate(tr["p"]):
                bot.location = p
                bot.keyframe_insert("location", frame=i + 1)
            legend.append((side, f"{label}: {OUTCOME[tr['outcome']]} at {tr['t'][-1]:.1f} s", mat))
        for name, p in tree["outlets"].items():
            brs._sphere(f"Outlet {name}", p, 1.6, brs._material(f"Outlet {name}", COLORS[name], alpha=0.6))
    end = n_frames + HOLD_FRAMES
    scene.frame_start, scene.frame_end = 1, end
    scene.render.fps = 20  # 2x simulated speed

    # Camera on a turntable around the heart: starts anterior, one full turn over the video
    pivot = bpy.data.objects.new("Turntable", None)
    pivot.location = (0.0, 0.0, 22.0)
    bpy.context.collection.objects.link(pivot)
    for frame, angle in ((1, 0.0), (end, 2 * math.pi)):
        pivot.rotation_euler = (0.0, 0.0, angle)
        pivot.keyframe_insert("rotation_euler", frame=frame)
    cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    cam.data.lens, cam.data.shift_x = 50, 0.22  # heart left of centre, legend right
    cam.data.shift_y = 0.05  # and slightly lower, clear of the title
    cam.data.clip_start, cam.data.clip_end = 1.0, 5000.0
    bpy.context.collection.objects.link(cam)
    cam.parent = pivot
    cam.location = (0.0, 330.0, 0.0)  # +Y = anterior, looking back at the heart
    cam.rotation_euler = (math.pi / 2, 0.0, math.pi)
    scene.camera = cam
    for rot, energy in (((0.9, 0.0, 2.6), 3.0), ((1.2, 0.0, -0.6), 1.5), ((-1.0, 0.0, 0.4), 1.5)):
        sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
        sun.data.energy, sun.rotation_euler = energy, rot
        bpy.context.collection.objects.link(sun)

    ink = brs._material("Ink", "#1e293b", emit=1.0)
    brs._text("Complete heart: microrobots in both coronary trees", cam, -1.95, 2.42, 0.15, ink)
    brs._text(f"Graph-Guided robot sent to every outlet; blood flow 2% of rest (balloon), seed {runs['seed']}",
              cam, -1.95, 2.2, 0.085, ink)
    brs._text("t =  0.0 s", cam, -1.95, -2.15, 0.17, ink).name = "Clock"
    y = 1.9
    for side in ("left", "right"):
        brs._text(f"{side.capitalize()} coronary tree", cam, 2.5, y, 0.11, ink)
        y -= 0.21
        for s, text, mat in legend:
            if s == side:
                brs._text(text, cam, 2.6, y, 0.088, mat)
                y -= 0.17
        y -= 0.08
    for text in ("Simulated: coronary arteries only (pink, see-through).",
                 "Atria and great vessels shown for anatomy, not simulated.",
                 "Static heart (no beat). Red = oxygenated, blue = deoxygenated.",
                 "Robots drawn enlarged (true diameter 10 um). Plays at 2x."):
        brs._text(text, cam, 2.5, y, 0.07, ink)
        y -= 0.14
    _clock(scene)
    bpy.app.handlers.frame_change_pre.append(_clock)
    scene.frame_set(1)
    return end


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    runs_path = Path(argv[argv.index("--runs") + 1]) if "--runs" in argv else ANIM / "complete_heart_runs.json"
    runs = json.loads(runs_path.read_text(encoding="utf-8"))
    edit = bpy.context.preferences.edit
    old = edit.keyframe_new_interpolation_type
    edit.keyframe_new_interpolation_type = "LINEAR"
    try:
        end = build(runs)
    finally:
        edit.keyframe_new_interpolation_type = old
    scene = bpy.context.scene
    bpy.ops.wm.save_as_mainfile(filepath=str(ANIM / "complete_heart_scene.blend"))
    print(f"[complete_render] saved scene, {end} frames")
    if "--stills" in argv:
        k = argv.index("--stills")
        rest = [a for a in argv[k + 1:] if not a.startswith("--")]
        rest = rest[: next((i for i, a in enumerate(rest) if not a.isdigit()), len(rest)) + 1]
        frames, out_dir = [int(f) for f in rest[:-1]], Path(rest[-1]).resolve()
        scene.eevee.taa_render_samples = 16
        for f in frames:
            scene.frame_set(f)
            scene.render.filepath = str(out_dir / f"complete_f{f:03d}.png")
            bpy.ops.render.render(write_still=True)
            print(f"[complete_render] still {f}")
    if "--video" in argv:
        scene.eevee.taa_render_samples = 16
        settings = scene.render.image_settings
        if hasattr(settings, "media_type"):
            settings.media_type = "VIDEO"
        settings.file_format = "FFMPEG"
        scene.render.ffmpeg.format = "MPEG4"
        scene.render.ffmpeg.codec = "H264"
        scene.render.ffmpeg.constant_rate_factor = "HIGH"
        scene.render.filepath = str(ANIM / "complete_heart.mp4")
        bpy.ops.render.render(animation=True)
        print(f"[complete_render] video written to {ANIM / 'complete_heart.mp4'}")
    if not bpy.app.background:
        bpy.app.timers.register(brs._start_viewport, first_interval=1.0)


if __name__ == "__main__":
    main()
