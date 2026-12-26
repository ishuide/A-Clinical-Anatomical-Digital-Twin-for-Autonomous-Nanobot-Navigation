"""Render a separate matched-camera layer for the opened left coronary tree."""

from pathlib import Path

import bpy

s = bpy.context.scene
artery = bpy.data.objects["left coronary system"]
for ob in s.objects:
    if ob.type not in ("LIGHT", "CAMERA") and ob != artery:
        ob.hide_render = True
mat = artery.data.materials[0]
nt = mat.node_tree
nodes = nt.nodes
inner = nodes.get("Principled BSDF")
geometry = nodes.new("ShaderNodeNewGeometry")
transparent = nodes.new("ShaderNodeBsdfTransparent")
mix = nodes.new("ShaderNodeMixShader")
nt.links.new(geometry.outputs["Backfacing"], mix.inputs[0])
nt.links.new(transparent.outputs[0], mix.inputs[1])
nt.links.new(inner.outputs[0], mix.inputs[2])
nt.links.new(mix.outputs[0], nodes.get("Material Output").inputs["Surface"])
inner.inputs["Emission Color"].default_value = (0.2, 0.009, 0.004, 1)
inner.inputs["Emission Strength"].default_value = 0.7
s.cycles.samples = 12
s.render.use_border = True
s.render.use_crop_to_border = False
s.render.border_min_x = 0.25
s.render.border_max_x = 0.89
s.render.border_min_y = 0.04
s.render.border_max_y = 0.62
s.render.filepath = str(Path(__file__).resolve().parents[1] / "results/animations/OpenedLAD.png")
bpy.ops.render.render(write_still=True)
