import bpy
import math

# ─── TUNABLES (edit these to taste) ──────────────────────────────────
BODY_OPACITY        = 0.25                        # 0 = invisible, 1 = solid
BODY_TINT           = (0.75, 0.85, 1.0, 1.0)     # cool-blue glass tint
EDGE_GLOW_STRENGTH  = 0.4                         # subtle rim glow
FRESNEL_IOR         = 1.50                        # higher = edges more visible
BACKGROUND_COLOR    = (0.005, 0.005, 0.015, 1.0)  # near-black backdrop
SUBDIVISION_VIEWPORT = 2
SUBDIVISION_RENDER   = 3


# ─── CLEANUP ─────────────────────────────────────────────────────────

def remove_existing_body():
    """Delete previous body + lights so the script is re-runnable."""
    for name in ["HumanBody", "BodyKeyLight", "BodyRimLight", "BodyFillLight"]:
        obj = bpy.data.objects.get(name)
        if obj:
            bpy.data.objects.remove(obj, do_unlink=True)


# ─── HUMAN BODY MESH ─────────────────────────────────────────────────

def create_human_body():
    """
    Procedural human body via Skin + Subdivision modifiers.
    Coordinates are aligned so the existing heart model (center ≈ 45, 45, 5)
    sits anatomically in the left-chest cavity.
    """
    bpy.ops.object.select_all(action='DESELECT')

    # Heart-model center (from heart_model.py)
    HCX, HCZ = 45, 5

    # ── Vertices  (X = left/right, Y = vertical, Z = front/back) ──
    verts = [
        # HEAD / NECK
        (HCX,     250,  HCZ),        # 0  crown
        (HCX,     230,  HCZ),        # 1  head centre
        (HCX,     208,  HCZ),        # 2  chin
        (HCX,     190,  HCZ),        # 3  neck

        # TORSO  (spine from clavicle → pelvis)
        (HCX,     155,  HCZ),        # 4  clavicle / upper chest
        (HCX,     110,  HCZ),        # 5  mid-upper chest
        (HCX,      65,  HCZ),        # 6  mid chest
        (HCX,      20,  HCZ),        # 7  lower ribs
        (HCX,     -30,  HCZ),        # 8  navel
        (HCX,     -75,  HCZ),        # 9  pelvis

        # LEFT ARM
        (HCX - 88,  158, HCZ),       # 10 L shoulder
        (HCX - 108, 105, HCZ),       # 11 L upper arm
        (HCX - 114,  45, HCZ),       # 12 L elbow
        (HCX - 117, -15, HCZ),       # 13 L forearm
        (HCX - 119, -70, HCZ),       # 14 L wrist
        (HCX - 119, -105, HCZ),      # 15 L hand

        # RIGHT ARM
        (HCX + 88,  158, HCZ),       # 16 R shoulder
        (HCX + 108, 105, HCZ),       # 17 R upper arm
        (HCX + 114,  45, HCZ),       # 18 R elbow
        (HCX + 117, -15, HCZ),       # 19 R forearm
        (HCX + 119, -70, HCZ),       # 20 R wrist
        (HCX + 119, -105, HCZ),      # 21 R hand

        # LEFT LEG
        (HCX - 36,  -90, HCZ),       # 22 L hip
        (HCX - 36, -155, HCZ),       # 23 L mid-thigh
        (HCX - 32, -235, HCZ),       # 24 L knee
        (HCX - 30, -315, HCZ),       # 25 L shin
        (HCX - 27, -380, HCZ),       # 26 L ankle
        (HCX - 27, -398, HCZ + 14),  # 27 L foot

        # RIGHT LEG
        (HCX + 36,  -90, HCZ),       # 28 R hip
        (HCX + 36, -155, HCZ),       # 29 R mid-thigh
        (HCX + 32, -235, HCZ),       # 30 R knee
        (HCX + 28, -315, HCZ),       # 31 R shin
        (HCX + 27, -380, HCZ),       # 32 R ankle
        (HCX + 27, -398, HCZ + 14),  # 33 R foot
    ]

    # ── Edge connectivity ──
    edges = [
        # spine
        (0,1),(1,2),(2,3),(3,4),(4,5),(5,6),(6,7),(7,8),(8,9),
        # left arm   (branches from clavicle #4)
        (4,10),(10,11),(11,12),(12,13),(13,14),(14,15),
        # right arm  (branches from clavicle #4)
        (4,16),(16,17),(17,18),(18,19),(19,20),(20,21),
        # left leg   (branches from pelvis #9)
        (9,22),(22,23),(23,24),(24,25),(25,26),(26,27),
        # right leg  (branches from pelvis #9)
        (9,28),(28,29),(29,30),(30,31),(31,32),(32,33),
    ]

    # ── Skin radii (rx, ry) per vertex ──
    radii = {
        # head / neck
        0:(10,10), 1:(22,24), 2:(18,20), 3:(14,14),
        # torso  – wide enough to surround heart model (X 20-80, Z -10..28)
        4:(44,30), 5:(48,33), 6:(48,32), 7:(44,28),
        8:(38,24), 9:(22,22),
        # L arm
        10:(17,17), 11:(13,13), 12:(12,12), 13:(10,10),
        14:(7,7),   15:(4,10),
        # R arm
        16:(17,17), 17:(13,13), 18:(12,12), 19:(10,10),
        20:(7,7),   21:(4,10),
        # L leg
        22:(24,22), 23:(20,18), 24:(15,15), 25:(12,12),
        26:(9,9),   27:(6,14),
        # R leg
        28:(24,22), 29:(20,18), 30:(15,15), 31:(12,12),
        32:(9,9),   33:(6,14),
    }

    # ── Create mesh object ──
    mesh = bpy.data.meshes.new("HumanBody_Mesh")
    mesh.from_pydata(verts, edges, [])
    mesh.update()

    body = bpy.data.objects.new("HumanBody", mesh)
    bpy.context.collection.objects.link(body)
    bpy.context.view_layer.objects.active = body
    body.select_set(True)

    # Skin modifier
    skin = body.modifiers.new("Skin", type='SKIN')
    for idx, (rx, ry) in radii.items():
        body.data.skin_vertices[0].data[idx].radius = (rx, ry)
    body.data.skin_vertices[0].data[3].use_root = True  # neck as root

    # Subdivision Surface
    sub = body.modifiers.new("Subdivision", type='SUBSURF')
    sub.levels        = SUBDIVISION_VIEWPORT
    sub.render_levels = SUBDIVISION_RENDER

    # Corrective Smooth – softens artefacts at shoulder / hip branches
    cs = body.modifiers.new("CorrectiveSmooth", type='CORRECTIVE_SMOOTH')
    cs.iterations = 5

    # Shade smooth
    bpy.ops.object.shade_smooth()

    # ── Transparent material ──
    mat = _build_transparent_material()
    body.data.materials.append(mat)

    # Viewport tint (visible even in Solid view)
    body.color = (0.7, 0.8, 1.0, 0.12)

    return body


# ─── MATERIAL ─────────────────────────────────────────────────────────

def _build_transparent_material():
    """
    Glass + Transparent BSDF blended by Fresnel.
    Edges glow faintly; centre is see-through.
    """
    mat = bpy.data.materials.new(name="TransparentBody_Mat")
    mat.use_nodes = True

    # EEVEE transparency (try/except for Blender 4.x compat)
    for attr, val in [
        ("blend_method",          "BLEND"),
        ("shadow_method",         "NONE"),
        ("use_backface_culling",  False),
        ("show_transparent_back", True),
    ]:
        try:
            setattr(mat, attr, val)
        except Exception:
            pass

    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    # --- nodes ---
    out   = nodes.new('ShaderNodeOutputMaterial');  out.location   = (900, 0)
    mix   = nodes.new('ShaderNodeMixShader');       mix.location   = (700, 0)
    trans = nodes.new('ShaderNodeBsdfTransparent'); trans.location = (400, -120)
    glass = nodes.new('ShaderNodeBsdfGlass');       glass.location = (400, 120)
    fres  = nodes.new('ShaderNodeFresnel');         fres.location  = (50,  200)
    ramp  = nodes.new('ShaderNodeValToRGB');        ramp.location  = (250, 250)
    mul   = nodes.new('ShaderNodeMath');            mul.location   = (450, 250)
    emit  = nodes.new('ShaderNodeEmission');        emit.location  = (400, 0)
    add   = nodes.new('ShaderNodeAddShader');       add.location   = (560, 100)

    # Glass settings
    glass.inputs['Color'].default_value      = BODY_TINT
    glass.inputs['Roughness'].default_value  = 0.05
    glass.inputs['IOR'].default_value        = 1.05

    # Fresnel → Color Ramp (controls edge width)
    fres.inputs['IOR'].default_value = FRESNEL_IOR
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color    = (0, 0, 0, 1)
    ramp.color_ramp.elements[1].position = 0.6
    ramp.color_ramp.elements[1].color    = (1, 1, 1, 1)

    # Multiply Fresnel result by opacity slider
    mul.operation = 'MULTIPLY'
    mul.inputs[1].default_value = BODY_OPACITY

    # Subtle edge emission
    emit.inputs['Color'].default_value    = (0.5, 0.7, 1.0, 1.0)
    emit.inputs['Strength'].default_value = EDGE_GLOW_STRENGTH

    # --- links ---
    links.new(fres.outputs['Fac'],        ramp.inputs['Fac'])
    links.new(ramp.outputs['Color'],      mul.inputs[0])
    links.new(mul.outputs['Value'],       mix.inputs[0])       # drive mix factor
    links.new(trans.outputs['BSDF'],      mix.inputs[1])       # transparent when facing
    links.new(glass.outputs['BSDF'],      add.inputs[0])       # glass at edges
    links.new(emit.outputs['Emission'],   add.inputs[1])       # + edge glow
    links.new(add.outputs['Shader'],      mix.inputs[2])
    links.new(mix.outputs['Shader'],      out.inputs['Surface'])

    return mat


# ─── SCENE SETUP ──────────────────────────────────────────────────────

def setup_visualization_scene():
    """Dark background + 3-point lighting for the transparent-body look."""

    # World background
    world = bpy.context.scene.world
    if not world:
        world = bpy.data.worlds.new("World")
        bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs['Color'].default_value    = BACKGROUND_COLOR
        bg.inputs['Strength'].default_value = 0.3

    # Key light (front-right, above)
    bpy.ops.object.light_add(type='AREA', location=(250, 150, 300))
    kl = bpy.context.active_object
    kl.name        = "BodyKeyLight"
    kl.data.energy = 100000
    kl.data.color  = (1.0, 0.97, 0.93)
    kl.data.size   = 200

    # Rim light (back-left, cool blue – highlights body edges)
    bpy.ops.object.light_add(type='AREA', location=(-150, -100, 200))
    rl = bpy.context.active_object
    rl.name        = "BodyRimLight"
    rl.data.energy = 50000
    rl.data.color  = (0.6, 0.7, 1.0)
    rl.data.size   = 150

    # Fill light (below, for leg visibility)
    bpy.ops.object.light_add(type='AREA', location=(45, -250, -200))
    fl = bpy.context.active_object
    fl.name        = "BodyFillLight"
    fl.data.energy = 25000
    fl.data.color  = (0.8, 0.85, 1.0)
    fl.data.size   = 250

    # EEVEE transparency helpers
    try:
        bpy.context.scene.eevee.use_ssr            = True
        bpy.context.scene.eevee.use_ssr_refraction  = True
    except Exception:
        pass


# ─── ENTRY POINT (run inside Blender) ─────────────────────────────────

if __name__ == "__main__":
    print("=" * 50)
    print("  TRANSPARENT HUMAN BODY  –  Nanobot Visualisation")
    print("=" * 50)

    remove_existing_body()
    body = create_human_body()
    setup_visualization_scene()

    print()
    print("  Body created around heart model.")
    print("  -> Press Z -> Material Preview to see transparency.")
    print("  -> Heart / Nanobot / Trail / Biomarker are untouched.")
    print("  -> Tweak BODY_OPACITY at top of script to adjust.")
    print("=" * 50)
