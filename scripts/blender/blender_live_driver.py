import bpy
import json
import os
import time

# ─── CONFIGURATION ───
# Use absolute path to bypass Blender internal path ambiguity
LIVE_STATE_PATH = r"e:\sem_4_projects\ant1\live_state.json"
MAX_TRAIL_POINTS = 300       
STALE_THRESHOLD  = 3.0       

ACTION_COLORS = {
    "NAVIGATING":        (0.1, 0.5, 1.0, 1.0),   # Blue
    "INIT":             (0.5, 0.5, 0.5, 1.0),   # Grey
    "GRADIENT_LOCKED":   (1.0, 0.9, 0.1, 1.0),   # Yellow
    "DIFFUSING":         (0.1, 1.0, 0.2, 1.0),   # Green
    "COMPLETED":         (0.0, 1.0, 1.0, 1.0),   # Cyan
    "FAILED":            (1.0, 0.1, 0.1, 1.0),   # Red
    "STALE":             (0.3, 0.3, 0.3, 1.0),   # Dark grey
}

_last_pulse = -1

def log_debug(msg):
    print(f"[LIVE_DRIVE] {msg}")
    log_file = r"e:\sem_4_projects\ant1\bridge_log.txt"
    with open(log_file, "a") as f:
        f.write(f"{time.strftime('%H:%M:%S')} | {msg}\n")

def _update_trail(x, y, z):
    trail = bpy.data.objects.get("NanobotTrail")
    if not trail or not trail.data.splines:
        return
    spline = trail.data.splines[0]
    n = len(spline.points)
    spline.points.add(1)
    spline.points[n].co = (x, y, z, 1)

    if n + 1 > MAX_TRAIL_POINTS:
        coords = [(p.co[0], p.co[1], p.co[2]) for p in spline.points[-MAX_TRAIL_POINTS:]]
        trail.data.splines.clear()
        new_spline = trail.data.splines.new('POLY')
        new_spline.points.add(len(coords) - 1)
        for i, (cx, cy, cz) in enumerate(coords):
            new_spline.points[i].co = (cx, cy, cz, 1)

def _set_bot_visuals(obj, state_str, is_stale, distorted):
    if distorted:
        obj.scale = (0, 0, 0)
    else:
        obj.scale = (1, 1, 1)
        if obj.data.materials:
            mat = obj.data.materials[0]
            if mat.use_nodes:
                bsdf = mat.node_tree.nodes.get("Principled BSDF")
                if bsdf:
                    color = ACTION_COLORS.get(state_str if not is_stale else "STALE", (0.1, 0.5, 1.0, 1.0))
                    # Handle both Blender 3.x ('Emission') and 4.x ('Emission Color')
                    for key in ('Emission Color', 'Emission'):
                        if key in bsdf.inputs:
                            bsdf.inputs[key].default_value = color
                            break
                    if 'Emission Strength' in bsdf.inputs:
                        bsdf.inputs['Emission Strength'].default_value = 10.0 if state_str == "DIFFUSING" else 3.0
                    # Also update Base Color for visible change even without emission
                    if 'Base Color' in bsdf.inputs:
                        bsdf.inputs['Base Color'].default_value = color

def update_blender_scene():
    global _last_pulse

    if not os.path.exists(LIVE_STATE_PATH):
        return 0.1

    # ─── Robust JSON read (atomic-write safe) ───
    try:
        with open(LIVE_STATE_PATH, 'r') as f:
            raw = f.read()
        if not raw.strip():
            return 0.03
        state = json.loads(raw)
    except (json.JSONDecodeError, IOError, OSError, ValueError):
        return 0.03          # retry quickly on partial / locked file

    pulse     = state.get("pulse", 0)
    ts        = state.get("timestamp", 0)
    is_stale  = (time.time() - ts) > STALE_THRESHOLD if ts else True
    pos       = state.get("pos")
    bot_state = state.get("state", "INIT")
    distorted = state.get("distorted", False)

    changed = (pulse != _last_pulse)

    # --- 1. Update Nanobot ---
    obj = bpy.data.objects.get("Nanobot")
    if obj and pos:
        _set_bot_visuals(obj, bot_state, is_stale, distorted)
        if not distorted:
            x, y, z = pos
            obj.location = (x, y, z)
            obj.keyframe_insert(data_path="location")  # force depsgraph dirty
            if changed:
                _update_trail(x, y, z)
        else:
            # Enhanced Disintegration: Poof effect (grow then shrink)
            if pulse % 2 == 0:
                 obj.scale = (0, 0, 0)
            else:
                 obj.scale = (1.5, 1.5, 1.5)

    # --- 2. Update Particles ---
    particles_data = state.get("particles", [])
    for i, p_pos in enumerate(particles_data):
        p_obj = bpy.data.objects.get(f"BloodParticle_{i}")
        if p_obj:
            p_obj.location = (p_pos[0], p_pos[1], p_pos[2])

    # --- 3. Biomarker visual ---
    bio = bpy.data.objects.get("Biomarker")
    if bio:
        if "biomarker_pos" in state:
            b_loc = state["biomarker_pos"]
            bio.location = (b_loc[0], b_loc[1], b_loc[2])

        peak = state.get("peak_concentration", 100)
        scale_val = max(0.01, peak / 100.0)
        bio.scale = (scale_val, scale_val, scale_val)

        if bio.data.materials:
            mat = bio.data.materials[0]
            if mat.use_nodes:
                emit = mat.node_tree.nodes.get("Emission")
                if emit and 'Strength' in emit.inputs:
                    action_summary = state.get("action", "")
                    is_diffusing = "diffusing" in action_summary.lower()
                    emit.inputs['Strength'].default_value = 20.0 if is_diffusing else (10.0 * scale_val)

    if changed:
        _last_pulse = pulse

    # ─── Viewport Refresh (force) ───
    try:
        dg = bpy.context.evaluated_depsgraph_get()
        dg.update()
    except Exception:
        pass
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()

    return 0.03                  # ~33 Hz polling

# ─── Auto-register (runs on import AND on explicit __main__ execution) ───
def _register_driver():
    # Unregister any previous instance
    try:
        if bpy.app.timers.is_registered(update_blender_scene):
            bpy.app.timers.unregister(update_blender_scene)
    except Exception:
        pass
    bpy.app.timers.register(update_blender_scene, first_interval=0.1)
    log_debug(f"Driver registered – polling {LIVE_STATE_PATH}")

_register_driver()
