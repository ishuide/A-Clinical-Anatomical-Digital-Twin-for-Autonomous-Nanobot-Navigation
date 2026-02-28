import bpy
import os
import sys

# ─── PATHS ───
ROOT_DIR = r"e:\sem_4_projects\ant1"
OBJ_PATH  = os.path.join(ROOT_DIR, "cardio_env", "export", "anatomy_mesh.obj")
SETUP_SCRIPT = os.path.join(ROOT_DIR, "cardio_env", "blender_setup.py")
DRIVER_SCRIPT = os.path.join(ROOT_DIR, "blender_live_driver.py")

def setup_scene():
    # 1. Clear Scene
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete()

    # 2. Import Anatomy Mesh
    if os.path.exists(OBJ_PATH):
        bpy.ops.wm.obj_import(filepath=OBJ_PATH)
        print(f"Imported anatomy from {OBJ_PATH}")
    else:
        print(f"ERROR: Anatomy mesh not found at {OBJ_PATH}")

    # 3. Create Nanobot (Icosphere)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=1.5, location=(20, 90, 0))
    nano = bpy.context.active_object
    nano.name = "Nanobot"
    
    # Nanobot Material
    mat_nano = bpy.data.materials.new(name="Nanobot_Mat")
    mat_nano.use_nodes = True
    bsdf = mat_nano.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs['Base Color'].default_value = (0.2, 0.6, 1.0, 1.0) # Start as blue
    nano.data.materials.append(mat_nano)

    # 4. Create Biomarker (Icosphere)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=5.0, location=(70, 20, 0))
    bio = bpy.context.active_object
    bio.name = "Biomarker"
    
    # Biomarker Material (Glow)
    mat_bio = bpy.data.materials.new(name="Biomarker_Mat")
    mat_bio.use_nodes = True
    nodes = mat_bio.node_tree.nodes
    nodes.clear()
    node_out = nodes.new(type='ShaderNodeOutputMaterial')
    node_emit = nodes.new(type='ShaderNodeEmission')
    node_emit.inputs['Color'].default_value = (0.0, 1.0, 0.2, 1.0)
    node_emit.inputs['Strength'].default_value = 10.0
    mat_bio.node_tree.links.new(node_emit.outputs['Emission'], node_out.inputs['Surface'])
    bio.data.materials.append(mat_bio)

    # 5. Create Nanobot Trail (Curved Path)
    curve_data = bpy.data.curves.new('NanobotTrail', type='CURVE')
    curve_data.dimensions = '3D'
    curve_obj = bpy.data.objects.new('NanobotTrail', curve_data)
    bpy.context.collection.objects.link(curve_obj)
    
    spline = curve_data.splines.new('POLY')
    spline.points.add(0) # Start with 1 point (driver will add more)
    spline.points[0].co = (20, 90, 0, 1)
    
    # Trail Material
    mat_trail = bpy.data.materials.new(name="Trail_Mat")
    mat_trail.use_nodes = True
    mat_trail.node_tree.nodes.get("Principled BSDF").inputs['Base Color'].default_value = (1, 1, 0, 1) # Yellow
    curve_obj.data.materials.append(mat_trail)
    curve_obj.data.bevel_depth = 0.2

    # 6. Run Support Scripts
    # Run Materials Setup
    if os.path.exists(SETUP_SCRIPT):
        with open(SETUP_SCRIPT, 'r') as f:
            exec(f.read(), globals())
    
    # Run Live Driver
    if os.path.exists(DRIVER_SCRIPT):
        with open(DRIVER_SCRIPT, 'r') as f:
            exec(f.read(), globals())

    print("Scene setup complete. Nanobot, Biomarker, and Trail initialized.")
    print("Live driver is active and listening for Streamlit updates.")

if __name__ == "__main__":
    setup_scene()
