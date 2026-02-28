import bpy
import math

# --- UTILS ---

def get_or_create_material(name):
    mat = bpy.data.materials.get(name)
    if not mat:
        mat = bpy.data.materials.new(name=name)
        mat.use_nodes = True
    return mat

def create_glow_material(name, color, strength=5.0):
    mat = get_or_create_material(name)
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    node_output = nodes.new(type='ShaderNodeOutputMaterial')
    node_emission = nodes.new(type='ShaderNodeEmission')
    node_gradient = nodes.new(type='ShaderNodeTexGradient')
    node_gradient.gradient_type = 'SPHERICAL'
    
    # We use a mapping node to center the gradient
    node_tex_coord = nodes.new(type='ShaderNodeTexCoord')
    node_mapping = nodes.new(type='ShaderNodeMapping')
    
    node_emission.inputs['Color'].default_value = color
    node_emission.inputs['Strength'].default_value = strength

    links.new(node_tex_coord.outputs['Generated'], node_mapping.inputs['Vector'])
    # Center the spherical gradient (0.5, 0.5, 0.5)
    node_mapping.inputs['Location'].default_value = (-0.5, -0.5, -0.5)
    
    links.new(node_mapping.outputs['Vector'], node_gradient.inputs['Vector'])
    
    # Mix transparency based on gradient
    node_mix = nodes.new(type='ShaderNodeMixShader')
    node_transparent = nodes.new(type='ShaderNodeBsdfTransparent')
    
    # Invert gradient or use ramp for smoother fade
    node_ramp = nodes.new(type='ShaderNodeValToRGB')
    node_ramp.color_ramp.elements[0].position = 0.1
    node_ramp.color_ramp.elements[1].position = 0.6
    
    links.new(node_gradient.outputs['Fac'], node_ramp.inputs['Fac'])
    links.new(node_ramp.outputs['Color'], node_mix.inputs[0])
    links.new(node_transparent.outputs['BSDF'], node_mix.inputs[1])
    links.new(node_emission.outputs['Emission'], node_mix.inputs[2])
    links.new(node_mix.outputs['Shader'], node_output.inputs['Surface'])

    mat.blend_method = 'BLEND'
    mat.shadow_method = 'NONE'
    return mat

# --- REFINEMENT FUNCTIONS ---

def refine_geometry():
    print("Refining Geometry...")
    for obj in bpy.context.scene.objects:
        if obj.type != 'MESH':
            continue
        
        # Smooth and Subdivide Chambers
        is_chamber = any(x in obj.name for x in ["RA", "RV", "LA", "LV"])
        is_vessel = any(x in obj.name for x in ["Artery", "Vein", "Aorta"])
        
        if is_chamber or is_vessel:
            # Shade Smooth
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.shade_smooth()
            
            # Subdivision Surface
            subsurf = obj.modifiers.new(name="Subsurf", type='SUBSURF')
            subsurf.levels = 2
            subsurf.render_levels = 3
            
            # Scaling for chambers
            if "RA" in obj.name or "LA" in obj.name:
                obj.scale[2] *= 0.8  # Atria thinner
            elif "RV" in obj.name or "LV" in obj.name:
                obj.scale[2] *= 1.1  # Ventricles thicker
                
        # Tapering logic (Simplified: slightly scale the object peaks)
        # In a real scenario, we'd scale vertex groups, but for now Subsurf adds organic look.

def refine_materials():
    print("Refining Materials...")
    for obj in bpy.context.scene.objects:
        if not obj.data or not obj.data.materials:
            continue
        
        mat = obj.data.materials[0]
        if not mat.use_nodes:
            continue
            
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if not bsdf:
            continue
            
        # Differentiate Chambers vs Vessels
        if any(x in obj.name for x in ["RA", "RV", "LA", "LV"]):
            bsdf.inputs['Roughness'].default_value = 0.7
            # Lower saturation (manual Tweak to existing color)
            # This assumes Base Color is already set
        elif any(x in obj.name for x in ["Artery", "Vein", "Aorta"]):
            bsdf.inputs['Roughness'].default_value = 0.3
            
        # Glow for Biomarker
        if "Biomarker" in obj.name:
            glow_mat = create_glow_material("Glow_Biomarker", (0.0, 1.0, 0.2, 1.0), strength=10.0)
            obj.data.materials[0] = glow_mat

def setup_blood_flow():
    print("Setting up Blood Flow Particles...")
    for obj in bpy.context.scene.objects:
        if any(x in obj.name for x in ["Artery", "Vein", "Aorta"]):
            # Add Particle System
            part = obj.modifiers.new(name="BloodFlow", type='PARTICLE_SYSTEM')
            settings = part.particle_system.settings
            settings.count = 200
            settings.lifetime = 100
            settings.emit_from = 'VOLUME'
            settings.distribution = 'RAND'
            settings.normal_factor = 2.0
            settings.physics_type = 'NEWTON' # We use physics for motion but pre-baked logic for direction
            
            # Rendering
            settings.render_type = 'HALO'
            # In Blender 4.0, we might want to use Objects as particles for better visibility
            # but Halo/Point is faster for demo.
            
    # Add Turbulence Force Field in Chambers
    for chamber_name in ["RA_center", "RV_center", "LA_center", "LV_center"]:
        if chamber_name in bpy.data.objects:
            parent = bpy.data.objects[chamber_name]
            bpy.ops.object.forcefield_toggle()
            field = bpy.context.active_object
            field.name = f"Turbulence_{chamber_name}"
            field.location = parent.location
            field.field.type = 'TURBULENCE'
            field.field.strength = 5.0
            field.field.size = 10.0

def animate_heartbeat():
    print("Animating Heartbeat (Pulsatile Flow)...")
    # Simple Sinusoidal animation on particle speed or emissive intensity
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 250
    
    # Animate Biomarker Pulse
    biomarker = None
    for obj in bpy.context.scene.objects:
        if "Biomarker" in obj.name:
            biomarker = obj
            break
            
    if biomarker:
        # Animate scale or emission
        biomarker.scale = (1, 1, 1)
        biomarker.keyframe_insert(data_path="scale", frame=1)
        biomarker.scale = (1.2, 1.2, 1.2)
        biomarker.keyframe_insert(data_path="scale", frame=15)
        biomarker.scale = (1, 1, 1)
        biomarker.keyframe_insert(data_path="scale", frame=30)
        
        # Loop animation (Cycles modifier)
        action = biomarker.animation_data.action
        for fcurve in action.fcurves:
            mod = fcurve.modifiers.new(type='CYCLES')

def create_nanobot():
    print("Creating Nanobot...")
    bpy.ops.mesh.primitive_uv_sphere_add(radius=2, location=(20, 90, 0))
    nano = bpy.context.active_object
    nano.name = "Nanobot"
    
    # Add direction marker
    bpy.ops.mesh.primitive_cone_add(radius1=0.5, radius2=0, depth=2, location=(1, 0, 0))
    marker = bpy.context.active_object
    marker.name = "Nanobot_Marker"
    marker.parent = nano
    marker.rotation_euler[1] = math.radians(90)
    
    # Apply special material
    nano_mat = get_or_create_material("Nanobot_Mat")
    nano_mat.node_tree.nodes.get("Principled BSDF").inputs['Base Color'].default_value = (0.8, 0.8, 0.2, 1.0)
    nano.data.materials.append(nano_mat)

def create_nanobot_trajectory():
    print("Creating Nanobot Trajectory Path...")
    # Path: SVC -> RA -> RV -> PA -> PV -> LA -> LV (Biomarker)
    # Using node names from heart_model.py
    path_nodes = ["SVC", "RA_center", "RV_center", "Pulmonary_Artery", 
                  "Pulmonary_Vein", "LA_center", "LV_center"]
    
    # Get positions (assuming nodes are represented by empty objects or we can hardcode for demo)
    # Better: check for active objects with these names
    points = []
    for name in path_nodes:
        if name in bpy.data.objects:
            points.append(bpy.data.objects[name].location)
        else:
            # Fallback to rough coordinates if objects not found
            # (Matches heart_model.py definitions)
            coords = {
                "SVC": (20, 90, 0),
                "RA_center": (20, 50, 0),
                "RV_center": (25, 20, 5),
                "Pulmonary_Artery": (40, 45, 15),
                "Pulmonary_Vein": (80, 50, -10),
                "LA_center": (60, 50, -5),
                "LV_center": (70, 20, 0)
            }
            if name in coords:
                points.append(coords[name])

    if len(points) < 2:
        return

    # Create Bezier Curve
    curve_data = bpy.data.curves.new('NanobotPath', type='CURVE')
    curve_data.dimensions = '3D'
    curve_obj = bpy.data.objects.new('NanobotPath', curve_data)
    bpy.context.collection.objects.link(curve_obj)
    
    polyline = curve_data.splines.new('BEZIER')
    polyline.bezier_points.add(len(points) - 1)
    for i, p in enumerate(points):
        polyline.bezier_points[i].co = p
        polyline.bezier_points[i].handle_left_type = 'AUTO'
        polyline.bezier_points[i].handle_right_type = 'AUTO'
        
    return curve_obj

def animate_nanobot(nano, path_obj):
    if not nano or not path_obj:
        return
        
    # Follow Path Constraint
    constraint = nano.constraints.new(type='FOLLOW_PATH')
    constraint.target = path_obj
    constraint.use_fixed_location = True
    constraint.forward_axis = 'FORWARD_X'
    
    # Animate offset (0 to 1)
    nano.keyframe_insert(data_path='constraints["Follow Path"].offset_factor', frame=1)
    constraint.offset_factor = 1.0
    nano.keyframe_insert(data_path='constraints["Follow Path"].offset_factor', frame=250)

# --- MAIN ---

if __name__ == "__main__":
    refine_geometry()
    refine_materials()
    setup_blood_flow()
    animate_heartbeat()
    create_nanobot()
    
    nano = bpy.data.objects.get("Nanobot")
    path_obj = create_nanobot_trajectory()
    animate_nanobot(nano, path_obj)
    
    print("-" * 30)
    print("REFINEMENT COMPLETE!")
    print("1. Press Space to play animation.")
    print("2. Switch to Material Preview (Z) to see the glow.")
    print("-" * 30)
