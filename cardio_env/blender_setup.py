import bpy

def create_material(name, color, roughness=0.5, emission=0.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    bsdf = nodes.get("Principled BSDF")
    
    if bsdf:
        bsdf.inputs['Base Color'].default_value = color
        bsdf.inputs['Roughness'].default_value = roughness
        if emission > 0:
            bsdf.inputs['Emission Strength'].default_value = emission
            bsdf.inputs['Emission Color'].default_value = color
    return mat

def setup_cardio_materials():
    # Define Material Dictionary (R, G, B, A)
    materials = {
        "Artery": create_material("Artery_Mat", (0.5, 0.0, 0.0, 1.0), roughness=0.8),
        "Aorta": create_material("Aorta_Mat", (0.3, 0.0, 0.0, 1.0), roughness=0.9),
        "Vein": create_material("Vein_Mat", (0.0, 0.0, 0.5, 1.0), roughness=0.5),
        "RA": create_material("Chamber_Mat", (0.8, 0.7, 0.7, 1.0), roughness=0.4),
        "RV": create_material("Chamber_Mat", (0.8, 0.7, 0.7, 1.0), roughness=0.4),
        "LA": create_material("Chamber_Mat", (0.7, 0.7, 0.8, 1.0), roughness=0.4),
        "LV": create_material("Chamber_Mat", (0.7, 0.7, 0.8, 1.0), roughness=0.4),
        "Valve": create_material("Valve_Mat", (0.1, 0.1, 0.1, 1.0), roughness=1.0),
        "Septum": create_material("Septum_Mat", (0.4, 0.4, 0.4, 1.0), roughness=1.0),
        "Biomarker": create_material("Biomarker_Mat", (0.0, 1.0, 0.0, 1.0), emission=5.0)
    }

    # Assign materials based on object names
    for obj in bpy.context.scene.objects:
        for key, mat in materials.items():
            if key in obj.name:
                if obj.data.materials:
                    obj.data.materials[0] = mat
                else:
                    obj.data.materials.append(mat)
                print(f"Assigned {mat.name} to {obj.name}")

if __name__ == "__main__":
    print("-" * 30)
    print("HOW TO SEE THE COLORS:")
    print("1. Press 'Z' in the 3D View and select 'Material Preview'.")
    print("2. OR click the 3rd sphere icon in the top-right corner of the 1] Viewport.")
    print("-" * 30)
    
    setup_cardio_materials()
    try:
        # For Blender < 4.2
        bpy.context.scene.eevee.use_bloom = True
        print("Enabled EEVEE Bloom.")
    except AttributeError:
        # For Blender 4.2+
        print("Note: Running Blender 4.2+. Bloom is now handled in the Compositor.")
    
    print("Materials assigned. Switch to Material Preview to see them!")
