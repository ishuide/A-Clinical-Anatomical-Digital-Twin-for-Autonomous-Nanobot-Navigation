import bpy
import random

def create_blood_particles(num_particles=50):
    # Create a collection for particles
    coll = bpy.data.collections.get("BloodParticles")
    if not coll:
        coll = bpy.data.collections.new("BloodParticles")
        bpy.context.scene.collection.children.link(coll)
    
    # Create a template particle (small red icosphere)
    if "ParticleTemplate" not in bpy.data.objects:
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=0.5)
        template = bpy.context.active_object
        template.name = "ParticleTemplate"
        template.hide_viewport = True
        template.hide_render = True
        
        # Red material
        mat = bpy.data.materials.new(name="BloodMaterial")
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        bsdf = nodes.get("Principled BSDF")
        bsdf.inputs['Base Color'].default_value = (0.8, 0.0, 0.0, 1.0)
        template.data.materials.append(mat)

    # Spawn particles
    for i in range(num_particles):
        name = f"BloodParticle_{i}"
        if name not in bpy.data.objects:
            obj = bpy.data.objects.get("ParticleTemplate").copy()
            obj.name = name
            obj.hide_viewport = False
            obj.hide_render = False
            coll.objects.link(obj)
            obj.location = (random.uniform(20, 80), random.uniform(20, 80), random.uniform(-10, 10))

if __name__ == "__main__":
    create_blood_particles(40)
    print("Blender blood particles initialized.")
