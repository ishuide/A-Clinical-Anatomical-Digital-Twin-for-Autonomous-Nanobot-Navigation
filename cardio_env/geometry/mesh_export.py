def export_obj_collections(mesh_data_list, filepath):
    """
    Exports vertices and faces to an OBJ file, grouping by chamber/collection.
    mesh_data_list: list of dicts {"name": str, "vertices": ndarray, "faces": ndarray}
    """
    with open(filepath, 'w') as f:
        f.write("# Cardio anatomy mesh with collections\n")
        
        v_offset = 1
        for collection in mesh_data_list:
            name = collection["name"]
            vertices = collection["vertices"]
            faces = collection["faces"]
            
            if len(vertices) == 0:
                continue
                
            f.write(f"o {name}\n")
            for v in vertices:
                f.write(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n")
            
            for face in faces:
                # Adjust face indices by current cumulative vertex offset
                f1 = int(face[0]) + v_offset - 1
                f2 = int(face[1]) + v_offset - 1
                f3 = int(face[2]) + v_offset - 1
                f.write(f"f {f1} {f2} {f3}\n")
            
            v_offset += len(vertices)
            
    print(f"Mesh with collections exported to {filepath}")

def export_obj(vertices, faces, filepath):
    """Fallback to single object export"""
    from .mesh_export import export_obj_collections
    export_obj_collections([{"name": "Heart", "vertices": vertices, "faces": faces}], filepath)
