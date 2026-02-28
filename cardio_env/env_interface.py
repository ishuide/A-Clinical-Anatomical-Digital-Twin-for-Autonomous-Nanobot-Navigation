import os
import numpy as np
from cardio_env.anatomy.heart_model import create_basic_heart
from cardio_env.anatomy.flow_field import FlowField
from cardio_env.anatomy.biomarker_field import BiomarkerField
from cardio_env.geometry.tube_generator import generate_tube_mesh, combine_meshes
from cardio_env.geometry.mesh_export import export_obj_collections

class CardioEnv:
    def __init__(self, export_dir="cardio_env/export"):
        self.export_dir = export_dir
        if not os.path.exists(self.export_dir):
            os.makedirs(self.export_dir)
            
        # 1. Initialize Ground Truth (Vascular Graph)
        self.graph = create_basic_heart()
        
        # 2. Physics Layer (Flow Field)
        self.flow_field = FlowField(self.graph)
        
        # 3. Biomarker Layer (Target Signal)
        # Placing biomarker in the Left Ventricle (LV_center)
        lv_pos = self.graph.nodes["LV_center"]["pos"]
        self.biomarker = BiomarkerField(source_pos=lv_pos)
        
        self.sim_time = 0.0

    def step(self, dt=0.05):
        """Advance simulation time for pulsatile effects"""
        self.sim_time += dt
        self.flow_field.set_time(self.sim_time)

    def get_sensor_data(self, position):
        """
        Sensor abstraction for the nanobot.
        Returns: {flow_v, flow_speed, concentration, gradient}
        """
        flow_v = self.flow_field.get_flow_at_point(position)
        field_data = self.biomarker.get_field_data(position)
        
        return {
            "flow_vector": flow_v.tolist(),
            "flow_speed": float(np.linalg.norm(flow_v)),
            "biomarker_concentration": float(field_data["concentration"]),
            "biomarker_gradient": field_data["gradient"]
        }
        
    def export_all(self):
        """
        Exports the three required files.
        """
        print("Starting environment export...")
        
        # 1. Vascular Graph (JSON)
        graph_path = os.path.join(self.export_dir, "vascular_graph.json")
        self.graph.export_json(graph_path)
        
        # 2. Flow Map (NPY) - Static snapshot
        flow_path = os.path.join(self.export_dir, "flow_map.npy")
        coords = np.array([n["pos"] for n in self.graph.nodes.values()])
        padding = 30
        bounds = (
            (coords[:, 0].min() - padding, coords[:, 0].max() + padding),
            (coords[:, 1].min() - padding, coords[:, 1].max() + padding),
            (coords[:, 2].min() - padding, coords[:, 2].max() + padding)
        )
        self.flow_field.export_flow_map(flow_path, bounds, resolution=(32, 32, 10))
        
        # 3. Anatomy Mesh (OBJ with Collections)
        mesh_path = os.path.join(self.export_dir, "anatomy_mesh.obj")
        collections = {} # chamber_id -> list of (v, f)
        
        from cardio_env.geometry.tube_generator import interpolate_spline
        
        for edge in self.graph.edges:
            start_pos = self.graph.nodes[edge.start_node_id]["pos"]
            end_pos = self.graph.nodes[edge.end_node_id]["pos"]
            
            cid = edge.chamber_id
            
            # --- HIGH-FIDELITY SEGMENTED GEOMETRY FOR CHAMBERS ---
            if cid in ["RA", "RV", "LA", "LV"]:
                # Create an ellipsoid shell instead of a tube for chambers
                u, v = np.mgrid[0:2*np.pi:12j, 0:np.pi:8j]
                # Center-based scaling for organic shape
                center = (start_pos + end_pos) / 2
                rx, ry, rz = edge.radius, edge.radius * 1.5, edge.radius * 0.8
                
                x = center[0] + rx * np.cos(u) * np.sin(v)
                y = center[1] + ry * np.sin(u) * np.sin(v)
                z = center[2] + rz * np.cos(v)
                
                chamber_verts = np.stack([x.flatten(), y.flatten(), z.flatten()], axis=1)
                
                if cid not in collections: collections[cid] = []
                # Simple vertex blob for now, can be triangulated for better OBJ support
                collections[cid].append((chamber_verts, []))
            else:
                control_points = [start_pos] + edge.control_points + [end_pos]
                path = interpolate_spline(control_points, num_segments=15)
                
                v, f = generate_tube_mesh(path, edge.radius)
                if len(v) > 0:
                    if cid not in collections: collections[cid] = []
                    collections[cid].append((v, f))
        
        # Combine meshes per collection
        mesh_data_list = []
        for cid, meshes in collections.items():
            full_v = []
            full_f = []
            offset = 0
            for v, f in meshes:
                full_v.extend(v)
                if len(f) > 0:
                    full_f.extend(np.array(f) + offset)
                offset += len(v)
            mesh_data_list.append({"name": cid, "vertices": np.array(full_v), "faces": np.array(full_f)})
            
        # 4. Biomarker Ghost Mesh (for Blender)
        lv_pos = self.biomarker.source_pos
        u, v = np.mgrid[0:2*np.pi:10j, 0:np.pi:6j]
        x = lv_pos[0] + 4 * np.cos(u) * np.sin(v)
        y = lv_pos[1] + 4 * np.sin(u) * np.sin(v)
        z = lv_pos[2] + 4 * np.cos(v)
        
        sphere_verts = np.stack([x.flatten(), y.flatten(), z.flatten()], axis=1)
        mesh_data_list.append({"name": "Biomarker", "vertices": sphere_verts, "faces": []})
            
        export_obj_collections(mesh_data_list, mesh_path)
        
        print(f"Export complete. Files saved in {self.export_dir}")

if __name__ == "__main__":
    env = CardioEnv()
    env.export_all()
