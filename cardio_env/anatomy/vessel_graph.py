import json
import numpy as np

class VesselEdge:
    def __init__(self, start_node_id, end_node_id, length, radius, flow_velocity, direction, control_points=None, chamber_id="Vessel", edge_type="Artery", is_valve=False):
        self.start_node_id = start_node_id
        self.end_node_id = end_node_id
        self.length = length
        self.radius = radius
        self.flow_velocity = flow_velocity
        self.direction = np.array(direction) / np.linalg.norm(direction) if np.linalg.norm(direction) > 0 else np.array(direction)
        self.control_points = [np.array(p) for p in control_points] if control_points else []
        self.chamber_id = chamber_id
        self.edge_type = edge_type
        self.is_valve = is_valve

    def to_dict(self):
        return {
            "start_node": self.start_node_id,
            "end_node": self.end_node_id,
            "length": float(self.length),
            "radius": float(self.radius),
            "flow_velocity": float(self.flow_velocity),
            "direction": self.direction.tolist(),
            "control_points": [p.tolist() for p in self.control_points],
            "chamber_id": self.chamber_id,
            "edge_type": self.edge_type,
            "is_valve": self.is_valve
        }

class VascularGraph:
    def __init__(self):
        self.nodes = {} # id: {"pos": np.array, "chamber_id": str}
        self.edges = []
        self.node_counter = 0

    def add_node(self, position, node_id=None, chamber_id="Vessel"):
        if node_id is None:
            node_id = f"node_{self.node_counter}"
            self.node_counter += 1
        self.nodes[node_id] = {"pos": np.array(position), "chamber_id": chamber_id}
        return node_id

    def add_vessel(self, start_id, end_id, radius, flow_velocity, control_points=None, chamber_id="Vessel", edge_type="Artery", is_valve=False):
        if start_id not in self.nodes or end_id not in self.nodes:
            raise ValueError(f"Node {start_id} or {end_id} not in graph")
        
        start_pos = self.nodes[start_id]["pos"]
        end_pos = self.nodes[end_id]["pos"]
        
        vector = end_pos - start_pos
        length = np.linalg.norm(vector)
        direction = vector / length if length > 0 else vector
        
        edge = VesselEdge(start_id, end_id, length, radius, flow_velocity, direction, control_points, chamber_id, edge_type, is_valve)
        self.edges.append(edge)
        return edge

    def export_json(self, filepath):
        data = {
            "nodes": {nid: {"pos": n["pos"].tolist(), "chamber_id": n["chamber_id"]} for nid, n in self.nodes.items()},
            "edges": [e.to_dict() for e in self.edges]
        }
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=4)
        print(f"Vascular graph exported to {filepath}")
