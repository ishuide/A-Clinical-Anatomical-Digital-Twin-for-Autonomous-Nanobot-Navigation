import numpy as np

class FlowField:
    def __init__(self, vascular_graph):
        self.graph = vascular_graph
        self.time = 0.0

    def set_time(self, t):
        self.time = t

    def get_flow_at_point(self, point):
        """
        Calculates blood flow vector at a point.
        Includes directional valve constraints and pulsatile modulation.
        """
        point = np.array(point)
        best_flow = np.zeros(3)
        min_dist = float('inf')

        # Pulsatile modulation factor: v(t) = v_base * (1 + 0.5 * sin(2*pi*t))
        # Assuming heartbeat frequency of 1Hz (t is in seconds)
        pulsation = 1.0 + 0.5 * np.sin(2 * np.pi * self.time)

        for edge in self.graph.edges:
            start_pos = self.graph.nodes[edge.start_node_id]["pos"]
            end_pos = self.graph.nodes[edge.end_node_id]["pos"]
            
            pa = point - start_pos
            ba = end_pos - start_pos
            h = np.clip(np.dot(pa, ba) / np.dot(ba, ba), 0, 1)
            dist = np.linalg.norm(pa - ba * h)
            
            if dist < min_dist:
                min_dist = dist
                # Physics calculation: F_flow = v_f * d_hat
                v_mag = edge.flow_velocity * pulsation
                
                # Valve logic: If it's a valve, check if time-phase allows flow
                # (Simplified: Valves open during systolic phase, close in diastolic)
                if edge.is_valve:
                    is_open = np.sin(2 * np.pi * self.time) > -0.2 # Open 60% of time
                    if not is_open:
                        v_mag = 0.0

                if dist <= edge.radius:
                    best_flow = v_mag * edge.direction
                else:
                    decay = np.exp(-(dist - edge.radius) / 2.0)
                    best_flow = v_mag * edge.direction * decay
        
        return best_flow

    def export_flow_map(self, filepath, bounds, resolution=(10, 10, 10)):
        (xmin, xmax), (ymin, ymax), (zmin, zmax) = bounds
        x = np.linspace(xmin, xmax, resolution[0])
        y = np.linspace(ymin, ymax, resolution[1])
        z = np.linspace(zmin, zmax, resolution[2])
        
        grid = np.zeros(resolution + (3,))
        for i in range(resolution[0]):
            for j in range(resolution[1]):
                for k in range(resolution[2]):
                    grid[i, j, k] = self.get_flow_at_point([x[i], y[j], z[k]])
                    
        np.save(filepath, grid)
        print(f"Flow map exported to {filepath}")
