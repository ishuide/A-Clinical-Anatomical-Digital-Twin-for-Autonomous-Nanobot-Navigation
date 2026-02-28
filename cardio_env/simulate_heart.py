import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from cardio_env.env_interface import CardioEnv
import os

class HeartSimulation:
    def __init__(self):
        self.env = CardioEnv()
        self.fig = plt.figure(figsize=(12, 10))
        self.ax = self.fig.add_subplot(111, projection='3d')
        
        # Simulation parameters
        self.num_particles = 150
        self.particles = [] # list of {"pos": np.array, "chamber": str}
        self.dt = 0.05
        
        # Color Map
        self.colors = {
            "RA": "lightsalmon",
            "RV": "indianred",
            "LA": "lightsteelblue",
            "LV": "cornflowerblue",
            "Vein": "blue",
            "Artery": "red",
            "Aorta": "darkred",
            "Valve": "black",
            "Septum": "grey"
        }
        
        self.init_particles()

    def init_particles(self):
        """Randomly place particles near nodes to start flow"""
        node_ids = list(self.env.graph.nodes.keys())
        for _ in range(self.num_particles):
            nid = np.random.choice(node_ids)
            pos = self.env.graph.nodes[nid]["pos"] + np.random.normal(0, 2, 3)
            self.particles.append(pos)

    def draw_static_elements(self):
        """Draw vessels and nodes"""
        nodes = self.env.graph.nodes
        edges = self.env.graph.edges
        
        from cardio_env.geometry.tube_generator import interpolate_spline
        
        for edge in edges:
            p1 = nodes[edge.start_node_id]["pos"]
            p2 = nodes[edge.end_node_id]["pos"]
            all_pts = [p1] + edge.control_points + [p2]
            path = np.array(interpolate_spline(all_pts, num_segments=10))
            
            color = self.colors.get(edge.chamber_id, self.colors.get(edge.edge_type, "grey"))
            alpha = 0.15 if edge.chamber_id != "Valve" else 0.8
            self.ax.plot(path[:, 0], path[:, 1], path[:, 2], color=color, alpha=alpha, linewidth=edge.radius/2)

    def update(self, frame):
        self.ax.clear()
        self.draw_static_elements()
        self.env.step(self.dt)
        
        new_positions = []
        for pos in self.particles:
            # 1. Sense local flow
            flow = self.env.flow_field.get_flow_at_point(pos)
            
            # 2. Move particle
            new_pos = pos + flow * 5.0 # Scale for visibility
            
            # 3. Boundary check (reset if out of bounds)
            if np.linalg.norm(new_pos - np.array([40, 40, 5])) > 100:
                # Reset to a random venous entry (SVC or IVC or PV)
                entry = np.random.choice(["SVC", "IVC", "Pulmonary_Vein"])
                new_pos = self.env.graph.nodes[entry]["pos"] + np.random.normal(0, 2, 3)
                
            new_positions.append(new_pos)
        
        self.particles = new_positions
        np_particles = np.array(self.particles)
        
        # Draw particles
        self.ax.scatter(np_particles[:, 0], np_particles[:, 1], np_particles[:, 2], 
                        c='gold', s=15, edgecolors='black', alpha=0.8, label="Blood Flow")
        
        self.ax.set_title(f"Heart Fluid Dynamics (Time: {self.env.sim_time:.2f}s)")
        self.ax.set_xlabel("X (mm)")
        self.ax.set_ylabel("Y (mm)")
        self.ax.set_zlabel("Z (mm)")
        self.ax.legend()
        
    def run(self):
        print("Starting interactive simulation...")
        ani = FuncAnimation(self.fig, self.update, frames=200, interval=50)
        plt.show()

if __name__ == "__main__":
    sim = HeartSimulation()
    sim.run()
