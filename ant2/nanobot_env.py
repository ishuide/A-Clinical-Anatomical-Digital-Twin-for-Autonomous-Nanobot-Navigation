import numpy as np
import sys
import os

# Add relevant paths
curr_dir = os.path.dirname(os.path.abspath(__file__))
ant1_dir = os.path.abspath(os.path.join(curr_dir, "..", "ant1"))
cardio_env_dir = os.path.join(ant1_dir, "cardio_env")

for path in [curr_dir, ant1_dir, cardio_env_dir]:
    if path not in sys.path:
        sys.path.insert(0, path)

from env_interface import CardioEnv
from physics_engine import PhysicsEngine
from vessel_utils import precompute_distances, get_node_type
from biomarker import Biomarker

class NanobotEnv:
    def __init__(self, target_chambers=["RA_center", "RV_center", "LA_center", "LV_center"]):
        self.cardio_env = CardioEnv()
        self.physics = PhysicsEngine(dt=0.1)
        self.target_chambers = target_chambers
        
        # Precompute heuristics
        self.distances_to_heart = precompute_distances(self.cardio_env.graph, target_chambers)
        
        # Mission state
        self.reset()

    def reset(self):
        # Start at SVC (Superior Vena Cava)
        self.pos = self.cardio_env.graph.nodes["SVC"]["pos"].copy()
        self.velocity = np.zeros(3)
        self.energy = 1000.0
        self.steps = 0
        
        # Place biomarker in the first target chamber (RA_center)
        target_pos = self.cardio_env.graph.nodes[self.target_chambers[0]]["pos"]
        self.biomarker = Biomarker(target_pos, self.target_chambers[0])
        
        return self._get_state()

    def _get_state(self):
        min_dist = float('inf')
        nearest_node = None
        for nid, node_data in self.cardio_env.graph.nodes.items():
            npos = node_data["pos"]
            d = np.linalg.norm(self.pos - npos)
            if d < min_dist:
                min_dist = d
                nearest_node = nid
        
        d_heart = self.distances_to_heart.get(nearest_node, 100.0)
        
        f_vec = self.cardio_env.flow_field.get_flow_at_point(self.pos)
        v_norm = np.linalg.norm(self.velocity)
        f_norm = np.linalg.norm(f_vec)
        
        cos_theta = 1.0
        if v_norm > 1e-6 and f_norm > 1e-6:
            cos_theta = np.dot(self.velocity, f_vec) / (v_norm * f_norm)
        
        v_flow = f_norm
        energy_disc = int(self.energy / 100)
        
        n_type = get_node_type(self.cardio_env.graph, nearest_node)
        type_map = {"vessel": 0, "bifurcation": 1, "chamber": 2}
        
        return (
            int(d_heart / 10),
            round(cos_theta, 1),
            round(v_flow, 1),
            energy_disc,
            type_map[n_type]
        )

    def step(self, action):
        force, alpha = self.physics.calculate_force(action, self.pos, self.velocity, self.cardio_env.flow_field)
        self.pos, self.velocity = self.physics.update_motion(self.pos, self.velocity, force)
        
        energy_cost = 0.1 + alpha * 0.5
        self.energy -= energy_cost
        self.steps += 1
        
        new_state = self._get_state()
        reward, done = self._calculate_reward(alpha)
        
        if self.steps > 1000: done = True
            
        return new_state, reward, done

    def _calculate_reward(self, alpha):
        reward = 0
        done = False
        nearest_node = self._get_nearest_node()
        d_curr = self.distances_to_heart.get(nearest_node, 100.0)
        
        if hasattr(self, 'prev_d'):
            if d_curr < self.prev_d: reward += 5
            elif d_curr > self.prev_d: reward -= 2
        self.prev_d = d_curr
        
        node_type = get_node_type(self.cardio_env.graph, nearest_node)
        if node_type == "chamber" and nearest_node in self.target_chambers:
            reward += 20
            if self.biomarker.check_disintegration(self.pos):
                reward += 100
                print(f">>> MISSION ACCOMPLISHED: BIOMARKER DISINTEGRATED IN {nearest_node} <<<")
                done = True
        
        if alpha > 1.0: reward -= 1
        if self.energy <= 0:
            reward -= 100
            done = True
            
        return reward, done

    def _get_nearest_node(self):
        min_dist = float('inf')
        nearest_node = None
        for nid, node_data in self.cardio_env.graph.nodes.items():
            npos = node_data["pos"]
            d = np.linalg.norm(self.pos - npos)
            if d < min_dist:
                min_dist = d
                nearest_node = nid
        return nearest_node
