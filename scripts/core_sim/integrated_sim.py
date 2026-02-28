import numpy as np
import sys
import os
import time as _time
import json

# Add relevant paths
curr_dir = os.path.dirname(os.path.abspath(__file__))
ant1_dir = os.path.abspath(curr_dir)
ant2_dir = os.path.join(ant1_dir, "ant2")

for path in [ant1_dir, ant2_dir]:
    if path not in sys.path:
        sys.path.insert(0, path)

from cardio_env.env_interface import CardioEnv
from ant2.physics_engine import PhysicsEngine
from cardio_env.anatomy.clinical_ref import WiggersGenerator
from cardio_env.anatomy.particle_system import ParticleSystem

class IntegratedSimulation:
    def __init__(self):
        self.env = CardioEnv()
        self.physics = PhysicsEngine(dt=0.1)
        self.live_state_path = os.path.join(ant1_dir, "live_state.json")
        self.drag_coeff = 1.0
        self.engine_force_mag = 40.0 # Increased for responsiveness
        self.wiggers = WiggersGenerator()
        self.pulse = 0
        self.particles = ParticleSystem(self.env.flow_field, num_particles=40)
        self.reset()

    def reset(self):
        # 1. Nanobot State (Random start in blood pool)
        self.nanobot_pos = np.array([
            np.random.uniform(20, 80),
            np.random.uniform(20, 80),
            np.random.uniform(0, 20)
        ])
        self.nanobot_vel = np.zeros(3)
        self.nanobot_energy = 1000.0
        self.state = "INIT"
        self.is_distorted = False
        self.history = []
        
        # Research Metrics
        self.metrics = {
            "total_path_length": 0.0,
            "initial_distance": 0.0,
            "arrival_time": None,
            "energy_consumed": 0.0,
            "start_time_seconds": _time.time()
        }
            
        self.env.sim_time = 0
        self.pulse = 0
        
        # 2. RANDOM SURFACE Biomarker Placement
        chambers = ["RA", "RV", "LA", "LV"]
        choice = np.random.choice(chambers)
        chamber_data = {
            "RA": {"pos": [20, 50, 0],   "radius": 12},
            "RV": {"pos": [25, 20, 5],   "radius": 14},
            "LA": {"pos": [60, 50, -5],  "radius": 12},
            "LV": {"pos": [70, 20, 0],   "radius": 16},
        }
        data = chamber_data[choice]
        center = np.array(data["pos"])
        radius = data["radius"]
        
        # Polar placement
        phi = np.random.uniform(0, 2 * np.pi)
        theta = np.random.uniform(0, np.pi)
        surface_vec = np.array([
            np.sin(theta) * np.cos(phi),
            np.sin(theta) * np.sin(phi),
            np.cos(theta)
        ])
        
        self.env.biomarker.source_pos = center + surface_vec * radius
        self.env.biomarker.peak_concentration = 100.0
        
        self.metrics["initial_distance"] = float(np.linalg.norm(self.nanobot_pos - self.env.biomarker.source_pos))
        
        self._write_live_state("Reset")

    def _write_live_state(self, action_desc):
        peak = self.env.biomarker.peak_concentration
        conc = self.env.biomarker.get_concentration(self.nanobot_pos)
        
        state = {
            "pos": self.nanobot_pos.tolist(),
            "energy": round(max(0, self.nanobot_energy), 2),
            "concentration": round(conc, 4),
            "state": self.state,
            "distorted": self.is_distorted,
            "metrics": self.metrics,
            "biomarker_pos": self.env.biomarker.source_pos.tolist(),
            "peak_concentration": round(peak, 2),
            "action": action_desc,
            "time": round(self.env.sim_time, 2),
            "pulse": self.pulse,
            "wiggers": self.wiggers.get_clinical_data(self.env.sim_time),
            "particles": self.particles.get_positions(),
            "timestamp": _time.time(),
        }
        try:
            tmp = self.live_state_path + ".tmp"
            with open(tmp, 'w') as f:
                json.dump(state, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.live_state_path)   # atomic on Windows & Linux
        except Exception:
            pass

    def step(self, autopilot=True):
        self.env.step(dt=0.1)
        self.particles.step(dt=0.1)
        self.pulse += 1

        if self.is_distorted:
            self._write_live_state(self.state)
            return self.state

        # Sense
        sensor_data = self.env.get_sensor_data(self.nanobot_pos)
        grad = np.array(sensor_data["biomarker_gradient"])
        conc = sensor_data["biomarker_concentration"]
        peak = self.env.biomarker.peak_concentration
        
        # Decisions
        force_dir = np.zeros(3)
        bot_action = "Searching..."
        
        if autopilot:
            if self.state == "DIFFUSING":
                # Stay at target while diffusing
                force_dir = np.zeros(3)
                bot_action = "Diffusing Biomarker"
            else:
                grad_norm = np.linalg.norm(grad)
                if conc > 0.0001 and grad_norm > 1e-8: # Lower threshold to increase sensitivity
                    force_dir = grad / grad_norm
                    bot_action = "Navigating Gradient"
                    self.state = "NAVIGATING"
                else:
                    # Biased Wander (Towards heart center if lost)
                    center = np.array([45, 35, 0])
                    to_center = (center - self.nanobot_pos)
                    to_center /= (np.linalg.norm(to_center) + 1e-9)
                    
                    random_vec = np.random.uniform(-1, 1, 3)
                    random_vec /= (np.linalg.norm(random_vec) + 1e-9)
                    
                    # 30% center bias, 70% random exploration
                    force_dir = 0.3 * to_center + 0.7 * random_vec
                    force_dir /= (np.linalg.norm(force_dir) + 1e-9)
                    
                    bot_action = "Searching..."
                    if self.state == "INIT":
                         self.state = "NAVIGATING"
                
                if conc > 0.01:
                    self.state = "GRADIENT_LOCKED"
                    bot_action = "Gradient Locked"

            # Physics
            f_flow = np.array(sensor_data["flow_vector"])
            f_engine = force_dir * self.engine_force_mag
            f_drag = -self.drag_coeff * self.nanobot_vel

            total_force = f_flow + f_engine + f_drag
            
            old_pos = self.nanobot_pos.copy()
            self.nanobot_pos, self.nanobot_vel = self.physics.update_motion(
                self.nanobot_pos, self.nanobot_vel, total_force
            )
            
            # Metrics: Path length
            dist_step = np.linalg.norm(self.nanobot_pos - old_pos)
            self.metrics["total_path_length"] += float(dist_step)

            # Energy
            consumption = 0.05 + np.linalg.norm(f_engine) * 0.01
            self.nanobot_energy -= consumption
            self.metrics["energy_consumed"] += consumption
            
            if self.nanobot_energy <= 0:
                self.nanobot_energy = 0
                self.is_distorted = True
                self.state = "FAILED"
                bot_action = "Self Distortion (No Energy)"

        # Interaction
        dist_to_bio = np.linalg.norm(self.nanobot_pos - self.env.biomarker.source_pos)
        
        if not self.is_distorted:
            if dist_to_bio < 12.0 and peak > 0.5:
                if self.state != "DIFFUSING":
                    self.state = "DIFFUSING"
                    if self.metrics["arrival_time"] is None:
                        bot_action = "Arrived at Target"
                        self.metrics["arrival_time"] = round(self.env.sim_time, 2)
                
                diffused = self.env.biomarker.diffuse(self.nanobot_pos, amount=8.0)
                if diffused:
                    bot_action = "Diffusing Biomarker"
            
            if self.state == "INIT" and conc > 0:
                 self.state = "NAVIGATING"

        if peak <= 0.5:
            self.state = "COMPLETED"
            self.is_distorted = True
            bot_action = "Mission Completed"

        # Record
        record = {
            "pos": self.nanobot_pos.tolist(),
            "vel": self.nanobot_vel.tolist(),
            "energy": max(0, self.nanobot_energy),
            "concentration": conc,
            "action": bot_action,
            "state": self.state,
            "time": round(self.env.sim_time, 2),
            "distorted": self.is_distorted,
            "wiggers": self.wiggers.get_clinical_data(self.env.sim_time),
            "metrics": self.metrics
        }
        self.history.append(record)
            
        self._write_live_state(bot_action)
        return bot_action

if __name__ == "__main__":
    sim = IntegratedSimulation()
    for _ in range(50):
        sim.step()
    print("Sim tick test complete.")
