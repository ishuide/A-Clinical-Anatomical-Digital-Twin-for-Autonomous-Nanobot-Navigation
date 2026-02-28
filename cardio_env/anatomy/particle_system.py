import numpy as np
import random

class BloodParticle:
    def __init__(self, position, radius=2.0):
        self.pos = np.array(position, dtype=float)
        self.vel = np.zeros(3)
        self.radius = radius
        self.life = random.uniform(5.0, 15.0) # Life in seconds
        self.age = 0.0

    def update(self, flow_vector, dt):
        self.vel = flow_vector
        self.pos += self.vel * dt
        self.age += dt

class ParticleSystem:
    def __init__(self, flow_field, num_particles=50):
        self.flow_field = flow_field
        self.num_particles = num_particles
        self.particles = []
        self._spawn_initial()

    def _get_random_spawn_pos(self):
        # Spawn near nodes in the vascular graph
        node_ids = list(self.flow_field.graph.nodes.keys())
        # Prioritize inflow nodes or just random nodes for simplicity
        source_nodes = [nid for nid in node_ids if "center" not in nid.lower()]
        target_id = random.choice(source_nodes if source_nodes else node_ids)
        base_pos = self.flow_field.graph.nodes[target_id]["pos"]
        return base_pos + np.random.uniform(-5, 5, 3)

    def _spawn_initial(self):
        for _ in range(self.num_particles):
            self.particles.append(BloodParticle(self._get_random_spawn_pos()))

    def step(self, dt=0.1):
        for p in self.particles:
            flow = self.flow_field.get_flow_at_point(p.pos)
            p.update(flow, dt)
            
            # Reset if dead or out of bounds (simple heuristic)
            if p.age > p.life or np.linalg.norm(flow) < 1e-6:
                p.pos = self._get_random_spawn_pos()
                p.age = 0
                p.life = random.uniform(5.0, 15.0)

    def get_positions(self):
        return [p.pos.tolist() for p in self.particles]
