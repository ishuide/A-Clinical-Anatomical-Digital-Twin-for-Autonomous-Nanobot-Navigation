import numpy as np

class PhysicsEngine:
    def __init__(self, dt=0.1):
        self.dt = dt
        # Antigravity intensity mapping (alpha)
        self.action_alpha = {
            0: 0.0,   # align_with_flow: No antigravity biasing
            1: 0.5,   # slight_counter_flow
            2: 1.5,   # strong_counter_flow
            3: 0.8,   # lateral_adjust_left
            4: 0.8    # lateral_adjust_right
        }
        
    def calculate_force(self, action, pos, velocity, flow_field):
        """
        F_total = F_flow + F_antiG(a_t)
        """
        # 1. Flow Force
        f_flow = flow_field.get_flow_at_point(pos)
        
        # 2. Antigravity Force
        alpha = self.action_alpha.get(action, 0.0)
        u_desired = self._get_desired_vector(action, flow_field, pos, velocity)
        f_antiG = alpha * u_desired
        
        return f_flow + f_antiG, alpha

    def _get_desired_vector(self, action, flow_field, pos, velocity):
        """
        û_desired chosen by agent based on action.
        """
        f_flow = flow_field.get_flow_at_point(pos)
        flow_norm = np.linalg.norm(f_flow)
        
        if flow_norm < 1e-6:
            # Default to zero or some small jitter if no flow
            return np.zeros(3)
        
        flow_dir = f_flow / flow_norm
        
        if action == 0: # align_with_flow
            return flow_dir
        elif action == 1 or action == 2: # counter_flow
            return -flow_dir
        elif action == 3: # lateral_left
            # Cross product with an arbitrary "up" vector to find lateral
            up = np.array([0, 1, 0])
            left = np.cross(flow_dir, up)
            if np.linalg.norm(left) < 1e-6:
                up = np.array([1, 0, 0])
                left = np.cross(flow_dir, up)
            return left / np.linalg.norm(left)
        elif action == 4: # lateral_right
            up = np.array([0, 1, 0])
            right = -np.cross(flow_dir, up)
            if np.linalg.norm(right) < 1e-6:
                up = np.array([1, 0, 0])
                right = -np.cross(flow_dir, up)
            return right / np.linalg.norm(right)
            
        return np.zeros(3)

    def update_motion(self, pos, velocity, total_force):
        """
        v(t+1) = v(t) + F_total * dt
        x(t+1) = x(t) + v(t+1) * dt
        """
        new_velocity = velocity + total_force * self.dt
        new_pos = pos + new_velocity * self.dt
        return new_pos, new_velocity
