import numpy as np

class BiomarkerField:
    def __init__(self, source_pos, peak_concentration=100.0, decay_rate=0.05):
        """
        C(x,y,z) = C_peak * exp(-decay * dist)
        """
        self.source_pos = np.array(source_pos)
        self.peak_concentration = peak_concentration
        self.decay_rate = decay_rate

    def get_concentration(self, point):
        point = np.array(point)
        dist = np.linalg.norm(point - self.source_pos)
        return self.peak_concentration * np.exp(-self.decay_rate * dist)

    def get_gradient(self, point):
        """
        Calculates the gradient vector grad(C).
        grad(C) points TOWARDS the source.
        """
        point = np.array(point)
        dist = np.linalg.norm(point - self.source_pos)
        if dist == 0:
            return np.zeros(3)
        
        # Direction towards source
        direction = (self.source_pos - point) / dist
        # Derivative of exp(-k*d) is -k*exp(-k*d)
        # Gradient magnitude: C_peak * k * exp(-k*d)
        magnitude = self.peak_concentration * self.decay_rate * np.exp(-self.decay_rate * dist)
        return magnitude * direction

    def get_field_data(self, point):
        return {
            "concentration": self.get_concentration(point),
            "gradient": self.get_gradient(point).tolist()
        }

    def diffuse(self, point, amount=10.0):
        """
        Reduces the peak concentration if the nanobot is close enough to the source.
        Simulates 'eating' or 'neutralizing' the biomarker.
        Diffusion strength scales with proximity.
        """
        dist = np.linalg.norm(np.array(point) - self.source_pos)
        if dist < 25.0:  # Interaction radius
            # Closer = faster diffusion
            efficiency = max(0.2, 1.0 - dist / 25.0)
            self.peak_concentration = max(0, self.peak_concentration - amount * efficiency)
            return True
        return False
