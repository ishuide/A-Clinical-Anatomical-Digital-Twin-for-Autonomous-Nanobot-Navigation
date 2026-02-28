import numpy as np

class Biomarker:
    def __init__(self, position, chamber_id, radius=5.0):
        self.position = np.array(position)
        self.chamber_id = chamber_id
        self.radius = radius
        self.disintegrated = False
        
    def get_gradient(self, pos):
        """
        Calculates a gradient vector pointing towards the biomarker.
        Intensity increases as distance decreases.
        """
        if self.disintegrated:
            return np.zeros(3)
            
        vector = self.position - np.array(pos)
        dist = np.linalg.norm(vector)
        
        if dist < 0.1:
            return np.zeros(3)
            
        # Linear gradient for sensing
        return (vector / dist) * (1.0 / (dist + 1.0))

    def check_disintegration(self, pos):
        if self.disintegrated:
            return False
            
        dist = np.linalg.norm(self.position - np.array(pos))
        if dist <= self.radius:
            self.disintegrated = True
            return True
        return False
