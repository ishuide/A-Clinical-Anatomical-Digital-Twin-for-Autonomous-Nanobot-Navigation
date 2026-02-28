import numpy as np

def generate_tube_mesh(path, radius, sides=12, taper_start=0.7, taper_end=0.7):
    """
    Generates vertices and faces for a tube along a given 3D path.
    taper_start/end: Scale factor for the first and last rings.
    """
    if len(path) < 2:
        return np.array([]), np.array([])
    
    vertices = []
    faces = []
    
    # Generate cross-sections along the path
    for i in range(len(path)):
        p = path[i]
        
        # Determine orientation (tangent)
        if i < len(path) - 1:
            tangent = path[i+1] - p
        else:
            tangent = p - path[i-1]
        
        length = np.linalg.norm(tangent)
        if length == 0:
            continue
        tangent /= length
        
        # Determine local radius with taper
        current_radius = radius
        if i == 0:
            current_radius *= taper_start
        elif i == len(path) - 1:
            current_radius *= taper_end
        elif i == 1:
            current_radius *= 0.85 # Slight transition
        elif i == len(path) - 2:
            current_radius *= 0.85
            
        # Orthogonal basis
        not_v = np.array([1, 0, 0]) if abs(tangent[0]) < 0.9 else np.array([0, 1, 0])
        v1 = np.cross(tangent, not_v)
        v1 /= np.linalg.norm(v1)
        v2 = np.cross(tangent, v1)
        
        # Ring of vertices
        for j in range(sides):
            angle = 2 * np.pi * j / sides
            offset = current_radius * (np.cos(angle) * v1 + np.sin(angle) * v2)
            vertices.append(p + offset)
            
        # Connect to previous ring
        if i > 0:
            base_prev = (i - 1) * sides
            base_curr = i * sides
            for j in range(sides):
                next_j = (j + 1) % sides
                # Quad between rings
                v0 = base_prev + j
                v1 = base_prev + next_j
                v2 = base_curr + next_j
                v3 = base_curr + j
                
                faces.append([v0 + 1, v1 + 1, v2 + 1])
                faces.append([v0 + 1, v2 + 1, v3 + 1])
                
    return np.array(vertices), np.array(faces)

def interpolate_spline(points, num_segments=10):
    """
    Simple Quadratic Bezier interpolation if 3 points, or linear if 2.
    For more realism, this could be Catmull-Rom.
    """
    if len(points) == 2:
        return [points[0] + (points[1] - points[0]) * t for t in np.linspace(0, 1, num_segments)]
    
    if len(points) == 3:
        p0, p1, p2 = points
        path = []
        for t in np.linspace(0, 1, num_segments):
            # Quadratic Bezier
            p = (1-t)**2 * p0 + 2*(1-t)*t * p1 + t**2 * p2
            path.append(p)
        return path
    
    # Fallback/Linear chain for many points
    path = []
    for i in range(len(points) - 1):
        segment = [points[i] + (points[i+1] - points[i]) * t for t in np.linspace(0, 1, num_segments // (len(points)-1))]
        path.extend(segment[:-1])
    path.append(points[-1])
    return path

def combine_meshes(mesh_list):
    """
    Combines multiple (vertices, faces) meshes into one.
    """
    total_vertices = []
    total_faces = []
    offset = 0
    
    for v, f in mesh_list:
        total_vertices.extend(v)
        total_faces.extend(f + offset)
        offset += len(v)
        
    return np.array(total_vertices), np.array(total_faces)
