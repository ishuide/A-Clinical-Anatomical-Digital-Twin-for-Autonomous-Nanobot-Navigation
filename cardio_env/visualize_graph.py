import json
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
import os

def visualize_env(json_path="cardio_env/export/vascular_graph.json"):
    if not os.path.exists(json_path):
        print(f"Error: {json_path} not found. Run 'python -m cardio_env.env_interface' first.")
        return

    with open(json_path, 'r') as f:
        data = json.load(f)

    nodes = data['nodes']
    edges = data['edges']

    fig = plt.figure(figsize=(14, 11))
    ax = fig.add_subplot(111, projection='3d')

    # Color mapping for chambers/types
    colors = {
        "RA": "#ffcccc", # Light Red
        "RV": "#ff9999", # Red
        "LA": "#ccccff", # Light Blue
        "LV": "#9999ff", # Blue
        "Valve": "#444444", # Dark Grey
        "Vein": "#0000ff", # Pure Blue
        "Artery": "#ff0000", # Pure Red
        "Aorta": "#aa0000", # Deep Red
        "Vessel": "#aaaaaa" # Grey
    }

    # Draw nodes
    for nid, node in nodes.items():
        pos = node["pos"]
        cid = node["chamber_id"]
        color = colors.get(cid, "#aaaaaa")
        ax.scatter(pos[0], pos[1], pos[2], c=color, s=30, edgecolors='k', alpha=0.6)
        # ax.text(pos[0], pos[1], pos[2], nid, size=7)

    # Draw edges as curves
    for edge in edges:
        p1 = np.array(nodes[edge['start_node']]["pos"])
        p2 = np.array(nodes[edge['end_node']]["pos"])
        ctrls = [np.array(p) for p in edge.get('control_points', [])]
        
        all_pts = [p1] + ctrls + [p2]
        
        from cardio_env.geometry.tube_generator import interpolate_spline
        path = np.array(interpolate_spline(all_pts, num_segments=15))
        
        # Color based on edge type or chamber
        cid = edge['chamber_id']
        etype = edge['edge_type']
        color = colors.get(cid, colors.get(etype, "#aaaaaa"))
        
        linewidth = edge['radius'] / 2.0
        if edge.get('is_valve', False):
            linewidth *= 1.5
            color = "black" # Valves clearly marked

        ax.plot(path[:, 0], path[:, 1], path[:, 2], 
                color=color, linewidth=linewidth, alpha=0.7)

    # Highlight Biomarker Source (LV Center)
    if "LV_center" in nodes:
        lv_pos = nodes["LV_center"]["pos"]
        ax.scatter(lv_pos[0], lv_pos[1], lv_pos[2], c='green', s=200, marker='*', label="Biomarker Source")
        
    ax.set_xlabel('X (mm)')
    ax.set_ylabel('Y (mm)')
    ax.set_zlabel('Z (mm)')
    ax.set_title('Functional Cardiac Environment (RA, RV, LA, LV, Valves)')
    ax.legend()
    
    print("Showing 3D visualization. Close the window to continue.")
    plt.show()

if __name__ == "__main__":
    visualize_env()
