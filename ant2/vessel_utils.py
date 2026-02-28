import numpy as np
import networkx as nx
import sys
import os

# Ensure the search paths are available within this module too if imported independently
# But ideally, the entry point script sets them up.
# To be safe, we'll try to import without relative dots.

try:
    from vessel_graph import VascularGraph
except ImportError:
    # Fallback for different execution contexts
    from anatomy.vessel_graph import VascularGraph

def precompute_distances(graph: VascularGraph, target_node_ids):
    g = nx.Graph()
    for nid, node_data in graph.nodes.items():
        g.add_node(nid, pos=node_data["pos"])
    for edge in graph.edges:
        g.add_edge(edge.start_node_id, edge.end_node_id, weight=edge.length)
        
    distances = {}
    for node in g.nodes:
        min_dist = float('inf')
        for target in target_node_ids:
            try:
                d = nx.shortest_path_length(g, source=node, target=target, weight='weight')
                min_dist = min(min_dist, d)
            except nx.NetworkXNoPath:
                pass
        distances[node] = min_dist
    return distances

def get_node_type(graph: VascularGraph, node_id):
    degree = 0
    for edge in graph.edges:
        if edge.start_node_id == node_id or edge.end_node_id == node_id:
            degree += 1
            
    if "ventricle" in node_id or "atrium" in node_id or "chamber" in node_id:
        return "chamber"
    if degree > 2:
        return "bifurcation"
    return "vessel"
