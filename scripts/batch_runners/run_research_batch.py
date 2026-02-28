import numpy as np
import pandas as pd
import os
import time
from integrated_sim import IntegratedSimulation

def run_research_batch(num_sims=100):
    print(f"Starting Research Batch: {num_sims} simulations")
    sim = IntegratedSimulation()
    results = []
    
    # Vary Gradient Strength from 10 to 100
    strengths = np.linspace(10, 100, num_sims)
    
    for i, strength in enumerate(strengths):
        sim.reset()
        sim.engine_force_mag = strength
        
        # Run until completion or timeout (max 1000 steps)
        steps = 0
        while not sim.is_distorted and steps < 1000:
            sim.step()
            steps += 1
        
        m = sim.metrics
        outcome = sim.state
        
        # Calculate Path Efficiency
        path_eff = (m["initial_distance"] / m["total_path_length"]) * 100 if m["total_path_length"] > 0 else 0
        
        results.append({
            "sim_id": i,
            "grad_strength": strength,
            "outcome": outcome,
            "arrival_time": m["arrival_time"],
            "energy_consumed": m["energy_consumed"],
            "path_efficiency": path_eff,
            "total_steps": steps
        })
        
        if (i+1) % 10 == 0:
            print(f"Completed {i+1}/{num_sims} simulations...")

    df = pd.DataFrame(results)
    output_path = "research_data_batch_100.csv"
    df.to_csv(output_path, index=False)
    print(f"Batch results saved to {output_path}")
    return output_path

if __name__ == "__main__":
    run_research_batch(100)
