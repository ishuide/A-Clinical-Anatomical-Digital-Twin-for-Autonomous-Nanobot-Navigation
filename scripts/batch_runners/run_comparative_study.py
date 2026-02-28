import numpy as np
import pandas as pd
import os
from integrated_sim import IntegratedSimulation

def run_comparative_study(iterations=20):
    print("Starting Comparative Study: LV vs. Coronary Arteries (LCA/RCA)")
    sim = IntegratedSimulation()
    
    # Target configurations
    targets = {
        "Left_Ventricle": [70, 20, 0],
        "Left_Coronary": [75, 10, -5], # LAD Distal
        "Right_Coronary": [15, 20, -2] # RCA Distal
    }
    
    study_results = []
    
    for target_name, pos in targets.items():
        print(f"Testing Target: {target_name}")
        for i in range(iterations):
            sim.reset()
            # Force target placement
            sim.env.biomarker.source_pos = np.array(pos)
            sim.engine_force_mag = 40.0 # Standard strength
            
            steps = 0
            while not sim.is_distorted and steps < 1000:
                sim.step()
                steps += 1
            
            m = sim.metrics
            path_eff = (m["initial_distance"] / m["total_path_length"]) * 100 if m["total_path_length"] > 0 else 0
            
            study_results.append({
                "target": target_name,
                "iteration": i,
                "outcome": sim.state,
                "path_efficiency": path_eff,
                "arrival_time": m["arrival_time"]
            })

    df = pd.DataFrame(study_results)
    output_path = "comparative_study_results.csv"
    df.to_csv(output_path, index=False)
    
    # Print Summary
    summary = df.groupby("target")["path_efficiency"].mean()
    print("\n--- Path Efficiency Summary ---")
    print(summary)
    print(f"\nComparative results saved to {output_path}")

if __name__ == "__main__":
    run_comparative_study(20)
