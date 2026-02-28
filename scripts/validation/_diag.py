import sys, os
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from integrated_sim import IntegratedSimulation
import numpy as np

sim = IntegratedSimulation()

# Print biomarker source position
bio_pos = sim.env.biomarker.source_pos
print(f"Biomarker source: {bio_pos}")
print(f"Nanobot start:    {sim.nanobot_pos}")
print(f"Initial distance: {np.linalg.norm(sim.nanobot_pos - bio_pos):.2f}")
print(f"Initial conc:     {sim.env.biomarker.get_concentration(sim.nanobot_pos):.4f}")
print(f"Diffuse radius:   dist < 10.0, conc > 5.0 threshold")
print(f"conc=5.0 at dist: {-np.log(5.0/100.0)/0.05:.1f}")
print()

for i in range(200):
    r = sim.step()
    dist = np.linalg.norm(np.array(r['pos']) - bio_pos)
    if i % 10 == 0 or r['action'] != 'Navigating Gradient' or dist < 15:
        print(f"step={i:3d} t={r['time']:5.1f}  pos=[{r['pos'][0]:7.2f},{r['pos'][1]:7.2f},{r['pos'][2]:7.2f}]  "
              f"dist={dist:6.2f}  E={r['energy']:7.1f}  conc={r['concentration']:7.3f}  peak={sim.env.biomarker.peak_concentration:.1f}  {r['action']}")

print(f"\nFinal distance: {np.linalg.norm(sim.nanobot_pos - bio_pos):.2f}")
print(f"Final energy:   {sim.nanobot_energy:.1f}")
print(f"Final peak:     {sim.env.biomarker.peak_concentration:.1f}")
