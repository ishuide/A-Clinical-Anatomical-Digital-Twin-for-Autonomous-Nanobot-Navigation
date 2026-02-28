import sys, os
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from integrated_sim import IntegratedSimulation
import numpy as np

sim = IntegratedSimulation()
bio_pos = sim.env.biomarker.source_pos
print(f"Biomarker at: {bio_pos}, Start: {sim.nanobot_pos}, Dist: {np.linalg.norm(sim.nanobot_pos - bio_pos):.1f}")
print()

diffuse_started = False
mission_done = False
for i in range(100):
    r = sim.step()
    dist = np.linalg.norm(np.array(r['pos']) - bio_pos)
    peak = sim.env.biomarker.peak_concentration
    show = (i % 10 == 0)
    if r['action'] == 'Diffusing Biomarker' and not diffuse_started:
        diffuse_started = True
        show = True
        print(">>> DIFFUSION STARTED <<<")
    if r['action'] == 'Mission Complete' and not mission_done:
        mission_done = True
        show = True
        print(">>> MISSION COMPLETE <<<")
    if show:
        print(f"step={i:3d} t={r['time']:5.1f}  pos=[{r['pos'][0]:7.2f},{r['pos'][1]:7.2f},{r['pos'][2]:7.2f}]  "
              f"dist={dist:6.2f}  E={r['energy']:7.1f}  conc={r['concentration']:7.3f}  peak={peak:5.1f}  {r['action']}")

print(f"\nFinal: dist={np.linalg.norm(sim.nanobot_pos - bio_pos):.2f}  E={sim.nanobot_energy:.1f}  peak={sim.env.biomarker.peak_concentration:.1f}")
