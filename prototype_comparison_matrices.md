# Prototype Comparison Matrices: Cardio-Env

This document provides detailed comparison matrices for physical prototype materials and software stack components for the Cardio-Env Digital Twin project.

---

## 1. Materials Comparison Matrix

### 1.1 Vessel Phantoms & Cardiac Tissue Proxies

**Scoring Weights:** 
- Cost & Availability (Weight: 1)
- Fabrication Complexity (Weight: 2)
- Optical Clarity (Weight: 1)
- Hemodynamic Realism (Weight: 3)
- Biocompatibility (Weight: 1)
- Durability (Weight: 2)
- Integration with Imaging (US/laser) (Weight: 2)

*(Base scores 1-5, higher is better)*

| Material Candidate | Cost (x1) | Fab. (x2) | Clarity (x1) | Hemodyn. (x3) | Biocomp. (x1) | Durab. (x2) | Imaging (x2) | Weighted Score | Rec. | Notes |
|--------------------|-----------|-----------|--------------|---------------|---------------|-------------|--------------|----------------|------|-------|
| **PDMS (Sylgard 184)** | 4 | 4 | 5 | 3 | 5 | 5 | 4 | **49** | ✅ | Gold standard for microfluidics; excellent clarity but stiffer than human tissue. |
| **Ecoflex 00-10/00-30**| 4 | 4 | 3 | 5 | 4 | 4 | 3 | **48** | — | Exceptional compliance matching cardiac tissue; lower optical clarity than PDMS. |
| **Silicone (Dragon Skin, etc.)** | 3 | 3 | 2 | 5 | 4 | 5 | 3 | **46** | — | Highly tunable Shore hardness; robust, but optical clarity is limited. |
| **PVA Hydrogel** | 5 | 2 | 4 | 4 | 5 | 2 | 4 | **42** | — | Needs freeze-thaw cycles; tissue-like feel but degrades and tears easily. |
| **Agar-Gelatin** | 5 | 5 | 2 | 4 | 4 | 1 | 3 | **41** | — | Very cheap and easy; degrades quickly, opaque, poor for optical flow tracking. |
| **Gelatin-based (10-15%)**| 5 | 4 | 3 | 4 | 5 | 2 | 4 | **45** | — | Better transparency than agar; easily tunable acoustic properties for ultrasound. |
| **Polyurethane** | 3 | 3 | 3 | 3 | 3 | 5 | 3 | **40** | — | Highly durable; toxic precursors, moderate compliance. |

### 1.2 Nanobot Proxies

**Scoring Weights:** 
- Actuation Response (Weight: 3)
- Scale Realism (Weight: 2)
- Imaging Contrast (Weight: 2)
- Stability in Fluid (Weight: 1)

| Material Candidate | Actuation (x3) | Scale (x2) | Imaging (x2) | Stability (x1) | Weighted Score | Rec. | Notes |
|--------------------|----------------|------------|--------------|----------------|----------------|------|-------|
| **Fe₃O₄ Ferrofluid** | 4 | 5 | 3 | 3 | **31** | ✅ | True nano-scale; can agglomerate in complex flows. |
| **NdFeB-silicone caps**| 5 | 2 | 4 | 4 | **31** | — | Extremely strong magnetic response, but hard to scale down to nano-sizes. |
| **Janus SiO₂/Pt** | 3 | 4 | 4 | 3 | **28** | — | Ideal for catalytic self-propulsion (chemical actuation). |
| **Polystyrene Spheres**| 1 | 5 | 5 | 5 | **28** | — | Great for passive PIV tracking, but zero magnetic actuation. |

---

## 2. Software Comparison Matrix

This section deeply compares software components across the Cardio-Env stack.

```mermaid
graph TD
    A[Define Environment] --> B(Gymnasium / PettingZoo)
    B --> C{Flow Fidelity?}
    C -->|High| D[SimVascular/COMSOL]
    C -->|Fast| E[Womersley Analytical]
    D --> F[Geometry: Blender/Trimesh]
    E --> F
    F --> G[Training: RLlib]
    G --> H[Tracking: W&B]
    H --> I[Vis: PyVista/Trame]
```

### 2.1 Reinforcement Learning Frameworks

**Scoring Weights:** API Maturity (2), Algorithms (2), Multi-Agent (3), Custom Env (2), GPU Scaling (3), Docs & Comm (1)

| Framework | License | API (x2) | Algo (x2) | MARL (x3) | Env (x2) | GPU (x3) | Docs (x1) | Weighted Score | Rec. |
|-----------|---------|----------|-----------|-----------|----------|----------|-----------|----------------|------|
| **RLlib** | Apache 2.0 | 4 | 5 | 5 | 4 | 5 | 4 | **60** | ✅ |
| **CleanRL** | MIT | 5 | 4 | 3 | 5 | 4 | 4 | **53** | — |
| **Tianshou** | MIT | 4 | 5 | 4 | 4 | 4 | 3 | **53** | — |
| **TorchRL** | MIT | 3 | 4 | 4 | 4 | 5 | 3 | **52** | — |
| **Stable-Baselines3** | MIT | 5 | 4 | 2 | 5 | 3 | 5 | **48** | — |

*gymnasium ≥0.29 is the required API standard for all above frameworks — not compared as an algorithm library.*

**Justification:** Cardio-Env ultimately requires multi-agent swarms (nanobots) scaling across complex CFD spaces. RLlib's distributed nature and native multi-agent support make it the best long-term choice, despite a steeper learning curve than SB3.  
**Migration Notes:** Current Gym-style envs will need wrapping into RLlib's `MultiAgentEnv`.

### 2.2 CFD & Flow Engines

**Scoring Weights:** RL Loop Compatibility (3), Fidelity (2), Real-Time (3), Py Integration (2), Cardiac Specific (1), Cost/Lic (1), Learning Curve (1)

| Engine | RL Loop Compat (x3) | Fidelity (x2) | Real-Time (x3) | Py Integ (x2) | Cardiac (x1) | Cost (x1) | Curve (x1) | Weighted Score | Rec. |
|--------|---------------------|---------------|----------------|---------------|--------------|-----------|------------|----------------|------|
| **Womersley (Current)**| 5 | 2 | 5 | 5 | 3 | 5 | 5 | **57** | ✅ |
| **FEniCS / dolfinx** | 4 | 4 | 2 | 5 | 3 | 5 | 3 | **47** | — |
| **SimVascular** | 2 | 5 | 1 | 4 | 5 | 5 | 2 | **39** | — |
| **OpenFOAM (pimple)**| 2 | 5 | 1 | 3 | 4 | 5 | 1 | **35** | — |
| **COMSOL** | 1 | 5 | 1 | 4 | 4 | 1 | 3 | **32** | — |
| **Ansys Fluent** | 1 | 5 | 1 | 3 | 4 | 1 | 3 | **30** | — |

**Justification:** Keep the current Womersley analytical pseudo-CFD for the *training loop* to maintain the speed required for RL. Run high-fidelity validations offline using SimVascular or FEniCS.
**Migration Notes:** We can retain the current Womersley Python implementation, but need to bridge SimVascular via file I/O or an API layer for offline evaluation.

### 2.3 3D Geometry & Meshing

**Scoring Weights:** Export Formats (Weight: 1 - just required list, doesn't multiply but represented), Spline/Bézier (2), Collision (3), Mesh Repair (1), Rendering (1), RL Integ (3)

| Tool | Export formats | Spline (x2) | Collision (x3) | Repair (x1) | Render (x1) | RL Integ (x3) | Weighted Score | Rec. |
|------|----------------|-------------|----------------|-------------|-------------|---------------|----------------|------|
| **Blender Py API**| OBJ, STL, GLTF | 5 | 4 | 4 | 5 | 2 | **37** | — |
| **Trimesh** | OBJ, STL, PLY | 2 | 5 | 4 | 3 | 5 | **41** | ✅ |
| **PyVista** | VTK, STL, PLY | 3 | 3 | 3 | 5 | 4 | **35** | — |
| **Open3D** | OBJ, STL, PLY | 2 | 4 | 4 | 4 | 4 | **36** | — |
| **meshio** | VTK, STL, OBJ | 1 | 2 | 5 | 1 | 3 | **23** | — |
| **CGAL** | STL, OFF, OBJ | 3 | 5 | 5 | 1 | 2 | **33** | — |

**Justification:** Trimesh is perfectly suited for fast, headless collision detection inside the RL environment step loop.
**Migration Notes:** Shift procedural geometry generation out of the Blender GUI and strictly into Trimesh/headless scripts for better RL training performance.

### 2.4 Visualization

**Scoring Weights:** Real-Time (3), Web Deploy (2), Sci Accuracy (3), Animation (1), Ease of Use (1)

| Tool | Real-Time (x3) | Web Deploy (x2) | Accuracy (x3) | Anim (x1) | Ease (x1) | Weighted Score | Rec. |
|------|----------------|-----------------|---------------|-----------|-----------|----------------|------|
| **PyVista/Trame** | 4 | 4 | 5 | 3 | 4 | **42** | ✅ |
| **VTK** | 5 | 2 | 5 | 3 | 2 | **39** | — |
| **Unity** | 5 | 4 | 2 | 5 | 2 | **36** | — |
| **Plotly/Dash** | 3 | 5 | 3 | 2 | 5 | **35** | — |
| **ParaView** | 3 | 2 | 5 | 4 | 2 | **34** | — |
| **Blender** | 2 | 1 | 3 | 5 | 3 | **25** | — |

**Justification:** PyVista handles VTK data flawlessly (ideal for CFD output). Trame allows taking these scenes and deploying them via web.
**Migration Notes:** The current Streamlit dashboard codebase will need a complete rewrite to Trame for interactive, high-performance 3D scientific visualizations.

### 2.5 Experiment Tracking

**Scoring Weights:** Hyperparam Sweep (2), Artifacts (3), Collab (1), Cost/Lic (1), RL Integr (2)

| Tool | Hyperparam (x2) | Artifacts (x3) | Collab (x1) | Cost (x1) | RL Integ (x2) | Weighted Score | Rec. |
|------|-----------------|----------------|-------------|-----------|---------------|----------------|------|
| **W&B** | 5 | 5 | 5 | 3 | 5 | **43** | ✅ |
| **Neptune** | 4 | 4 | 4 | 3 | 4 | **35** | — |
| **Comet** | 4 | 4 | 4 | 3 | 4 | **35** | — |
| **MLflow** | 3 | 4 | 3 | 5 | 3 | **32** | — |
| **TensorBoard**| 1 | 2 | 2 | 5 | 5 | **25** | — |

**Justification:** W&B is the industry standard for RL, and its artifact versioning tracks models alongside their procedural geometry seeds.
**Migration Notes:** Existing TensorBoard hooks in the codebase need to be fully replaced with W&B loggers.

### 2.6 Multi-Agent & Swarm Frameworks

**Scoring Weights:** Gym Compat (3), Scalability (3), Coop. Reward (2), Docs (1)

| Tool | Gym Compat (x3) | Scalability (x3) | Coop (x2) | Docs (x1) | Weighted Score | Rec. |
|------|-----------------|------------------|-----------|-----------|----------------|------|
| **PettingZoo** | 5 | 4 | 4 | 5 | **40** | ✅ |
| **VMAS** | 4 | 5 | 5 | 3 | **40** | — |
| **MARLlib** | 4 | 4 | 4 | 3 | **35** | — |
| **MADDPG (custom)**| 2 | 2 | 5 | 1 | **23** | — |

**Justification:** PettingZoo is the de-facto standard for Multi-Agent RL environments and is natively supported by RLlib.
**Migration Notes:** Convert existing single-agent Gym classes into AEC or Parallel API environments provided by PettingZoo.

---
## Summary of Stack Architecture Recommendations
- **RL Backend:** RLlib
- **MARL Env API:** PettingZoo
- **Flow Engine:** Womersley (Train/Online) + SimVascular (Eval/Offline)
- **Geometry/Collision:** Trimesh (Headless Collision)
- **Visualization Dashboard:** PyVista + Trame
- **Tracking:** Weights & Biases
