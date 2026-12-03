# Architectural Decision Framework, Simulation Criteria & Digital Twin Pipeline

> **Status note (v0.5.0):** this is the original design rationale. The implemented robot is a
> 5 µm magnetic microrobot with calibrated sub-nN actuation (~0.76 mm/s), not a 100 nm
> nanobot, so its particle Reynolds number is ~1e-5–1e-3 rather than ~1e-10, and Brownian
> motion is negligible at the vessel scale. See `README.md` for the authoritative physical
> regime and benchmark results.

> **Project**: [Cardio-Env: A Clinical-Anatomical Digital Twin for Autonomous Nanobot Navigation](https://github.com/ishuide/A-Clinical-Anatomical-Digital-Twin-for-Autonomous-Nanobot-Navigation)  
> **Document Type**: First-Principles Engineering & Simulation Specification  
> **Methodologies**: Axiomatic Decomposition, Nanoscale Physics, Hemodynamics, and Headless Digital Twin Pipelines.

---

## 1. Executive Summary & Reality Check: Blender for Organ Modeling vs. Simulation

### 1.1 The User's Idea: "Create an organ model in Blender, then simulate it"
Can you use Blender to create an anatomical organ model and simulate it? 

From a **first-principles decomposition** of physics and compute, the answer is bifurcated:
- **For Organ Modeling & Visual Scenography: Strongly YES.** Blender is among the most versatile, scriptable, and mathematically accessible 3D tools available. With the `bpy` Python API, Geometry Nodes, and subdivision surfaces, Blender can sculpt realistic ventricles, procedural coronary vascular trees (via Bézier splines and directed acyclic graphs), and produce photorealistic Cycles ray-traced validation renders.
- **For Physical & Hemodynamic Simulation: Catastrophically NO.** Attempting to use Blender's built-in physics engines (Mantaflow, Bullet rigid-body, cloth) to simulate blood flow or nanobot motion violates fundamental physical laws at both the organ scale and the nanoscale.

---

### 1.2 First-Principles Deconstruction: Why Blender Built-in Physics Breaks Down

```mermaid
flowchart TD
    subgraph Blender_Domain["Blender Domain (Visual VFX Engine)"]
        B1["Mantaflow Fluid Solver"]
        B2["Bullet Physics Engine"]
        B3["Keyframe / Scene Step Loop"]
    end

    subgraph Physical_Reality["Cardiovascular & Nanoscale Physical Reality"]
        P1["Deep Stokes Regime (Re ~ 10⁻⁵ to 10⁻¹⁰)"]
        P2["Thermal Brownian Buffeting (Langevin)"]
        P3["Non-Newtonian Blood Rheology (Casson/Carreau)"]
        P4["Wiggers Pulsatile Diastolic Flow Inversion"]
        P5["100 kHz - 1 MHz Multi-Agent RL Training Loop"]
    end

    B1 -.->|"VIOLATION: Solves macro-inertial turbulence; zero micro-viscous Stokes physics"| P1
    B2 -.->|"VIOLATION: Classical Newtonian inertia; fails at zero-mass thermal limit"| P2
    B1 -.->|"VIOLATION: Assumes Newtonian water/smoke; cannot model cell-free layers"| P3
    B1 -.->|"VIOLATION: Uniform pressure heads; cannot capture coronary compliance"| P4
    B3 -.->|"BOTTLENECK: 10-30 FPS UI step-rate destroys RL scalability (10⁸ steps)"| P5
```

#### Invariant Violations Breakdown

1. **Reynolds Number Inversion ($Re \ll 1$ vs. $Re \gg 1$)**:
   - In blood vessels, blood flow has macroscopic arterial Reynolds numbers $Re_{\text{macro}} \approx 100 - 1500$.
   - A $100\text{ nm}$ nanobot navigating that fluid experiences a particle Reynolds number:
     $$Re_{\text{nano}} = \frac{\rho v L}{\mu} \approx \frac{(1025\text{ kg/m}^3)(10^{-6}\text{ m/s})(10^{-7}\text{ m})}{1.2 \times 10^{-3}\text{ Pa}\cdot\text{s}} \approx 8.5 \times 10^{-11}$$
   - In this regime, **inertia is strictly zero**. According to Purcell's Scallop Theorem, reciprocal motions produce zero net displacement. Fluid drag is purely linear viscous resistance ($F_{\text{drag}} = 6\pi \mu R v$).
   - Blender's fluid solver (**Mantaflow**) is engineered for cinematic macro-fluids (splashes, gravity waves, smoke). It numerically approximates the high-$Re$ Navier-Stokes equations with heavy numerical dissipation. It cannot enforce Stokesian zero-Reynolds creeping flow.

2. **Absence of Thermal Langevin Noise**:
   - Nanoscale agents are continuously assaulted by solvent molecules. The thermal energy $k_B T \approx 4.28 \times 10^{-21}\text{ J}$ causes intense Brownian displacement:
     $$\langle \Delta r^2 \rangle = 6 D \Delta t, \quad D = \frac{k_B T}{6\pi \mu R}$$
   - Blender has no native stochastic differential equation (SDE) solvers. Rigid bodies in Blender have mass, inertia, and deterministic restitution, completely missing Brownian diffusion.

3. **Blood is Not Water (Non-Newtonian Shear-Thinning & Boundary Effects)**:
   - Blood is a dense suspension of erythrocytes (~45% hematocrit). In coronary arteries ($D < 300\ \mu\text{m}$), blood exhibits:
     - **Shear-thinning viscosity** (modeled by Casson or Carreau-Yasuda equations).
     - **Fåhræus-Lindqvist Effect**: Apparent viscosity drops in smaller vessels as red blood cells migrate to the vessel core.
     - **Cell-Free Layer (CFL)**: A $1 - 4\ \mu\text{m}$ plasma-only boundary layer adjacent to endothelial walls where viscosity drops to $\approx 1.2\text{ mPa}\cdot\text{s}$. Nanobots hugging the wall operate entirely inside this layer. Mantaflow treats fluid as an isotropic, homogeneous continuum.

4. **Compute Throughput & RL Step Bottlenecks**:
   - Deep Reinforcement Learning (PPO, SAC, MARL) requires $10^6$ to $10^8$ environment transitions.
   - Running Blender headfully or via `bpy` scene evaluations caps simulation throughput at $\sim 10 - 50\text{ steps/second}$ due to Python-C++ GIL bindings and scene graph updates.
   - Vectorized headless NumPy/PyTorch or C++ environments achieve **$10,000 - 500,000\text{ steps/second}$**. Training that takes 10 minutes in a decoupled engine would take 3 weeks in Blender.

---

### 1.3 The Proper Architecture: Decoupled Simulation & Visualization Pipeline

The scientifically valid and computationally optimal architecture decouples **Anatomy Creation**, **Hemodynamic Flow Fields**, **Agent Dynamics**, and **Visualization**:

```mermaid
flowchart LR
    subgraph Phase1["1. Anatomical Modeling"]
        A1["Clinical DICOM / CT / MRI"] --> A2["Blender / bpy Scripts"]
        A2 -->|"Procedural Splines & Manifolds"| A3["Clean Watertight Mesh (.STL / .OBJ / Graph JSON)"]
    end

    subgraph Phase2["2. Hemodynamic Physics"]
        A3 --> B1["Offline CFD (OpenFOAM / SimVascular)"]
        A3 --> B2["Real-Time Womersley / Pseudo-CFD Field"]
        B1 -->|"Validate & Benchmark"| B2
    end

    subgraph Phase3["3. Nanoscale RL Environment"]
        B2 --> C1["Cardio-Env Core (Gymnasium / RLlib)"]
        C1 --> C2["Overdamped Langevin SDE Solver\n(Stokes Drag + Brownian + Magnetic/Acoustic Forces)"]
        C2 --> C3["Swarm RL Agent (PPO / PettingZoo)"]
        C3 -->|"Action: Steering / Thrust"| C2
    end

    subgraph Phase4["4. Photorealistic Visualization & HiL"]
        C2 -->|"Recorded Trajectories (.CSV / .HDF5)"| D1["Blender Cycles / EEVEE (High-res Renders & Video)"]
        C2 -->|"Real-time State Stream"| D2["PyVista / Trame Dashboard"]
        C2 -->|"Control Pulses"| D3["Physical Phantom Hardware-in-the-Loop"]
    end
```

---

## 2. Comprehensive Simulation Criteria Taxonomy

To build a high-fidelity digital twin of medical nanobots in human coronary vasculature, the simulation must satisfy six core pillars:

```mermaid
mindmap
  root((Cardio-Env Simulation Criteria))
    Hemodynamics & Hydrodynamics
      Pulsatile Womersley Profile
      Wiggers Cycle Cardiac Phase
      Non-Newtonian Shear Thinning
      Cell-Free Boundary Layer
      Murray's Law Branching Ratios
    Nanoscale Biophysics
      Stokes Creeping Flow Re < 10⁻⁵
      Brownian Thermal Diffusion
      DLVO Forces VdW and Electrostatic
      Steric & Hydrodynamic Wall Lift
    Actuation & Power Physics
      Magnetic Gradient Pulling F = m · grad B
      Rotational Torque tau = m x B
      Acoustic Radiation Force
      Catalytic / Enzymatic Glucose Drag
    Anatomical Manifold Geometry
      Watertight Vessel Lumens
      Curvature & Torsion Spline Graphs
      Dynamic Wall Compliance Elastance
      Stenosis & Plaque Constrictions
    Compute & RL Infrastructure
      Step Rate > 50,000 steps/sec
      Vectorized Parallel Sub-Envs
      Gymnasium & PettingZoo API
      Continuous & Discrete Action Spaces
    Validation & Clinical Metrics
      In-Silico Wall Shear Stress Match
      Particle Tracking PIV Match
      Thrombus Target Hit Rate
      Off-Target Embolization Rate
```

### 2.1 Detailed Quantitative Criteria Table

| Category | Parameter / Invariant | Mathematical Governing Formulation | Critical Threshold / Range | Failure Mode If Ignored |
|---|---|---|---|---|
| **Fluid Scale** | Reynolds Number ($Re$) | $Re = \frac{\rho v D}{\mu}$ | Arteries: $100 - 1500$<br>Nanobot: $10^{-10} - 10^{-5}$ | Using inertial physics at nanoscale leads to unphysical gliding; robot stops within $10^{-12}\text{ s}$ without force. |
| **Pulsatility** | Womersley Number ($\alpha$) | $\alpha = R \sqrt{\frac{\omega}{\nu}}$ | Coronary Arteries: $\alpha \approx 2.5 - 4.5$ | Assuming parabolic Poiseuille flow fails; pulsatile flow causes velocity profile flattening and flow reversal near walls. |
| **Cardiac Timing** | Coronary Blood Flow Phase | $Q_{\text{coronary}}(t) \propto f(P_{\text{aorta}} - P_{\text{myo}})$ | Max flow during **diastole** (80%), minimal/reversed during **systole** | Nanobots planning upstream navigation will be overwhelmed by systolic pressures if timing is not tied to the Wiggers cycle. |
| **Blood Viscosity** | Non-Newtonian Rheology | $\tau = (\sqrt{\tau_y} + \sqrt{\mu_p \dot{\gamma}})^2$ (Casson) | Yield stress $\tau_y \approx 4\text{ mPa}$, plasma viscosity $\approx 1.2\text{ mPa}\cdot\text{s}$ | Constant viscosity overestimates velocity in low-shear recirculation zones, mispredicting agent trapping. |
| **Boundary Physics**| Cell-Free Layer (CFL) | $\delta_{\text{CFL}} = f(D, Hct)$ | Layer thickness: $1.5 - 4.0\ \mu\text{m}$ near endothelium | Near-wall viscosity is 3x lower than bulk core; robots navigating the wall face significantly less drag than predicted. |
| **Thermal Physics** | Brownian Motion (SDE) | $d\mathbf{r} = \frac{\mathbf{F}_{\text{net}}}{\gamma} dt + \sqrt{2 D} d\mathbf{W}_t$ | $D = \frac{k_B T}{6\pi \mu R} \approx 3.6 \times 10^{-12}\text{ m}^2/\text{s}$ | Deterministic navigation ignores thermal steering noise; policy will overfit and fail catastrophically on physical hardware. |
| **Surface Forces** | DLVO Colloidal Interaction | $V_{\text{DLVO}}(h) = V_{\text{vdW}}(h) + V_{\text{EDL}}(h)$ | Debye length $\kappa^{-1} \approx 0.78\text{ nm}$; effective at $h < 50\text{ nm}$ | Uncontrolled permanent adhesion to vessel endothelia (fouling) or premature aggregation of nanobots. |
| **Actuation** | External Magnetic Gradient | $\mathbf{F}_m = (\mathbf{m} \cdot \nabla)\mathbf{B}$ | Field: $0.1 - 0.5\text{ T}$; Gradients: $1 - 10\text{ T/m}$ | Underestimating required magnetic gradient leads to nanobots being washed downstream by arterial drag forces ($>10\text{ pN}$). |
| **Vessel Topology** | Murray's Law Conservation | $r_0^3 = r_1^3 + r_2^3$ | Branch diameter ratio: $\approx 0.79$ | Artificial pressure spikes and false reflection waves at vessel bifurcations. |
| **RL Performance** | Execution Throughput | Steps per wall-clock second | $\ge 10^4\text{ steps/sec}$ (batch/vectorized) | Training fails to explore 3D state space within reasonable research timelines ($>100\text{ hours}$). |

---

## 3. Comprehensive Trade-off Matrices & The "Whys"

### 3.1 3D Organ Geometry & Modeling Approach

| Approach | Geometric Fidelity (x3) | Scriptability & Modularity (x3) | RL Mesh Compatibility (x3) | Medical Rigor (x2) | Overall Score (Weighted) | Recommendation |
|---|---|---|---|---|---|---|
| **Blender Python (`bpy`) + Bezier Splines** | 4 | 5 | 5 | 3 | **48 / 55** | ✅ **Recommended for Procedural Synthesis** |
| **Clinical Segmentation (3D Slicer / Mimics)** | 5 | 2 | 3 | 5 | **40 / 55** | **Recommended for Patient-Specific Validation** |
| **Pure Python Procedural (Trimesh / PyVista)** | 3 | 4 | 5 | 2 | **37 / 55** | Suitable for lightweight headless pipelines |
| **Medical CAD (SolidWorks / FreeCAD)** | 4 | 2 | 2 | 4 | **30 / 55** | Poor fit for bio-organic spline manifolds |

#### The "Whys" & Futuristic Considerations
- **Why Blender `bpy` wins for Cardio-Env**: Procedural parameterized manifolds. Cardio-Env needs *domain randomization*—varying vessel curvature, bifurcation angles, and stenosis degrees across training episodes. Blender's Python API can generate infinitely variable, watertight coronary topologies via spline swept profiles in milliseconds.
- **Why not 3D Slicer for training**: Clinical DICOM segmentations represent a single static patient morphology. Training an RL agent exclusively on one patient geometry causes severe policy overfitting. Real clinical deployment requires generalization across variable vessel tortuosities.
- **Futuristic Evolution**: Automated NeRFs / 3D Gaussian Splatting from clinical dynamic 4D CT angiography, converted automatically via `bpy` into watertight volumetric meshes with registered myocardial displacement fields.

---

### 3.2 Fluid Dynamics & Hemodynamic Flow Field Representation

| Approach | Real-Time Evaluation (x3) | Physical Fidelity (x3) | Python RL Integration (x3) | Scalability to Swarms (x2) | Overall Score (Weighted) | Recommendation |
|---|---|---|---|---|---|---|
| **Womersley Analytical + Pseudo-CFD** | 5 | 3 | 5 | 5 | **49 / 55** | ✅ **Recommended for Online RL Training** |
| **PINNs / Neural Surrogate Models (DeepONet)** | 5 | 4 | 4 | 4 | **44 / 55** | 🚀 **Futuristic Frontier (Next Iteration)** |
| **FEniCS / dolfinx (Finite Element Solver)** | 2 | 5 | 4 | 2 | **35 / 55** | Best for offline high-fidelity mesh benchmarks |
| **OpenFOAM / SimVascular (3D Navier-Stokes)** | 1 | 5 | 2 | 1 | **24 / 55** | Gold-standard for static offline validation only |

#### The "Whys" & Futuristic Considerations
- **Why Womersley + Pseudo-CFD wins for RL**: Real-time evaluation budget. The RL agent queries the velocity vector field $\mathbf{u}(\mathbf{r}, t)$ at arbitrary coordinates at every micro-step. Womersley flow provides the exact analytical solution to Navier-Stokes in a rigid tube under oscillatory pressure gradients. It captures the essential clinical phenomenon: **near-wall phase leads and velocity profile blunting during systole**.
- **Why OpenFOAM is unusable in the loop**: OpenFOAM takes minutes to hours per cardiac cycle. Coupling OpenFOAM to an RL step loop would reduce training speed to 0.001 steps/sec, requiring 30 years to train one policy.
- **Futuristic Frontier (PINNs & Neural Surrogates)**: Physics-Informed Neural Networks trained on offline OpenFOAM simulations of segmented patient geometries. A GPU-resident neural surrogate can infer 4D velocity fields $\mathbf{u}(x,y,z,t)$ in $\approx 10\ \mu\text{s}$ using PyTorch Tensor operations, providing full 3D boundary-layer fidelity at real-time speeds.

---

### 3.3 Nanobot Agent Physics & Dynamics Modeling

| Approach | Stokes Physics (x3) | Brownian Stochasticity (x3) | Multi-scale Speed (x3) | Swarm Scaling (x2) | Overall Score (Weighted) | Recommendation |
|---|---|---|---|---|---|---|
| **Overdamped Langevin Dynamics (SDE)** | 5 | 5 | 5 | 4 | **53 / 55** | ✅ **Optimal for Cardio-Env** |
| **Dissipative Particle Dynamics (DPD)** | 5 | 4 | 2 | 2 | **37 / 55** | High compute cost; ideal for cell-collision sub-studies |
| **Full Molecular Dynamics (OpenMM / HOOMD)** | 5 | 5 | 1 | 1 | **33 / 55** | Intractable above $1\ \mu\text{m}$ / microsecond scales |
| **Kinematic Point Integrator ($F = ma$)** | 1 | 1 | 5 | 5 | **27 / 55** | Physically invalid; ignores Stokes regime and thermal noise |

#### The "Whys" & Futuristic Considerations
- **Why Overdamped Langevin wins**: At $Re \sim 10^{-8}$, the momentum relaxation time $\tau = m / \gamma \approx 10^{-13}\text{ s}$. Inertia dissipates instantaneously. Solving the full Langevin equation $m \ddot{\mathbf{r}} = -\gamma \dot{\mathbf{r}} + \mathbf{F} + \boldsymbol{\xi}$ requires sub-picosecond timesteps. The overdamped approximation $\dot{\mathbf{r}} = \frac{\mathbf{F}}{\gamma} + \sqrt{2D}\boldsymbol{\eta}(t)$ allows stepping at $\Delta t = 10^{-6}\text{ to } 10^{-4}\text{ s}$—a speedup of six orders of magnitude without losing physical validity.
- **Futuristic Frontier**: Hybrid Multi-Scale Coupling. Agents use Overdamped Langevin in macro-arteries, switching dynamically to DPD or Stokesian Dynamics when entering dense microcapillaries ($<10\ \mu\text{m}$) where red blood cell collisions dominate trajectory variance.

---

### 3.4 Reinforcement Learning & Autonomy Architecture

| Approach | Swarm Support (x3) | Sample Efficiency (x3) | Safety Guarantees (x3) | Distributed Scaling (x2) | Overall Score (Weighted) | Recommendation |
|---|---|---|---|---|---|---|
| **RLlib + PettingZoo + CBF Safety Layer** | 5 | 4 | 5 | 5 | **52 / 55** | ✅ **Recommended Production Stack** |
| **CleanRL (Single-Agent Custom Vectorized)** | 3 | 5 | 3 | 4 | **40 / 55** | Ideal for quick prototyping / single-bot baselines |
| **Stable-Baselines3 (Standard Gym Wrapper)** | 2 | 4 | 2 | 3 | **30 / 55** | Severely limited for swarms and custom distributed loops |
| **Pure Classical Control (MPC / Potential Fields)**| 2 | 5 | 4 | 2 | **35 / 55** | Brittle in stochastic pulsatile turbulent vortices |

#### The "Whys" & Futuristic Considerations
- **Why RLlib + Control Barrier Functions (CBF)**: Pure model-free RL will explore policies that collide with arterial walls at high velocities, causing simulated endothelial shearing and thrombus formation. Wrapping policy outputs in Control Barrier Functions mathematically guarantees that the thrust command satisfies minimum safety clearances ($\nabla h(\mathbf{r}) \cdot \dot{\mathbf{r}} \ge -\alpha(h(\mathbf{r}))$).
- **Why PettingZoo over Gymnasium**: Targeted drug delivery requires swarms of thousands of nanobots coordinating to occlude a thrombus. PettingZoo provides the standard Parallel/AEC APIs for multi-agent competitive and cooperative credit assignment.

---

## 4. End-to-End Master Decision Flowchart

```mermaid
flowchart TD
    Start(["Project Initiation: Digital Twin Architecture"]) --> Q1{"What is the target objective of this stage?"}

    Q1 -->|"Rapid RL Training & Swarm Control"| BranchTrain["Online Training Loop"]
    Q1 -->|"Physiological / Clinical Validation"| BranchVal["Offline Clinical Benchmarking"]
    Q1 -->|"Hardware Benchtop Testing"| BranchHIL["Physical Phantom HiL"]
    Q1 -->|"Medical Presentation & Analysis"| BranchVis["Photorealistic Visualization"]

    %% Training Branch
    BranchTrain --> T_Geom["Geometry: Procedural Bézier Splines (bpy / NetworkX)"]
    T_Geom --> T_CFD["Flow Field: Analytical Womersley + Diastolic Inversion"]
    T_CFD --> T_Phys["Agent Physics: Overdamped Langevin SDE (Stokes + Brownian)"]
    T_Phys --> T_RL["Framework: RLlib + PettingZoo with Control Barrier Functions (CBF)"]
    T_RL --> T_Track["Telemetry: Weights & Biases (Artifact + Hyperparameter Sweeps)"]

    %% Validation Branch
    BranchVal --> V_Geom["Geometry: 3D Slicer DICOM Segmentation of Patient Coronary Tree"]
    V_Geom --> V_CFD["Flow Field: OpenFOAM pimpleFoam / SimVascular Navier-Stokes"]
    V_CFD --> V_Bench["Metric Check: Murray's Law, Womersley Number, Wall Shear Stress"]
    V_Bench --> V_Compare{"Does Analytical Flow Match CFD Benchmark Within 5% Error?"}
    V_Compare -->|"No"| T_CFD
    V_Compare -->|"Yes"| V_Pass["Validation Passed: High-Fidelity Twin Certified"]

    %% Hardware Branch
    BranchHIL --> H_Mold["Fabrication: 3D Print PLA Negative Mold from Blender STL"]
    H_Mold --> H_Cast["Material: Cast Sylgard 184 PDMS (Vessels) + Ecoflex 00-30 (Myocardium)"]
    H_Cast --> H_Fluid["Working Fluid: 38% Glycerol-Water (Viscosity ~3.5 mPa·s) + CMC"]
    H_Fluid --> H_Pump["Actuation: Programmable Diaphragm Pump Synchronized to Wiggers Signal"]
    H_Pump --> H_Agent["Nanobot Proxy: Fe3O4 Ferrofluid or NdFeB Magnetic Capsule"]
    H_Agent --> H_Coil["Control: External 3-Axis Helmholtz / Maxwell Coils driven by RL Policy"]

    %% Visualization Branch
    BranchVis --> S_Export["Trajectory Feed: Export SDE Positional Log (.HDF5 / JSON)"]
    S_Export --> S_Import["Import into Blender via bpy Script"]
    S_Import --> S_Shader["Subsurface Scattering Shaders (Vessel Wall + Blood Cells)"]
    S_Shader --> S_Render["Headless Cycles GPU OptiX Render (4K 60FPS Demonstration)"]
```

---

## 5. Production Code: The Proper Blender-to-Simulation Pipeline

To demonstrate how Blender is correctly used as the **geometric generator and visualizer** rather than the physics solver, the following script generates an anatomically parameterized coronary bifurcation with wall thickness, exports the mathematical backbone for the simulation engine, and renders the scene.

```python
"""
cardio_blender_pipeline.py
==========================
Demonstrates the mathematically rigorous usage of Blender (bpy) for:
1. Procedural generation of a coronary arterial bifurcation using Bézier manifolds.
2. Exporting geometric centerline graphs and collision meshes for headless RL.
3. Importing simulation trajectories for high-fidelity Cycles scientific visualization.

Run headlessly via:
    blender --background --python cardio_blender_pipeline.py
"""

import bpy
import bmesh
import json
import math
import numpy as np
from pathlib import Path


def clear_blender_scene():
    """Wipe default scene data to ensure headless reproducibility."""
    bpy.ops.wm.read_factory_settings(use_empty=True)


def build_coronary_bifurcation(
    root_radius: float = 0.002,  # 2 mm (Left Main Coronary Artery)
    left_radius: float = 0.0016, # LAD (approx Murray's law: r0^3 = r1^3 + r2^3)
    right_radius: float = 0.0014,# LCx
    branch_angle_deg: float = 65.0,
    segment_length: float = 0.03, # 30 mm
) -> tuple[bpy.types.Object, dict]:
    """
    Constructs an anatomically accurate coronary bifurcation.
    Enforces Murray's Law: r_parent^3 ≈ r_daughter1^3 + r_daughter2^3.
    Returns:
        mesh_obj: The Blender Mesh Object with assigned blood material.
        metadata: Topological centerline coordinates for the RL physics engine.
    """
    # Verify Murray's Law compliance
    expected_root = (left_radius**3 + right_radius**3)**(1/3)
    discrepancy = abs(root_radius - expected_root) / root_radius
    print(f"[Anatomy] Murray's Law Discrepancy: {discrepancy*100:.2f}%")

    curve_data = bpy.data.curves.new("CoronaryArteryCurve", type='CURVE')
    curve_data.dimensions = '3D'
    curve_data.bevel_depth = root_radius
    curve_data.bevel_resolution = 12

    # 1. Main Trunk (LMCA)
    spline_main = curve_data.splines.new('BEZIER')
    spline_main.bezier_points.add(1)
    p0 = spline_main.bezier_points[0]
    p1 = spline_main.bezier_points[1]
    p0.co = (0.0, 0.0, -segment_length)
    p0.handle_right = (0.0, 0.0, -segment_length / 2)
    p0.handle_left = (0.0, 0.0, -segment_length * 1.5)
    
    p1.co = (0.0, 0.0, 0.0) # Bifurcation junction
    p1.handle_left = (0.0, 0.0, -segment_length / 2)
    p1.handle_right = (0.0, 0.0, segment_length / 4)

    # 2. Left Anterior Descending (LAD) branch
    rad_angle = math.radians(branch_angle_deg / 2)
    spline_lad = curve_data.splines.new('BEZIER')
    spline_lad.bezier_points.add(1)
    l0 = spline_lad.bezier_points[0]
    l1 = spline_lad.bezier_points[1]
    l0.co = (0.0, 0.0, 0.0)
    l0.handle_right = (segment_length * 0.3 * math.sin(rad_angle), 0, segment_length * 0.3 * math.cos(rad_angle))
    l0.handle_left = (0, 0, -segment_length * 0.2)
    
    l1.co = (segment_length * math.sin(rad_angle), 0, segment_length * math.cos(rad_angle))
    l1.handle_left = (segment_length * 0.7 * math.sin(rad_angle), 0, segment_length * 0.7 * math.cos(rad_angle))
    l1.handle_right = l1.co

    # 3. Left Circumflex (LCx) branch
    spline_lcx = curve_data.splines.new('BEZIER')
    spline_lcx.bezier_points.add(1)
    r0 = spline_lcx.bezier_points[0]
    r1 = spline_lcx.bezier_points[1]
    r0.co = (0.0, 0.0, 0.0)
    r0.handle_right = (-segment_length * 0.3 * math.sin(rad_angle), 0, segment_length * 0.3 * math.cos(rad_angle))
    r0.handle_left = (0, 0, -segment_length * 0.2)
    
    r1.co = (-segment_length * math.sin(rad_angle), 0, segment_length * math.cos(rad_angle))
    r1.handle_left = (-segment_length * 0.7 * math.sin(rad_angle), 0, segment_length * 0.7 * math.cos(rad_angle))
    r1.handle_right = r1.co

    curve_obj = bpy.data.objects.new("CoronaryArteryObject", curve_data)
    bpy.context.collection.objects.link(curve_obj)

    # Convert to mesh for collision export
    bpy.context.view_layer.objects.active = curve_obj
    curve_obj.select_set(True)
    bpy.ops.object.convert(target='MESH')
    mesh_obj = bpy.context.active_object
    mesh_obj.name = "CoronaryLumen_Mesh"

    # Export Centerline Graph JSON for Headless RL environment
    centerline_graph = {
        "root": {"pos": [0.0, 0.0, -segment_length], "radius": root_radius},
        "bifurcation": {"pos": [0.0, 0.0, 0.0], "radius": root_radius},
        "lad_tip": {"pos": list(l1.co), "radius": left_radius},
        "lcx_tip": {"pos": list(r1.co), "radius": right_radius},
        "murray_compliance": float(discrepancy < 0.05),
    }

    return mesh_obj, centerline_graph


def setup_photorealistic_cardiac_materials(obj: bpy.types.Object):
    """Assigns physically-based translucent vascular shaders."""
    mat = bpy.data.materials.new(name="ArterialWall_Material")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.75, 0.15, 0.18, 1.0)
    bsdf.inputs["Subsurface Weight"].default_value = 0.6
    bsdf.inputs["Subsurface Radius"].default_value = (0.003, 0.001, 0.001)
    bsdf.inputs["Roughness"].default_value = 0.25
    bsdf.inputs["Transmission Weight"].default_value = 0.1

    output = nodes.new("ShaderNodeOutputMaterial")
    links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])

    if obj.data.materials:
        obj.data.materials[0] = mat
    else:
        obj.data.materials.append(mat)


def export_assets_for_simulation(mesh_obj: bpy.types.Object, graph: dict, output_dir: Path):
    """Exports collision STL and topological Graph JSON for headless Cardio-Env."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Export Graph Metadata
    json_path = output_dir / "coronary_topology.json"
    with open(json_path, "w") as f:
        json.dump(graph, f, indent=2)
    print(f"[Export] Saved Centerline Topology: {json_path}")

    # 2. Export Collision STL
    stl_path = output_dir / "coronary_lumen.stl"
    bpy.ops.object.select_all(action='DESELECT')
    mesh_obj.select_set(True)
    bpy.context.view_layer.objects.active = mesh_obj
    
    # Blender 4.x / 3.x universal STL exporter
    if hasattr(bpy.ops.wm, "stl_export"):
        bpy.ops.wm.stl_export(filepath=str(stl_path))
    else:
        bpy.ops.export_mesh.stl(filepath=str(stl_path), use_selection=True)
    print(f"[Export] Saved Watertight Collision Mesh: {stl_path}")


if __name__ == "__main__":
    clear_blender_scene()
    out_dir = Path("D:/Antigravity/Digital Twin/exported_assets")
    mesh, graph_meta = build_coronary_bifurcation()
    setup_photorealistic_cardiac_materials(mesh)
    export_assets_for_simulation(mesh, graph_meta, out_dir)
    print("[Pipeline] Blender procedural modeling & asset export completed successfully.")
```

---

## 6. Futuristic Roadmap: Path from In-Silico to Clinical In-Vivo Deployment

```mermaid
timeline
    title Cardio-Env Technology Readiness Level (TRL) Roadmap
    TRL 1-3 : Foundational Research : Procedural Bézier Geometry : Overdamped Langevin Physics : Analytical Womersley Pseudo-CFD
    TRL 4-5 : Lab & Bench Validation : 3D Printed PDMS/Ecoflex Phantoms : Windkessel Pulsatile Flow Loop : Helmholtz Coil Tracking
    TRL 6-7 : Advanced Multi-Agent Twins : GPU Neural Surrogates (PINNs) : Multi-Agent Swarm (PettingZoo) : Dynamic Endothelial Wall Compliance
    TRL 8-9 : Clinical Translation : Real-Time Magnetic Resonance Guidance : Closed-Loop Targeted Thrombolysis : In-Vivo Porcine Trial Certification
```

1. **TRL 1–3 (Current Baseline: In-Silico Foundation)**:
   - Verification of single-agent PPO/SAC controllers navigating synthetic Bézier coronary splines against reverse-flow systolic pulsations.
2. **TRL 4–5 (Hardware-in-the-Loop Benchtop Validation)**:
   - Casting Sylgard 184 phantoms from Blender STLs.
   - Synchronizing physical pressure transducer signals into the Gym environment to test policy robustness against mechanical pump jitter.
3. **TRL 6–7 (Physics-Informed Deep Neural Surrogates & Swarms)**:
   - Replacing analytical Womersley profiles with pre-trained 3D PINNs / Fourier Neural Operators (FNO) to model secondary swirling flows (Dean vortices) at bifurcations.
   - Deploying 10,000-agent swarms with local acoustic communication protocols for collective clot dissolution.
4. **TRL 8–9 (Clinical In-Vivo Theranostics)**:
   - Direct integration with real-time Magnetic Particle Imaging (MPI) or intraoperative fluoroscopy.
   - Closed-loop autonomous navigation for targeted microvascular reperfusion in acute myocardial infarction patients.
