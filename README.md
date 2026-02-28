# Cardio-Env: A Clinical-Anatomical Digital Twin for Autonomous Nanobot Navigation

## Abstract
**Cardio-Env** is a high-fidelity, physics-aware simulation environment designed for the development and validation of autonomous medical nanobots. Unlike simplified spherical models, Cardio-Env utilizes procedurally generated **segmented heart geometry** (Atria and Ventricles) and a complete **coronary arterial tree** (LCA and RCA). The environment is synchronized with a real-time **Wiggers Diagram**, ensuring that navigation challenges are tied to clinical hemodynamic benchmarks.

## Key Research Contributions
- **Procedural Segmented Geometry**: Generation of realistic anatomical manifolds using Directed Multigraphs and quadratic Bezier splines.
- **Wiggers-Synchronized Pulsatile Flow**: A pseudo-CFD vector field that models systolic-diastolic velocity fluctuations.
- **RL-Ready Framework**: An OpenAI Gym-style modular architecture for training autonomous navigation controllers.
- **Epicardial Targeting**: Modeling of nanobot operation within the pericardial space for surface-level drug delivery (thrombolysis).

## Repository Structure
```
cardio-env/
├── cardio_env/              # Core simulation package (Physics, Geometry)
├── scripts/                 # Research & Visualization scripts
│   ├── batch_runners/       # Parametric optimization runners
│   ├── validation/          # Clinical & physiological validation
│   └── blender/             # Blender driver & scene setup
├── app/                     # Streamlit Research Dashboard
├── models/                  # Anatomical Assets (.blend)
├── results/                 # Research data & CSV outputs
└── README.md                # This documentation
```

## Methodology & Physics
### 1. Hemodynamics
Blood flow is modeled as a 4D pulsatile vector field:
$$ \mathbf{V}_{flow}(\mathbf{x}, t) = \mathbf{V}_{base}(\mathbf{x}) \cdot [1 + \Gamma \cdot \sin(2\pi f t + \theta)] + \mathbf{\xi}(\mathbf{x}, t) $$
Where $\Gamma$ represents the pulsatility amplitude and $f$ is the heart rate (Hz).

### 2. Physical Scaling
The simulation operates in the **Low-Reynolds Number** regime ($Re \approx 10^{-3}$), where viscous forces dominate. Drag is calculated using the **Stokes' Drag** formulation for micro-scale particles.

### 3. Navigation Metrics
- **Path Efficiency ($\eta$)**: Defined as $\frac{d_{euclidean}}{d_{actual}} \times 100\%$. 
- **Flow-Aided Navigation**: In high-velocity zones like the Left Ventricle, $\eta$ can exceed 100% due to positive work done by the hemodynamic current.

## Installation
```bash
# Clone the repository
git clone https://github.com/[your-username]/cardio-env.git
cd cardio-env

# Install dependencies
pip install -r requirements.txt
```

## Usage
### Running the Research Dashboard
```bash
streamlit run app/dashboard_app.py
```

### Running a Research Batch (100 Simulations)
```bash
python scripts/batch_runners/run_research_batch.py
```

## Citation
If you use this project in your research, please cite:
> *Cardio-Env: A Clinical-Anatomical Digital Twin for Autonomous Nanobot Navigation in Segmented Heart Geometry and Coronary Arteries (2026).*

---
**Developed with assistance from Google DeepMind (Antigravity).**
