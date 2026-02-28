# Antigravity Nanobot Navigation System

This project implements an autonomous nanobot navigation system within a 3D heart model. The nanobot uses **Antigravity Biasing** and **Reinforcement Learning** to navigate complex vascular structures and complete medical missions.

## 🚀 Mission Objective
The nanobot must navigate from the **Superior Vena Cava (SVC)** into the **Right Atrium (RA)**, locate a specific **biomarker** using flow/gradient sensing, and safely **disintegrate** it.

## 🧠 Core Architecture

### 1. Antigravity Physics Engine (`physics_engine.py`)
Unlike traditional propulsion (paddling), the nanobot manipulates local gravity vectors to bias its motion.
- **Force Model**: $F_{total} = F_{flow} + F_{antiG}(a_t)$
- **Antigravity Vector**: $F_{antiG} = \alpha(a_t) \cdot \hat{u}_{desired}$
- **Integration**: Uses a physics step where $v(t+1) = v(t) + F_{total} \cdot \Delta t$.

### 2. Action Space (Discrete)
The nanobot controls its antigravity vector through 5 primary actions:
- `0`: **Align with Flow** (Passive)
- `1`: **Slight Counter-Flow** (Bias against flow)
- `2`: **Strong Counter-Flow** (Aggressive braking/reversing)
- `3`: **Lateral Adjust Left** (Navigate bifurcations)
- `4`: **Lateral Adjust Right** (Navigate bifurcations)

### 3. State Space (Learnable)
The state $s_t$ is minimal and discretized for tabular Q-learning:
$$s_t = (d_{to\_heart}, \cos(\theta_{flow}), v_{flow}, energy, node\_type)$$
- `d_to_heart`: Graph distance heuristic to target.
- `cos(theta_flow)`: Alignment with blood flow.
- `v_flow`: Local blood velocity.
- `energy`: Remaining power (discretized).
- `node_type`: {vessel, bifurcation, chamber}.

### 4. Reward Function
The agent is optimized via a multi-objective reward structure:
- `+100`: Successful biomarker disintegration (Mission Success).
- `+20`: Reaching a target heart chamber.
- `+5`: Movement closer to the heart (progress reward).
- `-1`: Energy consumption penalty.
- `-100`: Energy depletion (Failure).

## 🛠️ Components

- **`nanobot_env.py`**: A custom wrapper for the `CardioEnv` (physics/anatomy framework). Handles state calculation and mission logic.
- **`rl_agent.py`**: Implements Tabular Q-Learning with $\epsilon$-greedy exploration.
- **`biomarker.py`**: Logic for the target biomarker, including distance-based gradient sensing.
- **`vessel_utils.py`**: Graph analysis tools (Dijkstra's shortest path, node classification).
- **`train_nanobot.py`**: Orchestration script to train or run the simulation.

## 🚦 Getting Started

### Prerequisites
- Python 3.8+
- `numpy`
- `networkx`

### Running the Training
To train the agent and save the Q-table:
```bash
python train_nanobot.py
```

### Path Configuration
This project is designed to work with the **Cardio Environment** located in `../ant1`. Ensure both directories are present in the workspace.

## 📈 Learning Behavior
As training progresses, the nanobot develops emergent behaviors:
1. **Efficiency**: It prefers flow-following in straight vessels to conserve energy.
2. **Precision**: It uses lateral antigravity bursts briefly at bifurcations to select the correct branch.
3. **Aggression**: Near the target biomarker, it uses strong counter-flow to hover and disintegrate the target.

---
*Developed as part of the Antigravity Project.*
