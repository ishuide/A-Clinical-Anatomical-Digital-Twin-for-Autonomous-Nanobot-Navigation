# Phase 5 Stage 3C: Topology-Aware GNN + PPO

## Training Compute & Setup
- **Checkpoint:** `checkpoints/ppo_gnn_balloon.pt`
- **Hardware:** NVIDIA GeForce RTX 4050 Laptop GPU
- **Architecture:** 2-layer `GATv2Conv` (64-D, 2 heads, 4-D edge attr) + 16-D sensed obs -> MLP actor-critic
- **Vectorization:** `AsyncVectorEnv(8)` (`OPENBLAS_NUM_THREADS=1`, PyTorch in main process only)
- **Training seeds:** `TUNING_SEEDS` (`0..9`, 10 seeds, strictly disjoint from `EVAL_SEEDS`)
- **Total environment steps:** 409,600
- **Wall time:** 628.47 s (10.47 min)

## Learning Curve (TUNING_SEEDS)
| Steps | Mean Return (last 50) | Train Success % (last 50) |
|---:|---:|---:|
| 2,048 | 0.00 | 0.0% |
| 40,960 | -22.83 | 17.4% |
| 81,920 | 32.42 | 16.0% |
| 122,880 | 4.27 | 12.0% |
| 163,840 | 5.47 | 16.0% |
| 204,800 | 44.11 | 20.0% |
| 245,760 | 42.11 | 24.0% |
| 286,720 | 32.46 | 22.0% |
| 327,680 | 49.63 | 28.0% |
| 368,640 | 51.02 | 28.0% |
| 409,600 | 37.21 | 12.0% |

## Evaluation on Disjoint EVAL_SEEDS (1000..1019, 100 episodes/planner)
```text
Scenario                   Planner                              Success % [95% CI]     Safe % [95% CI]        Wrong  T/O  Time s Contact % MinClr um
----------------------------------------------------------------------------------------------------------------------------------------------------
Balloon (2%)               Passive Drift                         12.0 [ 3.7, 32.5]     9.0 [ 2.4, 28.9]      48   40   15.90      9.33     228.3
Balloon (2%)               Graph-Guided (Streamline Selection)   80.0 [58.4, 91.9]    59.0 [37.8, 77.3]      20    0   10.51      0.04     624.5
Balloon (2%)               PPO (GNN)                             19.0 [ 7.5, 40.5]    19.0 [ 7.5, 40.5]      81    0   13.27      0.01     405.2
Balloon (2%)               PPO (GNN) + CBF                       19.0 [ 7.5, 40.5]    19.0 [ 7.5, 40.5]      81    0   13.27      0.01     405.3
```

### Paired Difference vs. Passive Drift (Student-t 95% CI, n_eff = 20 seeds)
- **Graph-Guided (Streamline Selection)** vs Passive Drift: `Delta success = +68.0 pp [+58.2, +77.8]`
- **PPO (GNN)** vs Passive Drift: `Delta success = +7.0 pp [+1.5, +12.5]`
- **PPO (GNN) + CBF** vs Passive Drift: `Delta success = +7.0 pp [+1.5, +12.5]`

### Outcome Breakdown
- **Passive Drift**: success=12, wrong_outlet=48, exited_inlet=0, timeout=40, contact_frac=9.33%, cbf_uncertified=0
- **Graph-Guided (Streamline Selection)**: success=80, wrong_outlet=20, exited_inlet=0, timeout=0, contact_frac=0.04%, cbf_uncertified=0
- **PPO (GNN)**: success=19, wrong_outlet=81, exited_inlet=0, timeout=0, contact_frac=0.01%, cbf_uncertified=0
- **PPO (GNN) + CBF**: success=19, wrong_outlet=81, exited_inlet=0, timeout=0, contact_frac=0.01%, cbf_uncertified=0
