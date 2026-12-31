# Phase 5 Task B2: Residual GNN+PPO

## Training Compute & Seed Split
- **Checkpoint:** `checkpoints/ppo_residual_gnn_balloon.pt`
- **Hardware:** NVIDIA GeForce RTX 4050 Laptop GPU
- **Residual scale:** `alpha=0.5` (`project_unit_ball(u_graph_guided + alpha * delta_u)`)
- **Training seeds:** `TRAIN_SEEDS` (`100..999`, 900 seeds)
- **Checkpoint selection:** `TUNING_SEEDS` (`0..9`, 10 seeds)
- **Total environment steps:** 460,800
- **Wall time:** 1383.33 s (23.06 min)

## Learning Curve
| Steps | Train Return (last 100) | Train Success % | Tuning Success % | Tuning Safe % |
|---:|---:|---:|---:|---:|
| 2,048 | 0.00 | 0.0% | 88.0% | 78.0% |
| 307,200 | 102.41 | 86.0% | 88.0% | 86.0% |

## Evaluation on Disjoint EVAL_SEEDS (1000..1019, 100 episodes/planner/scenario)
```text
Scenario                   Planner                              Success % [95% CI]     Safe % [95% CI]        Wrong  T/O  Time s Contact % MinClr um
----------------------------------------------------------------------------------------------------------------------------------------------------
Balloon (2%)               Passive Drift                         12.0 [ 3.7, 32.5]     9.0 [ 2.4, 28.9]      48   40   15.90      9.33     228.3
Balloon (2%)               Graph-Guided (Streamline Selection)   80.0 [58.4, 91.9]    59.0 [37.8, 77.3]      20    0   10.51      0.04     624.5
Balloon (2%)               Risk-Aware Graph + CBF                80.0 [58.4, 91.9]    59.0 [37.8, 77.3]      20    0   10.51      0.04     624.5
Balloon (2%)               Residual GNN+PPO                      80.0 [58.4, 91.9]    68.0 [46.2, 84.0]      20    0   10.56      0.03     645.3
Balloon (2%)               Residual GNN+PPO + CBF                80.0 [58.4, 91.9]    68.0 [46.2, 84.0]      20    0   10.56      0.03     645.3
Balloon + shifts           Passive Drift                         11.0 [ 3.2, 31.3]    10.0 [ 2.8, 30.1]      44   45   14.78      7.25     228.0
Balloon + shifts           Graph-Guided (Streamline Selection)   70.0 [48.1, 85.5]    61.0 [39.6, 78.9]      30    0   11.64      0.02     626.4
Balloon + shifts           Risk-Aware Graph + CBF                70.0 [48.1, 85.5]    61.0 [39.6, 78.9]      30    0   11.64      0.02     627.0
Balloon + shifts           Residual GNN+PPO                      70.0 [48.1, 85.5]    66.0 [44.2, 82.6]      30    0   11.69      0.01     635.6
Balloon + shifts           Residual GNN+PPO + CBF                70.0 [48.1, 85.5]    66.0 [44.2, 82.6]      30    0   11.69      0.01     635.7
```

### Paired Difference vs. Passive Drift & Graph-Guided (Student-t 95% CI, n_eff = 20 seeds)
- **Balloon (2%) | Residual GNN+PPO** vs Passive Drift: `+68.0 pp [+58.2, +77.8]` | vs Graph-Guided: `+0.0 pp [+0.0, +0.0]`
- **Balloon (2%) | Residual GNN+PPO + CBF** vs Passive Drift: `+68.0 pp [+58.2, +77.8]` | vs Graph-Guided: `+0.0 pp [+0.0, +0.0]`
- **Balloon + shifts | Residual GNN+PPO** vs Passive Drift: `+59.0 pp [+49.7, +68.3]` | vs Graph-Guided: `+0.0 pp [+0.0, +0.0]`
- **Balloon + shifts | Residual GNN+PPO + CBF** vs Passive Drift: `+59.0 pp [+49.7, +68.3]` | vs Graph-Guided: `+0.0 pp [+0.0, +0.0]`

### Outcome Breakdown
- **Balloon (2%) | Passive Drift**: success=12, wrong_outlet=48, exited_inlet=0, timeout=40, contact_frac=9.33%, cbf_uncertified=0
- **Balloon (2%) | Graph-Guided (Streamline Selection)**: success=80, wrong_outlet=20, exited_inlet=0, timeout=0, contact_frac=0.04%, cbf_uncertified=0
- **Balloon (2%) | Risk-Aware Graph + CBF**: success=80, wrong_outlet=20, exited_inlet=0, timeout=0, contact_frac=0.04%, cbf_uncertified=0
- **Balloon (2%) | Residual GNN+PPO**: success=80, wrong_outlet=20, exited_inlet=0, timeout=0, contact_frac=0.03%, cbf_uncertified=0
- **Balloon (2%) | Residual GNN+PPO + CBF**: success=80, wrong_outlet=20, exited_inlet=0, timeout=0, contact_frac=0.03%, cbf_uncertified=0
- **Balloon + shifts | Passive Drift**: success=11, wrong_outlet=44, exited_inlet=0, timeout=45, contact_frac=7.25%, cbf_uncertified=0
- **Balloon + shifts | Graph-Guided (Streamline Selection)**: success=70, wrong_outlet=30, exited_inlet=0, timeout=0, contact_frac=0.02%, cbf_uncertified=0
- **Balloon + shifts | Risk-Aware Graph + CBF**: success=70, wrong_outlet=30, exited_inlet=0, timeout=0, contact_frac=0.02%, cbf_uncertified=0
- **Balloon + shifts | Residual GNN+PPO**: success=70, wrong_outlet=30, exited_inlet=0, timeout=0, contact_frac=0.01%, cbf_uncertified=0
- **Balloon + shifts | Residual GNN+PPO + CBF**: success=70, wrong_outlet=30, exited_inlet=0, timeout=0, contact_frac=0.01%, cbf_uncertified=0
