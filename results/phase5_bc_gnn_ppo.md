# Phase 5 Task B3: BC-Warmstarted End-to-End GNN+PPO

## Training Compute & Seed Split
- **Checkpoint:** `checkpoints/ppo_bc_gnn_balloon.pt`
- **Hardware:** NVIDIA GeForce RTX 4050 Laptop GPU
- **BC pre-training:** 150 `GraphGuidedPlanner` episodes on `TRAIN_SEEDS`, val MSE=0.024470, post-BC `TUNING_SEEDS`=88.0%
- **Critic warmup:** 15 updates
- **PPO fine-tuning steps:** 204,800 on `TRAIN_SEEDS` (`100..999`)
- **Wall time:** 1328.59 s (22.14 min)

## Learning Curve
| Steps | Train Return | Train Success % | Tuning Success % | Tuning Safe % |
|---:|---:|---:|---:|---:|
| 0 | 0.00 | 0.0% | 88.0% | 76.0% |
| 30,720 | 76.35 | 54.5% | 68.0% | 66.0% |
| 204,800 | 80.70 | 60.0% | 90.0% | 90.0% |

## Evaluation on Disjoint EVAL_SEEDS (1000..1019, 100 episodes/planner/scenario)
```text
Scenario                   Planner                              Success % [95% CI]     Safe % [95% CI]        Wrong  T/O  Time s Contact % MinClr um
----------------------------------------------------------------------------------------------------------------------------------------------------
Balloon (2%)               Passive Drift                         12.0 [ 3.7, 32.5]     9.0 [ 2.4, 28.9]      48   40   15.90      9.33     228.3
Balloon (2%)               Graph-Guided (Streamline Selection)   80.0 [58.4, 91.9]    59.0 [37.8, 77.3]      20    0   10.51      0.04     624.5
Balloon (2%)               Risk-Aware Graph + CBF                80.0 [58.4, 91.9]    59.0 [37.8, 77.3]      20    0   10.51      0.04     624.5
Balloon (2%)               BC+PPO (GNN)                          80.0 [58.4, 91.9]    79.0 [57.3, 91.3]      20    0   10.40      0.00     590.7
Balloon (2%)               BC+PPO (GNN) + CBF                    80.0 [58.4, 91.9]    79.0 [57.3, 91.3]      20    0   10.40      0.00     591.0
Balloon + shifts           Passive Drift                         11.0 [ 3.2, 31.3]    10.0 [ 2.8, 30.1]      44   45   14.78      7.25     228.0
Balloon + shifts           Graph-Guided (Streamline Selection)   70.0 [48.1, 85.5]    61.0 [39.6, 78.9]      30    0   11.64      0.02     626.4
Balloon + shifts           Risk-Aware Graph + CBF                70.0 [48.1, 85.5]    61.0 [39.6, 78.9]      30    0   11.64      0.02     627.0
Balloon + shifts           BC+PPO (GNN)                          61.0 [39.6, 78.9]    61.0 [39.6, 78.9]      39    0   11.57      0.00     575.1
Balloon + shifts           BC+PPO (GNN) + CBF                    61.0 [39.6, 78.9]    61.0 [39.6, 78.9]      39    0   11.57      0.00     578.3
```

### Paired Difference vs. Passive Drift & Graph-Guided (Student-t 95% CI, n_eff = 20 seeds)
- **Balloon (2%) | BC+PPO (GNN)** vs Passive Drift: `+68.0 pp [+56.9, +79.1]` | vs Graph-Guided: `+0.0 pp [-7.4, +7.4]`
- **Balloon (2%) | BC+PPO (GNN) + CBF** vs Passive Drift: `+68.0 pp [+56.9, +79.1]` | vs Graph-Guided: `+0.0 pp [-7.4, +7.4]`
- **Balloon + shifts | BC+PPO (GNN)** vs Passive Drift: `+50.0 pp [+41.7, +58.3]` | vs Graph-Guided: `-9.0 pp [-16.7, -1.3]`
- **Balloon + shifts | BC+PPO (GNN) + CBF** vs Passive Drift: `+50.0 pp [+41.7, +58.3]` | vs Graph-Guided: `-9.0 pp [-16.7, -1.3]`

### Unified Phase 5 Comparison (`Balloon (2%)`, `EVAL_SEEDS 1000..1019`)
```text
Balloon (2%) | Passive Drift | 12.0 [ 3.7, 32.5] | 9.0 [ 2.4, 28.9] | 48 | 40 | 15.90 | 9.33 | 228.3
Balloon (2%) | Graph-Guided (Streamline Selection) | 80.0 [58.4, 91.9] | 59.0 [37.8, 77.3] | 20 | 0 | 10.51 | 0.04 | 624.5
Balloon (2%) | PPO (MLP) | 21.0 [ 8.7, 42.7] | 20.0 [ 8.1, 41.6] | 60 | 19 | 13.61 | 5.50 | 276.2
Balloon (2%) | PPO (DR+CBF) | 13.0 [ 4.2, 33.7] | 10.0 [ 2.8, 30.1] | 63 | 24 | 12.40 | 14.09 | 114.7
Balloon (2%) | PPO (GNN) | 19.0 [ 7.5, 40.5] | 19.0 [ 7.5, 40.5] | 81 | 0 | 13.27 | 0.01 | 405.2
Balloon (2%) | BC+PPO (GNN) | 80.0 [58.4,91.9] | 79.0 [57.3,91.3] | 20 | 0 | 10.40 | 0.00 | 590.7
Balloon (2%) | BC+PPO (GNN) + CBF | 80.0 [58.4,91.9] | 79.0 [57.3,91.3] | 20 | 0 | 10.40 | 0.00 | 591.0
Balloon (2%) | Residual GNN+PPO | 80.0 [58.4, 91.9] | 68.0 [46.2, 84.0] | 20 | 0 | 10.56 | 0.03 | 645.3
```
