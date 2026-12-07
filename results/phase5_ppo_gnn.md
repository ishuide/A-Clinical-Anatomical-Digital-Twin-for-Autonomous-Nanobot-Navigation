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
Balloon (2%)               Passive Drift                         11.0 [ 3.2, 31.3]     8.0 [ 1.9, 27.6]      44   45   14.67      8.60     227.3
Balloon (2%)               Graph-Guided (Streamline Selection)   80.0 [58.4, 91.9]    63.0 [41.4, 80.4]      20    0   10.52      0.03     631.1
Balloon (2%)               PPO (GNN)                             19.0 [ 7.5, 40.5]    19.0 [ 7.5, 40.5]      81    0   13.29      0.00     405.3
Balloon (2%)               PPO (GNN) + CBF                       19.0 [ 7.5, 40.5]    19.0 [ 7.5, 40.5]      81    0   13.27      0.00     405.5
```

### Paired Difference vs. Passive Drift (Student-t 95% CI, n_eff = 20 seeds)
- **Graph-Guided (Streamline Selection)** vs Passive Drift: `Delta success = +69.0 pp [+59.7, +78.3]`
- **PPO (GNN)** vs Passive Drift: `Delta success = +8.0 pp [+2.4, +13.6]`
- **PPO (GNN) + CBF** vs Passive Drift: `Delta success = +8.0 pp [+2.4, +13.6]`

### Outcome Breakdown
- **Passive Drift**: success=11, wrong_outlet=44, exited_inlet=0, timeout=45, contact_frac=8.60%, cbf_uncertified=0
- **Graph-Guided (Streamline Selection)**: success=80, wrong_outlet=20, exited_inlet=0, timeout=0, contact_frac=0.03%, cbf_uncertified=0
- **PPO (GNN)**: success=19, wrong_outlet=81, exited_inlet=0, timeout=0, contact_frac=0.00%, cbf_uncertified=0
- **PPO (GNN) + CBF**: success=19, wrong_outlet=81, exited_inlet=0, timeout=0, contact_frac=0.00%, cbf_uncertified=0
