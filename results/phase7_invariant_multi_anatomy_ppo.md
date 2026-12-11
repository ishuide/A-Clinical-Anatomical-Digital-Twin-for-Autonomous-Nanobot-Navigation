# Phase 7 Task 5: SE(3)-Invariant Multi-Anatomy Residual GNN+PPO

## Setup and Compute
- **Checkpoint:** `checkpoints/ppo_inv_multi_residual_gnn.pt` (best tuning update 279)
- **Policy:** `project_unit_ball(u_graph_guided + alpha * R_local_to_world @ delta_u_local)`, `alpha=0.5`, SE(3)-invariant local-frame graph observations (obs 20-D, node 8-D, edge 8-D, padded to 16 nodes / 32 edges)
- **Training anatomies:** `procedural`, `0073_H_CORO_H`, `0075_H_CORO_CAD`, `0068_H_CORO_KD`, `0070_H_CORO_KD`, `0147_H_CORO_SVGD`, `0169_H_CORO_KD`, `0170_H_CORO_KD`
- **Training seeds:** `TRAIN_SEEDS` (900 seeds), Balloon (2%) with 50% randomised flow / heart-rate / viscosity / actuation / sensing shifts
- **Checkpoint selection:** `TUNING_SEEDS` (10 seeds) x training anatomies, 80 deterministic Balloon (2%) episodes per evaluation (one outlet per seed, cycling)
- **Held-out evaluation:** `EVAL_SEEDS` (20 seeds) on `PATIENT_EVAL_MODELS` (`0066_H_CORO_H`, `0076_H_CORO_CAD`), every distal outlet; no tuning on these trees
- **Environment steps:** 1,536,000 of 1,536,000 planned
- **Training wall time:** 106.8 min, of which tuning evaluation 14.7 min; hardware: CPU (4 logical cores; 8 env workers, 4 tuning workers)
- **Held-out evaluation wall time:** 55.3 min

## Learning Curve (training anatomies; tuning success on TUNING_SEEDS)
Graph-Guided on the same 80 tuning episodes: 61.3% success (61.3% contact-free).

| Update | Env steps | Wall min | Train return (last 100) | Train success | Tuning success | Tuning safe |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2,048 | 1.6 | 102.63 | 100.0% | 61.3% | 60.0% |
| 93 | 190,464 | 14.5 | 93.29 | 53.0% | 61.3% | 60.0% |
| 186 | 380,928 | 27.4 | 97.45 | 59.0% | 61.3% | 61.3% |
| 279 | 571,392 | 40.3 | 95.42 | 54.0% | 62.5% | 57.5% |
| 372 | 761,856 | 53.2 | 83.92 | 48.0% | 61.3% | 58.8% |
| 465 | 952,320 | 66.2 | 101.20 | 56.0% | 61.3% | 61.3% |
| 558 | 1,142,784 | 79.0 | 96.54 | 55.0% | 61.3% | 60.0% |
| 651 | 1,333,248 | 91.8 | 90.09 | 53.0% | 60.0% | 60.0% |
| 744 | 1,523,712 | 104.6 | 84.01 | 46.0% | 61.3% | 60.0% |
| 750 | 1,536,000 | 106.7 | 88.47 | 48.0% | 61.3% | 60.0% |

## Held-Out Patients, Pooled (Wilson 95% CIs at n_eff = 20 seeds, seeds clustered across trees)
```text
Scenario                   Planner                              Success % [95% CI]     Safe % [95% CI]        Wrong  T/O  Time s Contact % MinClr um
----------------------------------------------------------------------------------------------------------------------------------------------------
Balloon (2%)               Passive Drift                         13.3 [ 4.4, 34.1]    11.7 [ 3.6, 32.1]     160   48   21.59      4.80     260.9
Balloon (2%)               Graph-Guided (Streamline Selection)   40.4 [22.2, 61.7]    40.0 [21.9, 61.3]      56   87   15.93      0.00     489.7
Balloon (2%)               Residual GNN+PPO (procedural, zero-shot)  40.8 [22.5, 62.1]    40.4 [22.2, 61.7]      55   87   15.88      0.00     491.9
Balloon (2%)               Inv. Multi-Anatomy Residual GNN+PPO   34.2 [17.5, 55.9]    32.1 [16.0, 53.9]      70   88   17.31      0.00     484.7
Balloon (2%)               Inv. Multi-Anatomy Residual GNN+PPO + CBF  34.2 [17.5, 55.9]    32.1 [16.0, 53.9]      70   88   17.31      0.00     484.7
Balloon + shifts           Passive Drift                         14.2 [ 4.8, 35.1]    10.8 [ 3.2, 31.1]     170   36   20.19      7.99     239.7
Balloon + shifts           Graph-Guided (Streamline Selection)   28.3 [13.4, 50.2]    28.3 [13.4, 50.2]     154   18   19.01      0.00     478.6
Balloon + shifts           Residual GNN+PPO (procedural, zero-shot)  29.2 [14.0, 51.1]    29.2 [14.0, 51.1]     160   10   18.71      0.00     471.0
Balloon + shifts           Inv. Multi-Anatomy Residual GNN+PPO   26.2 [12.0, 48.1]    25.8 [11.7, 47.7]     154   23   20.05      0.00     463.5
Balloon + shifts           Inv. Multi-Anatomy Residual GNN+PPO + CBF  25.8 [11.7, 47.7]    25.4 [11.5, 47.3]     154   24   19.96      0.00     469.9
```

### Paired Differences (Student-t 95% CI over 20 seeds)
- **Balloon (2%) | Graph-Guided (Streamline Selection)** vs Passive Drift: `+27.1 pp [+21.7, +32.4]`
- **Balloon (2%) | Residual GNN+PPO (procedural, zero-shot)** vs Passive Drift: `+27.5 pp [+21.3, +33.7]` | vs Graph-Guided: `+0.4 pp [-1.6, +2.4]`
- **Balloon (2%) | Inv. Multi-Anatomy Residual GNN+PPO** vs Passive Drift: `+20.8 pp [+15.0, +26.7]` | vs Graph-Guided: `-6.2 pp [-9.3, -3.2]`
- **Balloon (2%) | Inv. Multi-Anatomy Residual GNN+PPO + CBF** vs Passive Drift: `+20.8 pp [+15.0, +26.7]` | vs Graph-Guided: `-6.2 pp [-9.3, -3.2]`
- **Balloon + shifts | Graph-Guided (Streamline Selection)** vs Passive Drift: `+14.2 pp [+7.7, +20.6]`
- **Balloon + shifts | Residual GNN+PPO (procedural, zero-shot)** vs Passive Drift: `+15.0 pp [+8.2, +21.8]` | vs Graph-Guided: `+0.8 pp [-0.4, +2.0]`
- **Balloon + shifts | Inv. Multi-Anatomy Residual GNN+PPO** vs Passive Drift: `+12.1 pp [+5.3, +18.8]` | vs Graph-Guided: `-2.1 pp [-4.9, +0.7]`
- **Balloon + shifts | Inv. Multi-Anatomy Residual GNN+PPO + CBF** vs Passive Drift: `+11.7 pp [+4.9, +18.4]` | vs Graph-Guided: `-2.5 pp [-5.4, +0.4]`

## Per Held-Out Tree (Success % [Wilson 95% CI, n_eff = 20 seeds])
| Model | Scenario | Passive Drift | Graph-Guided (Streamline Selection) | Residual GNN+PPO (procedural, zero-shot) | Inv. Multi-Anatomy Residual GNN+PPO | Inv. Multi-Anatomy Residual GNN+PPO + CBF | Worker Time |
|---|---|---|---|---|---|---|---:|
| `0066_H_CORO_H` | Balloon (2%) | 16.7% [6.1, 37.9] | 59.2% [37.9, 77.5] | 60.8% [39.4, 78.8] | 47.5% [27.9, 68.0] | 47.5% [27.9, 68.0] | 3102s |
| `0066_H_CORO_H` | Balloon + shifts | 16.7% [6.1, 37.9] | 38.3% [20.6, 59.8] | 40.0% [21.9, 61.3] | 34.2% [17.5, 55.9] | 34.2% [17.5, 55.9] | 3102s |
| `0076_H_CORO_CAD` | Balloon (2%) | 10.0% [2.8, 30.1] | 21.7% [9.1, 43.4] | 20.8% [8.6, 42.5] | 20.8% [8.6, 42.5] | 20.8% [8.6, 42.5] | 3304s |
| `0076_H_CORO_CAD` | Balloon + shifts | 11.7% [3.6, 32.1] | 18.3% [7.1, 39.8] | 18.3% [7.1, 39.8] | 18.3% [7.1, 39.8] | 17.5% [6.6, 38.9] | 3304s |

### Outcome Breakdown (pooled)
- **Balloon (2%) | Passive Drift**: success=32, wrong_outlet=160, exited_inlet=0, timeout=48, contact_frac=4.80%, cbf_uncertified=0
- **Balloon (2%) | Graph-Guided (Streamline Selection)**: success=97, wrong_outlet=56, exited_inlet=0, timeout=87, contact_frac=0.00%, cbf_uncertified=0
- **Balloon (2%) | Residual GNN+PPO (procedural, zero-shot)**: success=98, wrong_outlet=55, exited_inlet=0, timeout=87, contact_frac=0.00%, cbf_uncertified=0
- **Balloon (2%) | Inv. Multi-Anatomy Residual GNN+PPO**: success=82, wrong_outlet=70, exited_inlet=0, timeout=88, contact_frac=0.00%, cbf_uncertified=0
- **Balloon (2%) | Inv. Multi-Anatomy Residual GNN+PPO + CBF**: success=82, wrong_outlet=70, exited_inlet=0, timeout=88, contact_frac=0.00%, cbf_uncertified=0
- **Balloon + shifts | Passive Drift**: success=34, wrong_outlet=170, exited_inlet=0, timeout=36, contact_frac=7.99%, cbf_uncertified=0
- **Balloon + shifts | Graph-Guided (Streamline Selection)**: success=68, wrong_outlet=154, exited_inlet=0, timeout=18, contact_frac=0.00%, cbf_uncertified=0
- **Balloon + shifts | Residual GNN+PPO (procedural, zero-shot)**: success=70, wrong_outlet=160, exited_inlet=0, timeout=10, contact_frac=0.00%, cbf_uncertified=0
- **Balloon + shifts | Inv. Multi-Anatomy Residual GNN+PPO**: success=63, wrong_outlet=154, exited_inlet=0, timeout=23, contact_frac=0.00%, cbf_uncertified=0
- **Balloon + shifts | Inv. Multi-Anatomy Residual GNN+PPO + CBF**: success=62, wrong_outlet=154, exited_inlet=0, timeout=24, contact_frac=0.00%, cbf_uncertified=0
