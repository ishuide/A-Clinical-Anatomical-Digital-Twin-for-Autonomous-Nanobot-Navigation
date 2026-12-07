# Phase 5 Stage 3A: Vectorized MLP-PPO Baseline

## Training Compute & Setup
- **Checkpoint:** `checkpoints/ppo_mlp_balloon.pt`
- **Hardware:** NVIDIA GeForce RTX 4050 Laptop GPU
- **Vectorization:** `AsyncVectorEnv(8)` (`OPENBLAS_NUM_THREADS=1`, PyTorch in main process only)
- **Training seeds:** `TUNING_SEEDS` (`0..9`, 10 seeds, strictly disjoint from `EVAL_SEEDS`)
- **Total environment steps:** 409,600
- **Wall time:** 321.69 s (5.36 min)
- **Regime:** Balloon occlusion (`flow_scale=0.02`), 5 distal targets

## Learning Curve (TUNING_SEEDS)
| Steps | Mean Return (last 50) | Train Success % (last 50) |
|---:|---:|---:|
| 2,048 | 0.00 | 0.0% |
| 40,960 | 8.38 | 22.0% |
| 81,920 | 19.39 | 20.0% |
| 122,880 | 14.25 | 16.0% |
| 163,840 | 16.34 | 12.0% |
| 204,800 | 23.43 | 10.0% |
| 245,760 | 41.79 | 22.0% |
| 286,720 | 47.50 | 24.0% |
| 327,680 | 50.04 | 20.0% |
| 368,640 | 39.68 | 14.0% |
| 409,600 | 28.20 | 16.0% |

## Evaluation on Disjoint EVAL_SEEDS (1000..1019, 100 episodes/planner)
```text
Scenario                   Planner                              Success % [95% CI]     Safe % [95% CI]        Wrong  T/O  Time s Contact % MinClr um
----------------------------------------------------------------------------------------------------------------------------------------------------
Balloon (2%)               Passive Drift                         11.0 [ 3.2, 31.3]     8.0 [ 1.9, 27.6]      44   45   14.67      8.60     227.3
Balloon (2%)               Graph-Guided (Streamline Selection)   80.0 [58.4, 91.9]    63.0 [41.4, 80.4]      20    0   10.52      0.03     631.1
Balloon (2%)               PPO (MLP)                             22.0 [ 9.3, 43.7]    22.0 [ 9.3, 43.7]      59   19   13.42      5.66     280.3
Balloon (2%)               PPO (MLP) + CBF                       22.0 [ 9.3, 43.7]    22.0 [ 9.3, 43.7]      78    0   13.42      0.00     290.2
```

### Paired Difference vs. Passive Drift (Student-t 95% CI, n_eff = 20 seeds)
- **Graph-Guided (Streamline Selection)** vs Passive Drift: `Delta success = +69.0 pp [+59.7, +78.3]`
- **PPO (MLP)** vs Passive Drift: `Delta success = +11.0 pp [+4.6, +17.4]`
- **PPO (MLP) + CBF** vs Passive Drift: `Delta success = +11.0 pp [+4.6, +17.4]`

### Outcome Breakdown
- **Passive Drift**: success=11, wrong_outlet=44, exited_inlet=0, timeout=45, contact_frac=8.60%, cbf_uncertified=0
- **Graph-Guided (Streamline Selection)**: success=80, wrong_outlet=20, exited_inlet=0, timeout=0, contact_frac=0.03%, cbf_uncertified=0
- **PPO (MLP)**: success=22, wrong_outlet=59, exited_inlet=0, timeout=19, contact_frac=5.66%, cbf_uncertified=0
- **PPO (MLP) + CBF**: success=22, wrong_outlet=78, exited_inlet=0, timeout=0, contact_frac=0.00%, cbf_uncertified=0
