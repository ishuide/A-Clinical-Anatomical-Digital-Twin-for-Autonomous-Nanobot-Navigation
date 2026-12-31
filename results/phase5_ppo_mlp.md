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
Balloon (2%)               Passive Drift                         12.0 [ 3.7, 32.5]     9.0 [ 2.4, 28.9]      48   40   15.90      9.33     228.3
Balloon (2%)               Graph-Guided (Streamline Selection)   80.0 [58.4, 91.9]    59.0 [37.8, 77.3]      20    0   10.51      0.04     624.5
Balloon (2%)               PPO (MLP)                             21.0 [ 8.7, 42.7]    20.0 [ 8.1, 41.6]      60   19   13.61      5.50     276.2
Balloon (2%)               PPO (MLP) + CBF                       21.0 [ 8.7, 42.7]    20.0 [ 8.1, 41.6]      79    0   13.61      0.00     286.0
```

### Paired Difference vs. Passive Drift (Student-t 95% CI, n_eff = 20 seeds)
- **Graph-Guided (Streamline Selection)** vs Passive Drift: `Delta success = +68.0 pp [+58.2, +77.8]`
- **PPO (MLP)** vs Passive Drift: `Delta success = +9.0 pp [+1.9, +16.1]`
- **PPO (MLP) + CBF** vs Passive Drift: `Delta success = +9.0 pp [+1.9, +16.1]`

### Outcome Breakdown
- **Passive Drift**: success=12, wrong_outlet=48, exited_inlet=0, timeout=40, contact_frac=9.33%, cbf_uncertified=0
- **Graph-Guided (Streamline Selection)**: success=80, wrong_outlet=20, exited_inlet=0, timeout=0, contact_frac=0.04%, cbf_uncertified=0
- **PPO (MLP)**: success=21, wrong_outlet=60, exited_inlet=0, timeout=19, contact_frac=5.50%, cbf_uncertified=0
- **PPO (MLP) + CBF**: success=21, wrong_outlet=79, exited_inlet=0, timeout=0, contact_frac=0.00%, cbf_uncertified=0
