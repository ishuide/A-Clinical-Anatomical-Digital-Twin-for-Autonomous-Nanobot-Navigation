# Phase 5 Stage 3B: Domain-Randomized + CBF-Guided MLP-PPO

## Training Compute & Setup
- **Checkpoint:** `checkpoints/ppo_dr_cbf_balloon.pt`
- **Hardware:** NVIDIA GeForce RTX 4050 Laptop GPU
- **Vectorization:** `AsyncVectorEnv(8)` (`OPENBLAS_NUM_THREADS=1`, PyTorch in main process only)
- **Training seeds:** `TUNING_SEEDS` (`0..9`, 10 seeds, strictly disjoint from `EVAL_SEEDS`)
- **Total environment steps:** 409,600
- **Wall time:** 343.59 s (5.73 min)
- **Training regime:** Domain-randomized `DistributionShiftConfig` + CBF-filtered rollouts + clearance shaping

## Evaluation on Disjoint EVAL_SEEDS (1000..1019, 100 episodes/planner/scenario)
```text
Scenario                   Planner                              Success % [95% CI]     Safe % [95% CI]        Wrong  T/O  Time s Contact % MinClr um
----------------------------------------------------------------------------------------------------------------------------------------------------
Balloon (2%)               Passive Drift                         11.0 [ 3.2, 31.3]     8.0 [ 1.9, 27.6]      44   45   14.67      8.60     227.3
Balloon (2%)               Graph-Guided (Streamline Selection)   80.0 [58.4, 91.9]    63.0 [41.4, 80.4]      20    0   10.52      0.03     631.1
Balloon (2%)               Risk-Aware Graph + CBF                80.0 [58.4, 91.9]    63.0 [41.4, 80.4]      20    0   10.52      0.03     631.1
Balloon (2%)               PPO (DR+CBF)                          16.0 [ 5.8, 37.2]    14.0 [ 4.7, 34.9]      59   25   14.40     14.11     118.1
Balloon (2%)               PPO (DR+CBF) + CBF                    15.0 [ 5.2, 36.0]    15.0 [ 5.2, 36.0]      63   22   14.08      0.00     147.4
Balloon + shifts           Passive Drift                         13.0 [ 4.2, 33.7]    11.0 [ 3.2, 31.3]      52   35   16.34      7.34     240.6
Balloon + shifts           Graph-Guided (Streamline Selection)   70.0 [48.1, 85.5]    61.0 [39.6, 78.9]      30    0   11.62      0.02     630.2
Balloon + shifts           Risk-Aware Graph + CBF                70.0 [48.1, 85.5]    61.0 [39.6, 78.9]      30    0   11.64      0.02     630.9
Balloon + shifts           PPO (DR+CBF)                          16.0 [ 5.8, 37.2]    16.0 [ 5.8, 37.2]      78    6   13.68      0.75     331.1
Balloon + shifts           PPO (DR+CBF) + CBF                    16.0 [ 5.8, 37.2]    16.0 [ 5.8, 37.2]      84    0   13.01      0.00     411.9
```

### Paired Difference vs. Passive Drift (Student-t 95% CI, n_eff = 20 seeds)
- **Balloon (2%) | Graph-Guided (Streamline Selection)** vs Passive Drift: `Delta success = +69.0 pp [+59.7, +78.3]`
- **Balloon (2%) | Risk-Aware Graph + CBF** vs Passive Drift: `Delta success = +69.0 pp [+59.7, +78.3]`
- **Balloon (2%) | PPO (DR+CBF)** vs Passive Drift: `Delta success = +5.0 pp [-1.0, +11.0]`
- **Balloon (2%) | PPO (DR+CBF) + CBF** vs Passive Drift: `Delta success = +4.0 pp [-1.8, +9.8]`
- **Balloon + shifts | Graph-Guided (Streamline Selection)** vs Passive Drift: `Delta success = +57.0 pp [+47.3, +66.7]`
- **Balloon + shifts | Risk-Aware Graph + CBF** vs Passive Drift: `Delta success = +57.0 pp [+47.3, +66.7]`
- **Balloon + shifts | PPO (DR+CBF)** vs Passive Drift: `Delta success = +3.0 pp [-4.0, +10.0]`
- **Balloon + shifts | PPO (DR+CBF) + CBF** vs Passive Drift: `Delta success = +3.0 pp [-4.0, +10.0]`

### Outcome Breakdown
- **Balloon (2%) | Passive Drift**: success=11, wrong_outlet=44, exited_inlet=0, timeout=45, contact_frac=8.60%, cbf_uncertified=0
- **Balloon (2%) | Graph-Guided (Streamline Selection)**: success=80, wrong_outlet=20, exited_inlet=0, timeout=0, contact_frac=0.03%, cbf_uncertified=0
- **Balloon (2%) | Risk-Aware Graph + CBF**: success=80, wrong_outlet=20, exited_inlet=0, timeout=0, contact_frac=0.03%, cbf_uncertified=0
- **Balloon (2%) | PPO (DR+CBF)**: success=16, wrong_outlet=59, exited_inlet=0, timeout=25, contact_frac=14.11%, cbf_uncertified=0
- **Balloon (2%) | PPO (DR+CBF) + CBF**: success=15, wrong_outlet=63, exited_inlet=0, timeout=22, contact_frac=0.00%, cbf_uncertified=0
- **Balloon + shifts | Passive Drift**: success=13, wrong_outlet=52, exited_inlet=0, timeout=35, contact_frac=7.34%, cbf_uncertified=0
- **Balloon + shifts | Graph-Guided (Streamline Selection)**: success=70, wrong_outlet=30, exited_inlet=0, timeout=0, contact_frac=0.02%, cbf_uncertified=0
- **Balloon + shifts | Risk-Aware Graph + CBF**: success=70, wrong_outlet=30, exited_inlet=0, timeout=0, contact_frac=0.02%, cbf_uncertified=0
- **Balloon + shifts | PPO (DR+CBF)**: success=16, wrong_outlet=78, exited_inlet=0, timeout=6, contact_frac=0.75%, cbf_uncertified=0
- **Balloon + shifts | PPO (DR+CBF) + CBF**: success=16, wrong_outlet=84, exited_inlet=0, timeout=0, contact_frac=0.00%, cbf_uncertified=0
