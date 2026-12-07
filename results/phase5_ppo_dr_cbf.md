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
Balloon (2%)               Passive Drift                         12.0 [ 3.7, 32.5]     9.0 [ 2.4, 28.9]      48   40   15.90      9.33     228.3
Balloon (2%)               Graph-Guided (Streamline Selection)   80.0 [58.4, 91.9]    59.0 [37.8, 77.3]      20    0   10.51      0.04     624.5
Balloon (2%)               Risk-Aware Graph + CBF                80.0 [58.4, 91.9]    59.0 [37.8, 77.3]      20    0   10.51      0.04     624.5
Balloon (2%)               PPO (DR+CBF)                          13.0 [ 4.2, 33.7]    10.0 [ 2.8, 30.1]      63   24   12.40     14.09     114.7
Balloon (2%)               PPO (DR+CBF) + CBF                    12.0 [ 3.7, 32.5]    12.0 [ 3.7, 32.5]      66   22   12.08      0.00     145.5
Balloon + shifts           Passive Drift                         11.0 [ 3.2, 31.3]    10.0 [ 2.8, 30.1]      44   45   14.78      7.25     228.0
Balloon + shifts           Graph-Guided (Streamline Selection)   70.0 [48.1, 85.5]    61.0 [39.6, 78.9]      30    0   11.64      0.02     626.4
Balloon + shifts           Risk-Aware Graph + CBF                70.0 [48.1, 85.5]    61.0 [39.6, 78.9]      30    0   11.64      0.02     627.0
Balloon + shifts           PPO (DR+CBF)                          16.0 [ 5.8, 37.2]    16.0 [ 5.8, 37.2]      78    6   13.41      0.83     331.6
Balloon + shifts           PPO (DR+CBF) + CBF                    16.0 [ 5.8, 37.2]    16.0 [ 5.8, 37.2]      84    0   12.68      0.00     414.8
```

### Paired Difference vs. Passive Drift (Student-t 95% CI, n_eff = 20 seeds)
- **Balloon (2%) | Graph-Guided (Streamline Selection)** vs Passive Drift: `Delta success = +68.0 pp [+58.2, +77.8]`
- **Balloon (2%) | Risk-Aware Graph + CBF** vs Passive Drift: `Delta success = +68.0 pp [+58.2, +77.8]`
- **Balloon (2%) | PPO (DR+CBF)** vs Passive Drift: `Delta success = +1.0 pp [-6.7, +8.7]`
- **Balloon (2%) | PPO (DR+CBF) + CBF** vs Passive Drift: `Delta success = -0.0 pp [-7.4, +7.4]`
- **Balloon + shifts | Graph-Guided (Streamline Selection)** vs Passive Drift: `Delta success = +59.0 pp [+49.7, +68.3]`
- **Balloon + shifts | Risk-Aware Graph + CBF** vs Passive Drift: `Delta success = +59.0 pp [+49.7, +68.3]`
- **Balloon + shifts | PPO (DR+CBF)** vs Passive Drift: `Delta success = +5.0 pp [-1.7, +11.7]`
- **Balloon + shifts | PPO (DR+CBF) + CBF** vs Passive Drift: `Delta success = +5.0 pp [-1.7, +11.7]`

### Outcome Breakdown
- **Balloon (2%) | Passive Drift**: success=12, wrong_outlet=48, exited_inlet=0, timeout=40, contact_frac=9.33%, cbf_uncertified=0
- **Balloon (2%) | Graph-Guided (Streamline Selection)**: success=80, wrong_outlet=20, exited_inlet=0, timeout=0, contact_frac=0.04%, cbf_uncertified=0
- **Balloon (2%) | Risk-Aware Graph + CBF**: success=80, wrong_outlet=20, exited_inlet=0, timeout=0, contact_frac=0.04%, cbf_uncertified=0
- **Balloon (2%) | PPO (DR+CBF)**: success=13, wrong_outlet=63, exited_inlet=0, timeout=24, contact_frac=14.09%, cbf_uncertified=0
- **Balloon (2%) | PPO (DR+CBF) + CBF**: success=12, wrong_outlet=66, exited_inlet=0, timeout=22, contact_frac=0.00%, cbf_uncertified=0
- **Balloon + shifts | Passive Drift**: success=11, wrong_outlet=44, exited_inlet=0, timeout=45, contact_frac=7.25%, cbf_uncertified=0
- **Balloon + shifts | Graph-Guided (Streamline Selection)**: success=70, wrong_outlet=30, exited_inlet=0, timeout=0, contact_frac=0.02%, cbf_uncertified=0
- **Balloon + shifts | Risk-Aware Graph + CBF**: success=70, wrong_outlet=30, exited_inlet=0, timeout=0, contact_frac=0.02%, cbf_uncertified=0
- **Balloon + shifts | PPO (DR+CBF)**: success=16, wrong_outlet=78, exited_inlet=0, timeout=6, contact_frac=0.83%, cbf_uncertified=0
- **Balloon + shifts | PPO (DR+CBF) + CBF**: success=16, wrong_outlet=84, exited_inlet=0, timeout=0, contact_frac=0.00%, cbf_uncertified=0
