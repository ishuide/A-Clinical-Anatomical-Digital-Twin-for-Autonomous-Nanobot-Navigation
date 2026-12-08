# Patient-Derived SimVascular VMR Coronary Benchmark (`0066_H_CORO_H`)

## Setup
- **Anatomy:** `anatomy='patient_vmr'` ([`exported_assets/patient_vmr_coronary_topology.json`](../exported_assets/patient_vmr_coronary_topology.json), 12 nodes, 11 edges, 6 distal outlets)
- **Outlets (6):** `lad_dist_tip, d1_tip, d2_tip, lcx_dist_tip, om1_tip, om2_tip`
- **Seeds:** `EVAL_SEEDS` (`1000..1019`, 20 seeds -> 120 episodes/cell, `n_eff = 20`)
- **Wall time:** 2657.63 s (44.29 min)
- **RL Transfer:** Zero-shot evaluation of checkpoints trained on procedural `TRAIN_SEEDS` (no fine-tuning on patient anatomy)

## Summary Table (Wilson 95% CIs at n_eff = 20 seeds)
```text
Scenario                   Planner                              Success % [95% CI]     Safe % [95% CI]        Wrong  T/O  Time s Contact % MinClr um
----------------------------------------------------------------------------------------------------------------------------------------------------
Rest (100%)                Passive Drift                         16.7 [ 6.1, 37.9]     1.7 [ 0.1, 18.8]     100    0    0.50     16.93       1.4
Rest (100%)                Flow-Aware Potential Field            15.8 [ 5.7, 37.0]     0.0 [ 0.0, 16.1]     101    0    0.52     19.98       3.8
Rest (100%)                Flow-Aware Potential Field + CBF      16.7 [ 6.1, 37.9]     0.8 [ 0.0, 17.5]     100    0    0.47     14.53       2.6
Rest (100%)                Graph-Guided (Streamline Selection)   18.3 [ 7.1, 39.8]     1.7 [ 0.1, 18.8]      98    0    0.46     15.85       6.0
Rest (100%)                Risk-Aware Graph + CBF                18.3 [ 7.1, 39.8]     0.8 [ 0.0, 17.5]      98    0    0.43     17.89       4.2
Rest (100%)                Residual GNN+PPO                      17.5 [ 6.6, 38.9]     0.8 [ 0.0, 17.5]      99    0    0.45     18.16       6.9
Rest (100%)                Residual GNN+PPO + CBF                19.2 [ 7.6, 40.7]     0.0 [ 0.0, 16.1]      97    0    0.43     17.21       2.7
Rest (100%)                BC+PPO (GNN)                          15.8 [ 5.7, 37.0]     1.7 [ 0.1, 18.8]     101    0    0.45     17.40      10.7
Rest (100%)                BC+PPO (GNN) + CBF                    16.7 [ 6.1, 37.9]     2.5 [ 0.3, 20.0]     100    0    0.43     15.06      14.5
Balloon (2%)               Passive Drift                         16.7 [ 6.1, 37.9]    12.5 [ 4.0, 33.1]     100    0   15.42      2.34     283.6
Balloon (2%)               Flow-Aware Potential Field             0.0 [ 0.0, 16.1]     0.0 [ 0.0, 16.1]      14  106     nan     48.30      13.8
Balloon (2%)               Flow-Aware Potential Field + CBF       1.7 [ 0.1, 18.8]     1.7 [ 0.1, 18.8]      30   88   28.10      0.03      59.2
Balloon (2%)               Graph-Guided (Streamline Selection)   32.5 [16.3, 54.3]    32.5 [16.3, 54.3]      81    0   14.86      0.01     487.7
Balloon (2%)               Risk-Aware Graph + CBF                32.5 [16.3, 54.3]    32.5 [16.3, 54.3]      81    0   14.86      0.01     487.7
Balloon (2%)               Residual GNN+PPO                      31.7 [15.7, 53.5]    31.7 [15.7, 53.5]      82    0   14.89      0.02     475.1
Balloon (2%)               Residual GNN+PPO + CBF                31.7 [15.7, 53.5]    31.7 [15.7, 53.5]      82    0   14.89      0.02     475.1
Balloon (2%)               BC+PPO (GNN)                          14.2 [ 4.8, 35.1]     8.3 [ 2.1, 28.0]      91   12    8.03      7.79     105.1
Balloon (2%)               BC+PPO (GNN) + CBF                    14.2 [ 4.8, 35.1]     8.3 [ 2.1, 28.0]      91   12    8.01      0.24     110.9
Balloon + shifts           Passive Drift                         16.7 [ 6.1, 37.9]    13.3 [ 4.4, 34.1]     100    0   16.48      2.29     287.9
Balloon + shifts           Flow-Aware Potential Field             0.0 [ 0.0, 16.1]     0.0 [ 0.0, 16.1]      26   94     nan     43.18      53.6
Balloon + shifts           Flow-Aware Potential Field + CBF      16.7 [ 6.1, 37.9]    16.7 [ 6.1, 37.9]     100    0   23.53      0.04     231.9
Balloon + shifts           Graph-Guided (Streamline Selection)   25.0 [11.2, 46.9]    25.0 [11.2, 46.9]      90    0   15.80      0.02     489.3
Balloon + shifts           Risk-Aware Graph + CBF                25.0 [11.2, 46.9]    25.0 [11.2, 46.9]      90    0   15.80      0.02     489.3
Balloon + shifts           Residual GNN+PPO                      27.5 [12.8, 49.4]    26.7 [12.3, 48.6]      87    0   15.47      0.01     479.2
Balloon + shifts           Residual GNN+PPO + CBF                27.5 [12.8, 49.4]    26.7 [12.3, 48.6]      87    0   15.47      0.01     480.7
Balloon + shifts           BC+PPO (GNN)                          20.0 [ 8.1, 41.6]    11.7 [ 3.6, 32.1]      96    0   12.87      6.95     128.7
Balloon + shifts           BC+PPO (GNN) + CBF                    20.0 [ 8.1, 41.6]    11.7 [ 3.6, 32.1]      96    0   11.70      0.39     158.5
```

### Paired Differences (Student-t 95% CI, n_eff = 20 seeds)
- **Rest (100%) | Flow-Aware Potential Field** vs Passive Drift: `-0.8 pp [-2.6, +0.9]`
- **Rest (100%) | Flow-Aware Potential Field + CBF** vs Passive Drift: `+0.0 pp [+0.0, +0.0]`
- **Rest (100%) | Graph-Guided (Streamline Selection)** vs Passive Drift: `+1.7 pp [-2.6, +6.0]`
- **Rest (100%) | Risk-Aware Graph + CBF** vs Passive Drift: `+1.7 pp [-0.7, +4.1]`
- **Rest (100%) | Residual GNN+PPO** vs Passive Drift: `+0.8 pp [-2.2, +3.9]` | vs Graph-Guided: `-0.8 pp [-3.9, +2.2]`
- **Rest (100%) | Residual GNN+PPO + CBF** vs Passive Drift: `+2.5 pp [-1.3, +6.3]` | vs Graph-Guided: `+0.8 pp [-0.9, +2.6]`
- **Rest (100%) | BC+PPO (GNN)** vs Passive Drift: `-0.8 pp [-2.6, +0.9]` | vs Graph-Guided: `-2.5 pp [-7.1, +2.1]`
- **Rest (100%) | BC+PPO (GNN) + CBF** vs Passive Drift: `+0.0 pp [+0.0, +0.0]` | vs Graph-Guided: `-1.7 pp [-6.0, +2.6]`
- **Balloon (2%) | Flow-Aware Potential Field** vs Passive Drift: `-16.7 pp [-16.7, -16.7]`
- **Balloon (2%) | Flow-Aware Potential Field + CBF** vs Passive Drift: `-15.0 pp [-17.4, -12.6]`
- **Balloon (2%) | Graph-Guided (Streamline Selection)** vs Passive Drift: `+15.8 pp [+8.9, +22.8]`
- **Balloon (2%) | Risk-Aware Graph + CBF** vs Passive Drift: `+15.8 pp [+8.9, +22.8]`
- **Balloon (2%) | Residual GNN+PPO** vs Passive Drift: `+15.0 pp [+8.9, +21.1]` | vs Graph-Guided: `-0.8 pp [-4.8, +3.1]`
- **Balloon (2%) | Residual GNN+PPO + CBF** vs Passive Drift: `+15.0 pp [+8.9, +21.1]` | vs Graph-Guided: `-0.8 pp [-4.8, +3.1]`
- **Balloon (2%) | BC+PPO (GNN)** vs Passive Drift: `-2.5 pp [-9.3, +4.3]` | vs Graph-Guided: `-18.3 pp [-23.9, -12.7]`
- **Balloon (2%) | BC+PPO (GNN) + CBF** vs Passive Drift: `-2.5 pp [-9.3, +4.3]` | vs Graph-Guided: `-18.3 pp [-23.9, -12.7]`
- **Balloon + shifts | Flow-Aware Potential Field** vs Passive Drift: `-16.7 pp [-16.7, -16.7]`
- **Balloon + shifts | Flow-Aware Potential Field + CBF** vs Passive Drift: `+0.0 pp [-2.5, +2.5]`
- **Balloon + shifts | Graph-Guided (Streamline Selection)** vs Passive Drift: `+8.3 pp [+3.0, +13.7]`
- **Balloon + shifts | Risk-Aware Graph + CBF** vs Passive Drift: `+8.3 pp [+3.0, +13.7]`
- **Balloon + shifts | Residual GNN+PPO** vs Passive Drift: `+10.8 pp [+3.6, +18.1]` | vs Graph-Guided: `+2.5 pp [-0.4, +5.4]`
- **Balloon + shifts | Residual GNN+PPO + CBF** vs Passive Drift: `+10.8 pp [+3.6, +18.1]` | vs Graph-Guided: `+2.5 pp [-0.4, +5.4]`
- **Balloon + shifts | BC+PPO (GNN)** vs Passive Drift: `+3.3 pp [+0.1, +6.5]` | vs Graph-Guided: `-5.0 pp [-9.5, -0.5]`
- **Balloon + shifts | BC+PPO (GNN) + CBF** vs Passive Drift: `+3.3 pp [+0.1, +6.5]` | vs Graph-Guided: `-5.0 pp [-9.5, -0.5]`

### Outcome Breakdown
- **Rest (100%) | Passive Drift**: success=20, wrong_outlet=100, exited_inlet=0, timeout=0, contact_frac=16.93%, min_clr=1.4um, cbf_uncertified=0
- **Rest (100%) | Flow-Aware Potential Field**: success=19, wrong_outlet=101, exited_inlet=0, timeout=0, contact_frac=19.98%, min_clr=3.8um, cbf_uncertified=0
- **Rest (100%) | Flow-Aware Potential Field + CBF**: success=20, wrong_outlet=100, exited_inlet=0, timeout=0, contact_frac=14.53%, min_clr=2.6um, cbf_uncertified=0
- **Rest (100%) | Graph-Guided (Streamline Selection)**: success=22, wrong_outlet=98, exited_inlet=0, timeout=0, contact_frac=15.85%, min_clr=6.0um, cbf_uncertified=0
- **Rest (100%) | Risk-Aware Graph + CBF**: success=22, wrong_outlet=98, exited_inlet=0, timeout=0, contact_frac=17.89%, min_clr=4.2um, cbf_uncertified=0
- **Rest (100%) | Residual GNN+PPO**: success=21, wrong_outlet=99, exited_inlet=0, timeout=0, contact_frac=18.16%, min_clr=6.9um, cbf_uncertified=0
- **Rest (100%) | Residual GNN+PPO + CBF**: success=23, wrong_outlet=97, exited_inlet=0, timeout=0, contact_frac=17.21%, min_clr=2.7um, cbf_uncertified=0
- **Rest (100%) | BC+PPO (GNN)**: success=19, wrong_outlet=101, exited_inlet=0, timeout=0, contact_frac=17.40%, min_clr=10.7um, cbf_uncertified=0
- **Rest (100%) | BC+PPO (GNN) + CBF**: success=20, wrong_outlet=100, exited_inlet=0, timeout=0, contact_frac=15.06%, min_clr=14.5um, cbf_uncertified=0
- **Balloon (2%) | Passive Drift**: success=20, wrong_outlet=100, exited_inlet=0, timeout=0, contact_frac=2.34%, min_clr=283.6um, cbf_uncertified=0
- **Balloon (2%) | Flow-Aware Potential Field**: success=0, wrong_outlet=14, exited_inlet=0, timeout=106, contact_frac=48.30%, min_clr=13.8um, cbf_uncertified=0
- **Balloon (2%) | Flow-Aware Potential Field + CBF**: success=2, wrong_outlet=30, exited_inlet=0, timeout=88, contact_frac=0.03%, min_clr=59.2um, cbf_uncertified=0
- **Balloon (2%) | Graph-Guided (Streamline Selection)**: success=39, wrong_outlet=81, exited_inlet=0, timeout=0, contact_frac=0.01%, min_clr=487.7um, cbf_uncertified=0
- **Balloon (2%) | Risk-Aware Graph + CBF**: success=39, wrong_outlet=81, exited_inlet=0, timeout=0, contact_frac=0.01%, min_clr=487.7um, cbf_uncertified=0
- **Balloon (2%) | Residual GNN+PPO**: success=38, wrong_outlet=82, exited_inlet=0, timeout=0, contact_frac=0.02%, min_clr=475.1um, cbf_uncertified=0
- **Balloon (2%) | Residual GNN+PPO + CBF**: success=38, wrong_outlet=82, exited_inlet=0, timeout=0, contact_frac=0.02%, min_clr=475.1um, cbf_uncertified=0
- **Balloon (2%) | BC+PPO (GNN)**: success=17, wrong_outlet=91, exited_inlet=0, timeout=12, contact_frac=7.79%, min_clr=105.1um, cbf_uncertified=0
- **Balloon (2%) | BC+PPO (GNN) + CBF**: success=17, wrong_outlet=91, exited_inlet=0, timeout=12, contact_frac=0.24%, min_clr=110.9um, cbf_uncertified=0
- **Balloon + shifts | Passive Drift**: success=20, wrong_outlet=100, exited_inlet=0, timeout=0, contact_frac=2.29%, min_clr=287.9um, cbf_uncertified=0
- **Balloon + shifts | Flow-Aware Potential Field**: success=0, wrong_outlet=26, exited_inlet=0, timeout=94, contact_frac=43.18%, min_clr=53.6um, cbf_uncertified=0
- **Balloon + shifts | Flow-Aware Potential Field + CBF**: success=20, wrong_outlet=100, exited_inlet=0, timeout=0, contact_frac=0.04%, min_clr=231.9um, cbf_uncertified=0
- **Balloon + shifts | Graph-Guided (Streamline Selection)**: success=30, wrong_outlet=90, exited_inlet=0, timeout=0, contact_frac=0.02%, min_clr=489.3um, cbf_uncertified=0
- **Balloon + shifts | Risk-Aware Graph + CBF**: success=30, wrong_outlet=90, exited_inlet=0, timeout=0, contact_frac=0.02%, min_clr=489.3um, cbf_uncertified=0
- **Balloon + shifts | Residual GNN+PPO**: success=33, wrong_outlet=87, exited_inlet=0, timeout=0, contact_frac=0.01%, min_clr=479.2um, cbf_uncertified=0
- **Balloon + shifts | Residual GNN+PPO + CBF**: success=33, wrong_outlet=87, exited_inlet=0, timeout=0, contact_frac=0.01%, min_clr=480.7um, cbf_uncertified=0
- **Balloon + shifts | BC+PPO (GNN)**: success=24, wrong_outlet=96, exited_inlet=0, timeout=0, contact_frac=6.95%, min_clr=128.7um, cbf_uncertified=0
- **Balloon + shifts | BC+PPO (GNN) + CBF**: success=24, wrong_outlet=96, exited_inlet=0, timeout=0, contact_frac=0.39%, min_clr=158.5um, cbf_uncertified=0
