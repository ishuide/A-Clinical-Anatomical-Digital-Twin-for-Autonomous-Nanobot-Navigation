# Patient-Derived SimVascular VMR Coronary Benchmark (`0066_H_CORO_H`)

## Setup
- **Anatomy:** `anatomy='patient_vmr'` ([`exported_assets/patient_vmr_coronary_topology.json`](../exported_assets/patient_vmr_coronary_topology.json), 12 nodes, 11 edges, 6 distal outlets)
- **Outlets (6):** `lad_dist_tip, d1_tip, d2_tip, lcx_dist_tip, om1_tip, om2_tip`
- **Seeds:** `EVAL_SEEDS` (`1000..1019`, 20 seeds -> 120 episodes/cell, `n_eff = 20`)
- **Wall time:** 3761.56 s (62.69 min)
- **RL Transfer:** Zero-shot evaluation of checkpoints trained on procedural `TRAIN_SEEDS` (no fine-tuning on patient anatomy)

## Summary Table (Wilson 95% CIs at n_eff = 20 seeds)
```text
Scenario                   Planner                              Success % [95% CI]     Safe % [95% CI]        Wrong  T/O  Time s Contact % MinClr um
----------------------------------------------------------------------------------------------------------------------------------------------------
Rest (100%)                Passive Drift                         16.7 [ 6.1, 37.9]     1.7 [ 0.1, 18.8]     100    0    0.67     18.12       5.2
Rest (100%)                Flow-Aware Potential Field            15.8 [ 5.7, 37.0]     0.8 [ 0.0, 17.5]     101    0    0.60     14.03       8.5
Rest (100%)                Flow-Aware Potential Field + CBF      16.7 [ 6.1, 37.9]     1.7 [ 0.1, 18.8]     100    0    0.58      9.95       8.0
Rest (100%)                Graph-Guided (Streamline Selection)   18.3 [ 7.1, 39.8]     1.7 [ 0.1, 18.8]      98    0    0.53      9.32      11.6
Rest (100%)                Risk-Aware Graph + CBF                18.3 [ 7.1, 39.8]     3.3 [ 0.4, 21.3]      98    0    0.52      6.87      12.6
Rest (100%)                Residual GNN+PPO                      17.5 [ 6.6, 38.9]     2.5 [ 0.3, 20.0]      99    0    0.52     11.99      10.6
Rest (100%)                Residual GNN+PPO + CBF                18.3 [ 7.1, 39.8]     1.7 [ 0.1, 18.8]      98    0    0.53      8.41      10.1
Rest (100%)                BC+PPO (GNN)                          16.7 [ 6.1, 37.9]     0.8 [ 0.0, 17.5]     100    0    0.56     11.87       5.6
Rest (100%)                BC+PPO (GNN) + CBF                    16.7 [ 6.1, 37.9]     0.8 [ 0.0, 17.5]     100    0    0.50      9.14       6.6
Balloon (2%)               Passive Drift                         16.7 [ 6.1, 37.9]    14.2 [ 4.8, 35.1]     100    0   22.10      6.49     294.1
Balloon (2%)               Flow-Aware Potential Field             0.0 [ 0.0, 16.1]     0.0 [ 0.0, 16.1]       6  114     nan     45.33      12.5
Balloon (2%)               Flow-Aware Potential Field + CBF       0.0 [ 0.0, 16.1]     0.0 [ 0.0, 16.1]      12  108     nan      0.01      68.6
Balloon (2%)               Graph-Guided (Streamline Selection)   59.2 [37.9, 77.5]    59.2 [37.9, 77.5]      49    0   16.33      0.00     528.7
Balloon (2%)               Risk-Aware Graph + CBF                59.2 [37.9, 77.5]    59.2 [37.9, 77.5]      49    0   16.33      0.00     528.7
Balloon (2%)               Residual GNN+PPO                      60.8 [39.4, 78.8]    60.8 [39.4, 78.8]      47    0   16.44      0.00     525.8
Balloon (2%)               Residual GNN+PPO + CBF                60.8 [39.4, 78.8]    60.8 [39.4, 78.8]      47    0   16.44      0.00     525.8
Balloon (2%)               BC+PPO (GNN)                          23.3 [10.1, 45.1]     9.2 [ 2.4, 29.1]      89    3    8.36      1.36     164.2
Balloon (2%)               BC+PPO (GNN) + CBF                    23.3 [10.1, 45.1]     9.2 [ 2.4, 29.1]      89    3    8.31      0.15     165.6
Balloon + shifts           Passive Drift                         16.7 [ 6.1, 37.9]    10.8 [ 3.2, 31.1]     100    0   20.20     13.34     216.4
Balloon + shifts           Flow-Aware Potential Field             0.0 [ 0.0, 16.1]     0.0 [ 0.0, 16.1]      13  107     nan     44.11      15.3
Balloon + shifts           Flow-Aware Potential Field + CBF       2.5 [ 0.3, 20.0]     2.5 [ 0.3, 20.0]      54   63   17.74      0.03     171.3
Balloon + shifts           Graph-Guided (Streamline Selection)   38.3 [20.6, 59.8]    38.3 [20.6, 59.8]      74    0   19.64      0.00     510.5
Balloon + shifts           Risk-Aware Graph + CBF                38.3 [20.6, 59.8]    38.3 [20.6, 59.8]      74    0   19.64      0.00     510.6
Balloon + shifts           Residual GNN+PPO                      40.0 [21.9, 61.3]    40.0 [21.9, 61.3]      72    0   19.31      0.00     500.5
Balloon + shifts           Residual GNN+PPO + CBF                40.0 [21.9, 61.3]    40.0 [21.9, 61.3]      72    0   19.31      0.00     501.1
Balloon + shifts           BC+PPO (GNN)                          15.8 [ 5.7, 37.0]     8.3 [ 2.1, 28.0]      94    7   14.44      2.19     109.2
Balloon + shifts           BC+PPO (GNN) + CBF                    21.7 [ 9.1, 43.4]    14.2 [ 4.8, 35.1]      94    0   17.52      0.18     141.7
```

### Paired Differences (Student-t 95% CI, n_eff = 20 seeds)
- **Rest (100%) | Flow-Aware Potential Field** vs Passive Drift: `-0.8 pp [-2.6, +0.9]`
- **Rest (100%) | Flow-Aware Potential Field + CBF** vs Passive Drift: `+0.0 pp [+0.0, +0.0]`
- **Rest (100%) | Graph-Guided (Streamline Selection)** vs Passive Drift: `+1.7 pp [-1.8, +5.2]`
- **Rest (100%) | Risk-Aware Graph + CBF** vs Passive Drift: `+1.7 pp [-1.8, +5.2]`
- **Rest (100%) | Residual GNN+PPO** vs Passive Drift: `+0.8 pp [-0.9, +2.6]` | vs Graph-Guided: `-0.8 pp [-2.6, +0.9]`
- **Rest (100%) | Residual GNN+PPO + CBF** vs Passive Drift: `+1.7 pp [-1.8, +5.2]` | vs Graph-Guided: `+0.0 pp [+0.0, +0.0]`
- **Rest (100%) | BC+PPO (GNN)** vs Passive Drift: `+0.0 pp [+0.0, +0.0]` | vs Graph-Guided: `-1.7 pp [-5.2, +1.8]`
- **Rest (100%) | BC+PPO (GNN) + CBF** vs Passive Drift: `+0.0 pp [+0.0, +0.0]` | vs Graph-Guided: `-1.7 pp [-5.2, +1.8]`
- **Balloon (2%) | Flow-Aware Potential Field** vs Passive Drift: `-16.7 pp [-16.7, -16.7]`
- **Balloon (2%) | Flow-Aware Potential Field + CBF** vs Passive Drift: `-16.7 pp [-16.7, -16.7]`
- **Balloon (2%) | Graph-Guided (Streamline Selection)** vs Passive Drift: `+42.5 pp [+31.6, +53.4]`
- **Balloon (2%) | Risk-Aware Graph + CBF** vs Passive Drift: `+42.5 pp [+31.6, +53.4]`
- **Balloon (2%) | Residual GNN+PPO** vs Passive Drift: `+44.2 pp [+32.0, +56.4]` | vs Graph-Guided: `+1.7 pp [-1.8, +5.2]`
- **Balloon (2%) | Residual GNN+PPO + CBF** vs Passive Drift: `+44.2 pp [+32.0, +56.4]` | vs Graph-Guided: `+1.7 pp [-1.8, +5.2]`
- **Balloon (2%) | BC+PPO (GNN)** vs Passive Drift: `+6.7 pp [+1.4, +12.0]` | vs Graph-Guided: `-35.8 pp [-43.5, -28.1]`
- **Balloon (2%) | BC+PPO (GNN) + CBF** vs Passive Drift: `+6.7 pp [+1.4, +12.0]` | vs Graph-Guided: `-35.8 pp [-43.5, -28.1]`
- **Balloon + shifts | Flow-Aware Potential Field** vs Passive Drift: `-16.7 pp [-16.7, -16.7]`
- **Balloon + shifts | Flow-Aware Potential Field + CBF** vs Passive Drift: `-14.2 pp [-17.0, -11.3]`
- **Balloon + shifts | Graph-Guided (Streamline Selection)** vs Passive Drift: `+21.7 pp [+11.2, +32.1]`
- **Balloon + shifts | Risk-Aware Graph + CBF** vs Passive Drift: `+21.7 pp [+11.2, +32.1]`
- **Balloon + shifts | Residual GNN+PPO** vs Passive Drift: `+23.3 pp [+12.2, +34.5]` | vs Graph-Guided: `+1.7 pp [-0.7, +4.1]`
- **Balloon + shifts | Residual GNN+PPO + CBF** vs Passive Drift: `+23.3 pp [+12.2, +34.5]` | vs Graph-Guided: `+1.7 pp [-0.7, +4.1]`
- **Balloon + shifts | BC+PPO (GNN)** vs Passive Drift: `-0.8 pp [-6.8, +5.1]` | vs Graph-Guided: `-22.5 pp [-32.4, -12.6]`
- **Balloon + shifts | BC+PPO (GNN) + CBF** vs Passive Drift: `+5.0 pp [+1.3, +8.7]` | vs Graph-Guided: `-16.7 pp [-26.1, -7.2]`

### Outcome Breakdown
- **Rest (100%) | Passive Drift**: success=20, wrong_outlet=100, exited_inlet=0, timeout=0, contact_frac=18.12%, min_clr=5.2um, cbf_uncertified=0
- **Rest (100%) | Flow-Aware Potential Field**: success=19, wrong_outlet=101, exited_inlet=0, timeout=0, contact_frac=14.03%, min_clr=8.5um, cbf_uncertified=0
- **Rest (100%) | Flow-Aware Potential Field + CBF**: success=20, wrong_outlet=100, exited_inlet=0, timeout=0, contact_frac=9.95%, min_clr=8.0um, cbf_uncertified=0
- **Rest (100%) | Graph-Guided (Streamline Selection)**: success=22, wrong_outlet=98, exited_inlet=0, timeout=0, contact_frac=9.32%, min_clr=11.6um, cbf_uncertified=0
- **Rest (100%) | Risk-Aware Graph + CBF**: success=22, wrong_outlet=98, exited_inlet=0, timeout=0, contact_frac=6.87%, min_clr=12.6um, cbf_uncertified=0
- **Rest (100%) | Residual GNN+PPO**: success=21, wrong_outlet=99, exited_inlet=0, timeout=0, contact_frac=11.99%, min_clr=10.6um, cbf_uncertified=0
- **Rest (100%) | Residual GNN+PPO + CBF**: success=22, wrong_outlet=98, exited_inlet=0, timeout=0, contact_frac=8.41%, min_clr=10.1um, cbf_uncertified=0
- **Rest (100%) | BC+PPO (GNN)**: success=20, wrong_outlet=100, exited_inlet=0, timeout=0, contact_frac=11.87%, min_clr=5.6um, cbf_uncertified=0
- **Rest (100%) | BC+PPO (GNN) + CBF**: success=20, wrong_outlet=100, exited_inlet=0, timeout=0, contact_frac=9.14%, min_clr=6.6um, cbf_uncertified=0
- **Balloon (2%) | Passive Drift**: success=20, wrong_outlet=100, exited_inlet=0, timeout=0, contact_frac=6.49%, min_clr=294.1um, cbf_uncertified=0
- **Balloon (2%) | Flow-Aware Potential Field**: success=0, wrong_outlet=6, exited_inlet=0, timeout=114, contact_frac=45.33%, min_clr=12.5um, cbf_uncertified=0
- **Balloon (2%) | Flow-Aware Potential Field + CBF**: success=0, wrong_outlet=12, exited_inlet=0, timeout=108, contact_frac=0.01%, min_clr=68.6um, cbf_uncertified=0
- **Balloon (2%) | Graph-Guided (Streamline Selection)**: success=71, wrong_outlet=49, exited_inlet=0, timeout=0, contact_frac=0.00%, min_clr=528.7um, cbf_uncertified=0
- **Balloon (2%) | Risk-Aware Graph + CBF**: success=71, wrong_outlet=49, exited_inlet=0, timeout=0, contact_frac=0.00%, min_clr=528.7um, cbf_uncertified=0
- **Balloon (2%) | Residual GNN+PPO**: success=73, wrong_outlet=47, exited_inlet=0, timeout=0, contact_frac=0.00%, min_clr=525.8um, cbf_uncertified=0
- **Balloon (2%) | Residual GNN+PPO + CBF**: success=73, wrong_outlet=47, exited_inlet=0, timeout=0, contact_frac=0.00%, min_clr=525.8um, cbf_uncertified=0
- **Balloon (2%) | BC+PPO (GNN)**: success=28, wrong_outlet=89, exited_inlet=0, timeout=3, contact_frac=1.36%, min_clr=164.2um, cbf_uncertified=0
- **Balloon (2%) | BC+PPO (GNN) + CBF**: success=28, wrong_outlet=89, exited_inlet=0, timeout=3, contact_frac=0.15%, min_clr=165.6um, cbf_uncertified=0
- **Balloon + shifts | Passive Drift**: success=20, wrong_outlet=100, exited_inlet=0, timeout=0, contact_frac=13.34%, min_clr=216.4um, cbf_uncertified=0
- **Balloon + shifts | Flow-Aware Potential Field**: success=0, wrong_outlet=13, exited_inlet=0, timeout=107, contact_frac=44.11%, min_clr=15.3um, cbf_uncertified=0
- **Balloon + shifts | Flow-Aware Potential Field + CBF**: success=3, wrong_outlet=54, exited_inlet=0, timeout=63, contact_frac=0.03%, min_clr=171.3um, cbf_uncertified=0
- **Balloon + shifts | Graph-Guided (Streamline Selection)**: success=46, wrong_outlet=74, exited_inlet=0, timeout=0, contact_frac=0.00%, min_clr=510.5um, cbf_uncertified=0
- **Balloon + shifts | Risk-Aware Graph + CBF**: success=46, wrong_outlet=74, exited_inlet=0, timeout=0, contact_frac=0.00%, min_clr=510.6um, cbf_uncertified=0
- **Balloon + shifts | Residual GNN+PPO**: success=48, wrong_outlet=72, exited_inlet=0, timeout=0, contact_frac=0.00%, min_clr=500.5um, cbf_uncertified=0
- **Balloon + shifts | Residual GNN+PPO + CBF**: success=48, wrong_outlet=72, exited_inlet=0, timeout=0, contact_frac=0.00%, min_clr=501.1um, cbf_uncertified=0
- **Balloon + shifts | BC+PPO (GNN)**: success=19, wrong_outlet=94, exited_inlet=0, timeout=7, contact_frac=2.19%, min_clr=109.2um, cbf_uncertified=0
- **Balloon + shifts | BC+PPO (GNN) + CBF**: success=26, wrong_outlet=94, exited_inlet=0, timeout=0, contact_frac=0.18%, min_clr=141.7um, cbf_uncertified=0
