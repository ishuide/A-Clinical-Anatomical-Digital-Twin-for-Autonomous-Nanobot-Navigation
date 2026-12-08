# Patient-Derived SimVascular VMR Coronary Benchmark (`0066_H_CORO_H`)

## Setup
- **Anatomy:** `anatomy='patient_vmr'` ([`exported_assets/patient_vmr_coronary_topology.json`](../exported_assets/patient_vmr_coronary_topology.json), 12 nodes, 11 edges, 6 distal outlets)
- **Outlets (6):** `lad_dist_tip, d1_tip, d2_tip, lcx_dist_tip, om1_tip, om2_tip`
- **Seeds:** `EVAL_SEEDS` (`1000..1019`, 20 seeds -> 120 episodes/cell, `n_eff = 20`)
- **Wall time:** 3779.99 s (63.00 min)
- **RL Transfer:** Zero-shot evaluation of checkpoints trained on procedural `TRAIN_SEEDS` (no fine-tuning on patient anatomy)

## Summary Table (Wilson 95% CIs at n_eff = 20 seeds)
```text
Scenario                   Planner                              Success % [95% CI]     Safe % [95% CI]        Wrong  T/O  Time s Contact % MinClr um
----------------------------------------------------------------------------------------------------------------------------------------------------
Rest (100%)                Passive Drift                         16.7 [ 6.1, 37.9]     2.5 [ 0.3, 20.0]     100    0    0.46     13.97       3.5
Rest (100%)                Flow-Aware Potential Field            15.8 [ 5.7, 37.0]     0.8 [ 0.0, 17.5]     101    0    0.51     16.39       1.3
Rest (100%)                Flow-Aware Potential Field + CBF      15.8 [ 5.7, 37.0]     0.0 [ 0.0, 16.1]     101    0    0.47     12.11       1.6
Rest (100%)                Graph-Guided (Streamline Selection)   16.7 [ 6.1, 37.9]     1.7 [ 0.1, 18.8]     100    0    0.42     12.33       8.5
Rest (100%)                Risk-Aware Graph + CBF                16.7 [ 6.1, 37.9]     1.7 [ 0.1, 18.8]     100    0    0.41     13.15       7.7
Rest (100%)                Residual GNN+PPO                      16.7 [ 6.1, 37.9]     0.8 [ 0.0, 17.5]     100    0    0.43     13.42       7.2
Rest (100%)                Residual GNN+PPO + CBF                16.7 [ 6.1, 37.9]     0.8 [ 0.0, 17.5]     100    0    0.41     13.62       7.1
Rest (100%)                BC+PPO (GNN)                          16.7 [ 6.1, 37.9]     2.5 [ 0.3, 20.0]     100    0    0.45     13.53       8.8
Rest (100%)                BC+PPO (GNN) + CBF                    16.7 [ 6.1, 37.9]     1.7 [ 0.1, 18.8]     100    0    0.41     12.62      20.9
Balloon (2%)               Passive Drift                         16.7 [ 6.1, 37.9]    14.2 [ 4.8, 35.1]     100    0   15.82      4.17     291.0
Balloon (2%)               Flow-Aware Potential Field             0.0 [ 0.0, 16.1]     0.0 [ 0.0, 16.1]      14  106     nan     48.06      13.8
Balloon (2%)               Flow-Aware Potential Field + CBF       1.7 [ 0.1, 18.8]     1.7 [ 0.1, 18.8]      31   87   27.91      0.02      59.1
Balloon (2%)               Graph-Guided (Streamline Selection)   45.8 [26.5, 66.5]    45.8 [26.5, 66.5]      65    0   13.63      0.00     516.6
Balloon (2%)               Risk-Aware Graph + CBF                45.8 [26.5, 66.5]    45.8 [26.5, 66.5]      65    0   13.63      0.00     516.6
Balloon (2%)               Residual GNN+PPO                      46.7 [27.2, 67.2]    46.7 [27.2, 67.2]      64    0   13.51      0.00     509.0
Balloon (2%)               Residual GNN+PPO + CBF                46.7 [27.2, 67.2]    46.7 [27.2, 67.2]      64    0   13.51      0.00     509.0
Balloon (2%)               BC+PPO (GNN)                          16.7 [ 6.1, 37.9]     8.3 [ 2.1, 28.0]      91    9    7.58      5.99     101.8
Balloon (2%)               BC+PPO (GNN) + CBF                    16.7 [ 6.1, 37.9]     8.3 [ 2.1, 28.0]      91    9    7.58      0.37     106.2
Balloon + shifts           Passive Drift                         16.7 [ 6.1, 37.9]    12.5 [ 4.0, 33.1]     100    0   15.32      8.84     241.7
Balloon + shifts           Flow-Aware Potential Field             1.7 [ 0.1, 18.8]     0.8 [ 0.0, 17.5]      29   89    8.35     41.85      44.3
Balloon + shifts           Flow-Aware Potential Field + CBF      17.5 [ 6.6, 38.9]    17.5 [ 6.6, 38.9]      99    0   22.16      0.03     237.6
Balloon + shifts           Graph-Guided (Streamline Selection)   32.5 [16.3, 54.3]    32.5 [16.3, 54.3]      81    0   15.21      0.00     509.2
Balloon + shifts           Risk-Aware Graph + CBF                32.5 [16.3, 54.3]    32.5 [16.3, 54.3]      81    0   15.21      0.00     509.0
Balloon + shifts           Residual GNN+PPO                      33.3 [16.9, 55.1]    33.3 [16.9, 55.1]      80    0   15.14      0.00     497.9
Balloon + shifts           Residual GNN+PPO + CBF                33.3 [16.9, 55.1]    33.3 [16.9, 55.1]      80    0   15.14      0.00     499.2
Balloon + shifts           BC+PPO (GNN)                          20.8 [ 8.6, 42.5]    12.5 [ 4.0, 33.1]      95    0   13.14      6.14     149.9
Balloon + shifts           BC+PPO (GNN) + CBF                    20.8 [ 8.6, 42.5]    13.3 [ 4.4, 34.1]      95    0   12.70      0.28     177.9
```

### Paired Differences (Student-t 95% CI, n_eff = 20 seeds)
- **Rest (100%) | Flow-Aware Potential Field** vs Passive Drift: `-0.8 pp [-2.6, +0.9]`
- **Rest (100%) | Flow-Aware Potential Field + CBF** vs Passive Drift: `-0.8 pp [-2.6, +0.9]`
- **Rest (100%) | Graph-Guided (Streamline Selection)** vs Passive Drift: `+0.0 pp [+0.0, +0.0]`
- **Rest (100%) | Risk-Aware Graph + CBF** vs Passive Drift: `+0.0 pp [+0.0, +0.0]`
- **Rest (100%) | Residual GNN+PPO** vs Passive Drift: `+0.0 pp [+0.0, +0.0]` | vs Graph-Guided: `+0.0 pp [+0.0, +0.0]`
- **Rest (100%) | Residual GNN+PPO + CBF** vs Passive Drift: `+0.0 pp [+0.0, +0.0]` | vs Graph-Guided: `+0.0 pp [+0.0, +0.0]`
- **Rest (100%) | BC+PPO (GNN)** vs Passive Drift: `+0.0 pp [+0.0, +0.0]` | vs Graph-Guided: `+0.0 pp [+0.0, +0.0]`
- **Rest (100%) | BC+PPO (GNN) + CBF** vs Passive Drift: `+0.0 pp [+0.0, +0.0]` | vs Graph-Guided: `+0.0 pp [+0.0, +0.0]`
- **Balloon (2%) | Flow-Aware Potential Field** vs Passive Drift: `-16.7 pp [-16.7, -16.7]`
- **Balloon (2%) | Flow-Aware Potential Field + CBF** vs Passive Drift: `-15.0 pp [-17.4, -12.6]`
- **Balloon (2%) | Graph-Guided (Streamline Selection)** vs Passive Drift: `+29.2 pp [+18.5, +39.9]`
- **Balloon (2%) | Risk-Aware Graph + CBF** vs Passive Drift: `+29.2 pp [+18.5, +39.9]`
- **Balloon (2%) | Residual GNN+PPO** vs Passive Drift: `+30.0 pp [+19.1, +40.9]` | vs Graph-Guided: `+0.8 pp [-0.9, +2.6]`
- **Balloon (2%) | Residual GNN+PPO + CBF** vs Passive Drift: `+30.0 pp [+19.1, +40.9]` | vs Graph-Guided: `+0.8 pp [-0.9, +2.6]`
- **Balloon (2%) | BC+PPO (GNN)** vs Passive Drift: `-0.0 pp [-6.2, +6.2]` | vs Graph-Guided: `-29.2 pp [-37.1, -21.2]`
- **Balloon (2%) | BC+PPO (GNN) + CBF** vs Passive Drift: `-0.0 pp [-6.2, +6.2]` | vs Graph-Guided: `-29.2 pp [-37.1, -21.2]`
- **Balloon + shifts | Flow-Aware Potential Field** vs Passive Drift: `-15.0 pp [-17.4, -12.6]`
- **Balloon + shifts | Flow-Aware Potential Field + CBF** vs Passive Drift: `+0.8 pp [-0.9, +2.6]`
- **Balloon + shifts | Graph-Guided (Streamline Selection)** vs Passive Drift: `+15.8 pp [+5.6, +26.1]`
- **Balloon + shifts | Risk-Aware Graph + CBF** vs Passive Drift: `+15.8 pp [+5.6, +26.1]`
- **Balloon + shifts | Residual GNN+PPO** vs Passive Drift: `+16.7 pp [+5.3, +28.0]` | vs Graph-Guided: `+0.8 pp [-3.1, +4.8]`
- **Balloon + shifts | Residual GNN+PPO + CBF** vs Passive Drift: `+16.7 pp [+5.3, +28.0]` | vs Graph-Guided: `+0.8 pp [-3.1, +4.8]`
- **Balloon + shifts | BC+PPO (GNN)** vs Passive Drift: `+4.2 pp [+0.7, +7.6]` | vs Graph-Guided: `-11.7 pp [-21.2, -2.2]`
- **Balloon + shifts | BC+PPO (GNN) + CBF** vs Passive Drift: `+4.2 pp [+0.7, +7.6]` | vs Graph-Guided: `-11.7 pp [-21.2, -2.2]`

### Outcome Breakdown
- **Rest (100%) | Passive Drift**: success=20, wrong_outlet=100, exited_inlet=0, timeout=0, contact_frac=13.97%, min_clr=3.5um, cbf_uncertified=0
- **Rest (100%) | Flow-Aware Potential Field**: success=19, wrong_outlet=101, exited_inlet=0, timeout=0, contact_frac=16.39%, min_clr=1.3um, cbf_uncertified=0
- **Rest (100%) | Flow-Aware Potential Field + CBF**: success=19, wrong_outlet=101, exited_inlet=0, timeout=0, contact_frac=12.11%, min_clr=1.6um, cbf_uncertified=0
- **Rest (100%) | Graph-Guided (Streamline Selection)**: success=20, wrong_outlet=100, exited_inlet=0, timeout=0, contact_frac=12.33%, min_clr=8.5um, cbf_uncertified=0
- **Rest (100%) | Risk-Aware Graph + CBF**: success=20, wrong_outlet=100, exited_inlet=0, timeout=0, contact_frac=13.15%, min_clr=7.7um, cbf_uncertified=0
- **Rest (100%) | Residual GNN+PPO**: success=20, wrong_outlet=100, exited_inlet=0, timeout=0, contact_frac=13.42%, min_clr=7.2um, cbf_uncertified=0
- **Rest (100%) | Residual GNN+PPO + CBF**: success=20, wrong_outlet=100, exited_inlet=0, timeout=0, contact_frac=13.62%, min_clr=7.1um, cbf_uncertified=0
- **Rest (100%) | BC+PPO (GNN)**: success=20, wrong_outlet=100, exited_inlet=0, timeout=0, contact_frac=13.53%, min_clr=8.8um, cbf_uncertified=0
- **Rest (100%) | BC+PPO (GNN) + CBF**: success=20, wrong_outlet=100, exited_inlet=0, timeout=0, contact_frac=12.62%, min_clr=20.9um, cbf_uncertified=0
- **Balloon (2%) | Passive Drift**: success=20, wrong_outlet=100, exited_inlet=0, timeout=0, contact_frac=4.17%, min_clr=291.0um, cbf_uncertified=0
- **Balloon (2%) | Flow-Aware Potential Field**: success=0, wrong_outlet=14, exited_inlet=0, timeout=106, contact_frac=48.06%, min_clr=13.8um, cbf_uncertified=0
- **Balloon (2%) | Flow-Aware Potential Field + CBF**: success=2, wrong_outlet=31, exited_inlet=0, timeout=87, contact_frac=0.02%, min_clr=59.1um, cbf_uncertified=0
- **Balloon (2%) | Graph-Guided (Streamline Selection)**: success=55, wrong_outlet=65, exited_inlet=0, timeout=0, contact_frac=0.00%, min_clr=516.6um, cbf_uncertified=0
- **Balloon (2%) | Risk-Aware Graph + CBF**: success=55, wrong_outlet=65, exited_inlet=0, timeout=0, contact_frac=0.00%, min_clr=516.6um, cbf_uncertified=0
- **Balloon (2%) | Residual GNN+PPO**: success=56, wrong_outlet=64, exited_inlet=0, timeout=0, contact_frac=0.00%, min_clr=509.0um, cbf_uncertified=0
- **Balloon (2%) | Residual GNN+PPO + CBF**: success=56, wrong_outlet=64, exited_inlet=0, timeout=0, contact_frac=0.00%, min_clr=509.0um, cbf_uncertified=0
- **Balloon (2%) | BC+PPO (GNN)**: success=20, wrong_outlet=91, exited_inlet=0, timeout=9, contact_frac=5.99%, min_clr=101.8um, cbf_uncertified=0
- **Balloon (2%) | BC+PPO (GNN) + CBF**: success=20, wrong_outlet=91, exited_inlet=0, timeout=9, contact_frac=0.37%, min_clr=106.2um, cbf_uncertified=0
- **Balloon + shifts | Passive Drift**: success=20, wrong_outlet=100, exited_inlet=0, timeout=0, contact_frac=8.84%, min_clr=241.7um, cbf_uncertified=0
- **Balloon + shifts | Flow-Aware Potential Field**: success=2, wrong_outlet=29, exited_inlet=0, timeout=89, contact_frac=41.85%, min_clr=44.3um, cbf_uncertified=0
- **Balloon + shifts | Flow-Aware Potential Field + CBF**: success=21, wrong_outlet=99, exited_inlet=0, timeout=0, contact_frac=0.03%, min_clr=237.6um, cbf_uncertified=0
- **Balloon + shifts | Graph-Guided (Streamline Selection)**: success=39, wrong_outlet=81, exited_inlet=0, timeout=0, contact_frac=0.00%, min_clr=509.2um, cbf_uncertified=0
- **Balloon + shifts | Risk-Aware Graph + CBF**: success=39, wrong_outlet=81, exited_inlet=0, timeout=0, contact_frac=0.00%, min_clr=509.0um, cbf_uncertified=0
- **Balloon + shifts | Residual GNN+PPO**: success=40, wrong_outlet=80, exited_inlet=0, timeout=0, contact_frac=0.00%, min_clr=497.9um, cbf_uncertified=0
- **Balloon + shifts | Residual GNN+PPO + CBF**: success=40, wrong_outlet=80, exited_inlet=0, timeout=0, contact_frac=0.00%, min_clr=499.2um, cbf_uncertified=0
- **Balloon + shifts | BC+PPO (GNN)**: success=25, wrong_outlet=95, exited_inlet=0, timeout=0, contact_frac=6.14%, min_clr=149.9um, cbf_uncertified=0
- **Balloon + shifts | BC+PPO (GNN) + CBF**: success=25, wrong_outlet=95, exited_inlet=0, timeout=0, contact_frac=0.28%, min_clr=177.9um, cbf_uncertified=0
