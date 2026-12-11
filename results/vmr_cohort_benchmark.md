# SimVascular VMR Cohort Benchmark (All 9 Patient Trees)

## Setup
- **Cohort:** All 9 trees in [`exported_assets/vmr_cohort/manifest.json`](../exported_assets/vmr_cohort/manifest.json)
- **Seeds:** `EVAL_SEEDS` (`1000..1019`, 20 seeds per tree, `n_eff = 20` seeds for Wilson 95% CIs and paired Student-t CIs)
- **Wall time:** 264.9 min for this invocation (up to 4 parallel workers); sum of per-tree worker times 893.8 min (see Worker Time column)
- **RL Transfer:** Zero-shot evaluation of checkpoints trained on procedural `TRAIN_SEEDS` (no fine-tuning on patient anatomy)

## Pooled Summary Table (All 9 Trees, Wilson 95% CIs at n_eff = 20 seeds, seeds clustered across trees)
```text
Scenario                   Planner                              Success % [95% CI]     Safe % [95% CI]        Wrong  T/O  Time s Contact % MinClr um
----------------------------------------------------------------------------------------------------------------------------------------------------
Rest (100%)                Passive Drift                         16.9 [ 6.3, 38.2]     3.5 [ 0.5, 21.5]     840   24    0.87     16.55      20.4
Rest (100%)                Flow-Aware Potential Field            17.2 [ 6.4, 38.5]     3.0 [ 0.4, 20.8]     847   14    1.23     17.05      21.8
Rest (100%)                Flow-Aware Potential Field + CBF      17.0 [ 6.3, 38.3]     3.2 [ 0.4, 21.0]     839   24    0.73     13.05      20.8
Rest (100%)                Graph-Guided (Streamline Selection)   18.9 [ 7.4, 40.5]     4.8 [ 0.8, 23.3]     826   17    1.21     12.04      23.1
Rest (100%)                Risk-Aware Graph + CBF                18.2 [ 7.0, 39.6]     4.9 [ 0.9, 23.5]     827   24    0.78     12.30      24.4
Rest (100%)                Residual GNN+PPO                      18.5 [ 7.2, 39.9]     5.2 [ 0.9, 23.9]     830   18    0.96     11.90      27.8
Rest (100%)                Residual GNN+PPO + CBF                18.2 [ 7.0, 39.6]     4.4 [ 0.7, 22.8]     827   24    0.76     12.34      24.7
Rest (100%)                BC+PPO (GNN)                          17.4 [ 6.6, 38.8]     3.8 [ 0.6, 22.0]     858    1    0.88     12.70      23.8
Rest (100%)                BC+PPO (GNN) + CBF                    16.9 [ 6.3, 38.2]     4.0 [ 0.6, 22.3]     839   25    0.76     12.65      25.2
Balloon (2%)               Passive Drift                         13.7 [ 4.5, 34.5]    12.8 [ 4.1, 33.5]     676  222   16.00      2.43     385.1
Balloon (2%)               Flow-Aware Potential Field             4.2 [ 0.7, 22.5]     3.8 [ 0.5, 21.9]      49  947   21.80     38.08      13.0
Balloon (2%)               Flow-Aware Potential Field + CBF       7.0 [ 1.6, 26.3]     7.0 [ 1.6, 26.3]     114  853   21.42      0.00      68.8
Balloon (2%)               Graph-Guided (Streamline Selection)   50.3 [30.2, 70.3]    50.2 [30.1, 70.2]     324  193   13.89      0.00     586.9
Balloon (2%)               Risk-Aware Graph + CBF                50.3 [30.2, 70.3]    50.2 [30.1, 70.2]     324  193   13.89      0.00     586.9
Balloon (2%)               Residual GNN+PPO                      50.5 [30.3, 70.5]    50.4 [30.3, 70.4]     319  196   13.85      0.00     587.6
Balloon (2%)               Residual GNN+PPO + CBF                50.5 [30.3, 70.5]    50.4 [30.3, 70.4]     319  196   13.85      0.00     588.5
Balloon (2%)               BC+PPO (GNN)                          15.5 [ 5.5, 36.6]    13.1 [ 4.2, 33.8]     818   61   16.38      0.28     428.5
Balloon (2%)               BC+PPO (GNN) + CBF                    15.7 [ 5.6, 36.8]    14.0 [ 4.7, 34.9]     819   58   16.23      0.04     431.3
Balloon + shifts           Passive Drift                         13.8 [ 4.6, 34.6]    12.8 [ 4.1, 33.5]     679  218   15.70      3.04     394.1
Balloon + shifts           Flow-Aware Potential Field             1.4 [ 0.1, 18.4]     1.3 [ 0.1, 18.3]     147  878    6.98     33.62      36.9
Balloon + shifts           Flow-Aware Potential Field + CBF      13.1 [ 4.2, 33.8]    13.1 [ 4.2, 33.8]     516  388   16.84      0.00     263.2
Balloon + shifts           Graph-Guided (Streamline Selection)   42.0 [23.5, 63.2]    42.0 [23.5, 63.2]     502  101   14.66      0.00     570.0
Balloon + shifts           Risk-Aware Graph + CBF                41.5 [23.1, 62.7]    41.5 [23.1, 62.7]     498  110   14.49      0.00     575.0
Balloon + shifts           Residual GNN+PPO                      41.7 [23.2, 62.9]    41.7 [23.2, 62.9]     517   89   14.49      0.02     571.1
Balloon + shifts           Residual GNN+PPO + CBF                41.6 [23.1, 62.8]    41.6 [23.1, 62.8]     523   84   14.44      0.00     580.6
Balloon + shifts           BC+PPO (GNN)                          16.1 [ 5.8, 37.2]    14.8 [ 5.1, 35.8]     799   74   16.06      0.26     451.0
Balloon + shifts           BC+PPO (GNN) + CBF                    17.0 [ 6.3, 38.3]    15.3 [ 5.4, 36.4]     802   61   16.41      0.03     476.2
```

### Pooled Paired Differences (Student-t 95% CI, n_eff = 20 seeds)
- **Rest (100%) | Flow-Aware Potential Field** vs Passive Drift: `+0.3 pp [-0.4, +1.0]`
- **Rest (100%) | Flow-Aware Potential Field + CBF** vs Passive Drift: `+0.1 pp [-0.1, +0.3]`
- **Rest (100%) | Graph-Guided (Streamline Selection)** vs Passive Drift: `+2.0 pp [+1.1, +2.9]`
- **Rest (100%) | Risk-Aware Graph + CBF** vs Passive Drift: `+1.2 pp [+0.6, +1.9]`
- **Rest (100%) | Residual GNN+PPO** vs Passive Drift: `+1.5 pp [+0.6, +2.4]` | vs Graph-Guided: `-0.5 pp [-1.1, +0.2]`
- **Rest (100%) | Residual GNN+PPO + CBF** vs Passive Drift: `+1.2 pp [+0.5, +2.0]` | vs Graph-Guided: `-0.8 pp [-1.6, +0.1]`
- **Rest (100%) | BC+PPO (GNN)** vs Passive Drift: `+0.5 pp [-0.0, +1.0]` | vs Graph-Guided: `-1.5 pp [-2.2, -0.8]`
- **Rest (100%) | BC+PPO (GNN) + CBF** vs Passive Drift: `+0.0 pp [-0.6, +0.6]` | vs Graph-Guided: `-2.0 pp [-3.1, -0.9]`
- **Balloon (2%) | Flow-Aware Potential Field** vs Passive Drift: `-9.4 pp [-10.6, -8.3]`
- **Balloon (2%) | Flow-Aware Potential Field + CBF** vs Passive Drift: `-6.6 pp [-7.9, -5.3]`
- **Balloon (2%) | Graph-Guided (Streamline Selection)** vs Passive Drift: `+36.6 pp [+34.7, +38.6]`
- **Balloon (2%) | Risk-Aware Graph + CBF** vs Passive Drift: `+36.6 pp [+34.7, +38.6]`
- **Balloon (2%) | Residual GNN+PPO** vs Passive Drift: `+36.8 pp [+34.7, +38.9]` | vs Graph-Guided: `+0.2 pp [-0.7, +1.1]`
- **Balloon (2%) | Residual GNN+PPO + CBF** vs Passive Drift: `+36.8 pp [+34.7, +38.9]` | vs Graph-Guided: `+0.2 pp [-0.7, +1.1]`
- **Balloon (2%) | BC+PPO (GNN)** vs Passive Drift: `+1.8 pp [+0.0, +3.6]` | vs Graph-Guided: `-34.8 pp [-37.2, -32.5]`
- **Balloon (2%) | BC+PPO (GNN) + CBF** vs Passive Drift: `+2.0 pp [+0.3, +3.7]` | vs Graph-Guided: `-34.6 pp [-36.9, -32.4]`
- **Balloon + shifts | Flow-Aware Potential Field** vs Passive Drift: `-12.3 pp [-13.4, -11.2]`
- **Balloon + shifts | Flow-Aware Potential Field + CBF** vs Passive Drift: `-0.7 pp [-1.9, +0.5]`
- **Balloon + shifts | Graph-Guided (Streamline Selection)** vs Passive Drift: `+28.3 pp [+26.1, +30.4]`
- **Balloon + shifts | Risk-Aware Graph + CBF** vs Passive Drift: `+27.8 pp [+25.6, +29.9]`
- **Balloon + shifts | Residual GNN+PPO** vs Passive Drift: `+28.0 pp [+25.7, +30.3]` | vs Graph-Guided: `-0.3 pp [-1.1, +0.5]`
- **Balloon + shifts | Residual GNN+PPO + CBF** vs Passive Drift: `+27.9 pp [+25.7, +30.1]` | vs Graph-Guided: `-0.4 pp [-1.2, +0.4]`
- **Balloon + shifts | BC+PPO (GNN)** vs Passive Drift: `+2.3 pp [+0.6, +4.0]` | vs Graph-Guided: `-26.0 pp [-28.6, -23.3]`
- **Balloon + shifts | BC+PPO (GNN) + CBF** vs Passive Drift: `+3.3 pp [+1.8, +4.8]` | vs Graph-Guided: `-25.0 pp [-27.7, -22.3]`

## Balloon (2%) Pooled by Disease Category (Wilson 95% CIs at n_eff = 20 seeds)
- **H** (2 trees): Passive: 16.7% [6.1, 37.9] | Graph-Guided: 73.8% [51.9, 88.0] | Residual GNN+PPO: 73.8% [51.9, 88.0] | BC+PPO (GNN): 21.2% [8.8, 42.9]
- **CAD** (2 trees): Passive: 11.2% [3.3, 31.5] | Graph-Guided: 42.7% [24.0, 63.8] | Residual GNN+PPO: 43.1% [24.3, 64.1] | BC+PPO (GNN): 6.5% [1.4, 25.7]
- **KD** (4 trees): Passive: 12.0% [3.7, 32.6] | Graph-Guided: 44.3% [25.3, 65.2] | Residual GNN+PPO: 44.5% [25.5, 65.4] | BC+PPO (GNN): 16.6% [6.1, 37.8]
- **SVGD** (1 trees): Passive: 20.0% [8.1, 41.6] | Graph-Guided: 40.0% [21.9, 61.3] | Residual GNN+PPO: 40.0% [21.9, 61.3] | BC+PPO (GNN): 20.0% [8.1, 41.6]

## Per-Patient Breakdown (Success % [95% CI] at n_eff = 20 seeds)
| Model | Split | Disease | Outlets | Scenario | Passive Drift | Graph-Guided | Residual GNN+PPO | BC+PPO (GNN) | Worker Time |
|---|---|---|---:|---|---|---|---|---|---:|
| `0073_H_CORO_H` | train | H | 6 | Rest (100%) | 16.7% [6.1, 37.9] | 16.7% [6.1, 37.9] | 17.5% [6.6, 38.9] | 16.7% [6.1, 37.9] | 6665s |
| `0073_H_CORO_H` | train | H | 6 | Balloon (2%) | 16.7% [6.1, 37.9] | 88.3% [67.9, 96.4] | 86.7% [65.9, 95.6] | 19.2% [7.6, 40.7] | 6665s |
| `0073_H_CORO_H` | train | H | 6 | Balloon + shifts | 15.8% [5.7, 37.0] | 80.0% [58.4, 91.9] | 80.0% [58.4, 91.9] | 24.2% [10.6, 46.0] | 6665s |
| `0075_H_CORO_CAD` | train | CAD | 7 | Rest (100%) | 14.3% [4.9, 35.2] | 16.4% [6.0, 37.7] | 16.4% [6.0, 37.7] | 15.0% [5.2, 36.0] | 5587s |
| `0075_H_CORO_CAD` | train | CAD | 7 | Balloon (2%) | 12.1% [3.8, 32.7] | 60.7% [39.3, 78.7] | 62.1% [40.6, 79.8] | 0.0% [0.0, 16.1] | 5587s |
| `0075_H_CORO_CAD` | train | CAD | 7 | Balloon + shifts | 11.4% [3.4, 31.8] | 63.6% [41.9, 80.8] | 64.3% [42.6, 81.4] | 7.1% [1.6, 26.5] | 5587s |
| `0068_H_CORO_KD` | train | KD | 6 | Rest (100%) | 13.3% [4.4, 34.1] | 25.0% [11.2, 46.9] | 21.7% [9.1, 43.4] | 16.7% [6.1, 37.9] | 9966s |
| `0068_H_CORO_KD` | train | KD | 6 | Balloon (2%) | 1.7% [0.1, 18.8] | 31.7% [15.7, 53.5] | 31.7% [15.7, 53.5] | 12.5% [4.0, 33.1] | 9966s |
| `0068_H_CORO_KD` | train | KD | 6 | Balloon + shifts | 1.7% [0.1, 18.8] | 18.3% [7.1, 39.8] | 15.0% [5.2, 36.0] | 10.0% [2.8, 30.1] | 9966s |
| `0070_H_CORO_KD` | train | KD | 6 | Rest (100%) | 16.7% [6.1, 37.9] | 18.3% [7.1, 39.8] | 17.5% [6.6, 38.9] | 16.7% [6.1, 37.9] | 6425s |
| `0070_H_CORO_KD` | train | KD | 6 | Balloon (2%) | 16.7% [6.1, 37.9] | 40.8% [22.5, 62.1] | 42.5% [23.8, 63.6] | 16.7% [6.1, 37.9] | 6425s |
| `0070_H_CORO_KD` | train | KD | 6 | Balloon + shifts | 16.7% [6.1, 37.9] | 23.3% [10.1, 45.1] | 23.3% [10.1, 45.1] | 16.7% [6.1, 37.9] | 6425s |
| `0147_H_CORO_SVGD` | train | SVGD | 5 | Rest (100%) | 20.0% [8.1, 41.6] | 20.0% [8.1, 41.6] | 20.0% [8.1, 41.6] | 20.0% [8.1, 41.6] | 3238s |
| `0147_H_CORO_SVGD` | train | SVGD | 5 | Balloon (2%) | 20.0% [8.1, 41.6] | 40.0% [21.9, 61.3] | 40.0% [21.9, 61.3] | 20.0% [8.1, 41.6] | 3238s |
| `0147_H_CORO_SVGD` | train | SVGD | 5 | Balloon + shifts | 20.0% [8.1, 41.6] | 40.0% [21.9, 61.3] | 40.0% [21.9, 61.3] | 20.0% [8.1, 41.6] | 3238s |
| `0169_H_CORO_KD` | train | KD | 5 | Rest (100%) | 20.0% [8.1, 41.6] | 22.0% [9.3, 43.7] | 22.0% [9.3, 43.7] | 21.0% [8.7, 42.7] | 4680s |
| `0169_H_CORO_KD` | train | KD | 5 | Balloon (2%) | 20.0% [8.1, 41.6] | 68.0% [46.2, 84.0] | 67.0% [45.2, 83.3] | 19.0% [7.5, 40.5] | 4680s |
| `0169_H_CORO_KD` | train | KD | 5 | Balloon + shifts | 20.0% [8.1, 41.6] | 51.0% [30.8, 70.9] | 49.0% [29.1, 69.2] | 19.0% [7.5, 40.5] | 4680s |
| `0170_H_CORO_KD` | train | KD | 5 | Rest (100%) | 20.0% [8.1, 41.6] | 20.0% [8.1, 41.6] | 20.0% [8.1, 41.6] | 20.0% [8.1, 41.6] | 5875s |
| `0170_H_CORO_KD` | train | KD | 5 | Balloon (2%) | 11.0% [3.2, 31.3] | 40.0% [21.9, 61.3] | 40.0% [21.9, 61.3] | 19.0% [7.5, 40.5] | 5875s |
| `0170_H_CORO_KD` | train | KD | 5 | Balloon + shifts | 12.0% [3.7, 32.5] | 43.0% [24.2, 64.0] | 43.0% [24.2, 64.0] | 18.0% [6.9, 39.4] | 5875s |
| `0066_H_CORO_H` | eval | H | 6 | Rest (100%) | 16.7% [6.1, 37.9] | 18.3% [7.1, 39.8] | 17.5% [6.6, 38.9] | 16.7% [6.1, 37.9] | 5304s |
| `0066_H_CORO_H` | eval | H | 6 | Balloon (2%) | 16.7% [6.1, 37.9] | 59.2% [37.9, 77.5] | 60.8% [39.4, 78.8] | 23.3% [10.1, 45.1] | 5304s |
| `0066_H_CORO_H` | eval | H | 6 | Balloon + shifts | 16.7% [6.1, 37.9] | 38.3% [20.6, 59.8] | 40.0% [21.9, 61.3] | 15.8% [5.7, 37.0] | 5304s |
| `0076_H_CORO_CAD` | eval | CAD | 6 | Rest (100%) | 16.7% [6.1, 37.9] | 15.0% [5.2, 36.0] | 15.0% [5.2, 36.0] | 15.8% [5.7, 37.0] | 5890s |
| `0076_H_CORO_CAD` | eval | CAD | 6 | Balloon (2%) | 10.0% [2.8, 30.1] | 21.7% [9.1, 43.4] | 20.8% [8.6, 42.5] | 14.2% [4.8, 35.1] | 5890s |
| `0076_H_CORO_CAD` | eval | CAD | 6 | Balloon + shifts | 11.7% [3.6, 32.1] | 18.3% [7.1, 39.8] | 18.3% [7.1, 39.8] | 16.7% [6.1, 37.9] | 5890s |
