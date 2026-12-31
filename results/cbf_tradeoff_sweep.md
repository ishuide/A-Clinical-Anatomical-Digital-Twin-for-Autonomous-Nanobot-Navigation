# CBF Safety-vs-Reachability Trade-Off Sweep (EVAL_SEEDS 1000..1019, Balloon 2%)

| Position Noise | Planner | Success % [95% CI] | Safe % [95% CI] | Uncertified Steps | Delta vs Graph-Guided (pp) |
|---:|---|---:|---:|---:|---:|
| 0um | Graph-Guided (Streamline Selection) | 80.0% [58.4, 91.9] | 59.0% [37.8, 77.3] | 0 | ref |
| 0um | Risk-Aware Graph + CBF (k=1) | 80.0% [58.4, 91.9] | 59.0% [37.8, 77.3] | 0 | +0.0 [+0.0, +0.0] |
| 0um | Risk-Aware Graph + CBF (k=2) | 80.0% [58.4, 91.9] | 59.0% [37.8, 77.3] | 0 | +0.0 [+0.0, +0.0] |
| 0um | Risk-Aware Graph + CBF (k=3) | 80.0% [58.4, 91.9] | 59.0% [37.8, 77.3] | 0 | +0.0 [+0.0, +0.0] |
| 100um | Graph-Guided (Streamline Selection) | 80.0% [58.4, 91.9] | 76.0% [54.2, 89.5] | 0 | ref |
| 100um | Risk-Aware Graph + CBF (k=1) | 80.0% [58.4, 91.9] | 78.0% [56.3, 90.7] | 0 | +0.0 [+0.0, +0.0] |
| 100um | Risk-Aware Graph + CBF (k=2) | 80.0% [58.4, 91.9] | 78.0% [56.3, 90.7] | 0 | +0.0 [+0.0, +0.0] |
| 100um | Risk-Aware Graph + CBF (k=3) | 80.0% [58.4, 91.9] | 78.0% [56.3, 90.7] | 0 | +0.0 [+0.0, +0.0] |
| 250um | Graph-Guided (Streamline Selection) | 76.0% [54.2, 89.5] | 67.0% [45.2, 83.3] | 0 | ref |
| 250um | Risk-Aware Graph + CBF (k=1) | 76.0% [54.2, 89.5] | 68.0% [46.2, 84.0] | 0 | +0.0 [+0.0, +0.0] |
| 250um | Risk-Aware Graph + CBF (k=2) | 76.0% [54.2, 89.5] | 65.0% [43.3, 81.9] | 0 | +0.0 [+0.0, +0.0] |
| 250um | Risk-Aware Graph + CBF (k=3) | 72.0% [50.1, 86.8] | 67.0% [45.2, 83.3] | 1,531 | -4.0 [-7.8, -0.2] |
