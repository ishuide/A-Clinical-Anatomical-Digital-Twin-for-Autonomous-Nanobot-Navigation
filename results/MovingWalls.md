# Moving-wall replication

25,765 of 34,320 episodes saved. Results below require all 52 outlets and all 20 paired seeds per method. The same 9 trees and evaluation seeds 1000–1019 are reused. Intervals describe variation across seeds.

The original nine methods account for 28,080 episodes. Two additional controls share a planned release with up to 25% radius and ±20% cycle jitter. Vessel radii and radial velocities are driven by a linear compliance model. Centreline positions and branch selection geometry remain fixed. No CT mesh constraint is applied in these cohort runs.

## Balloon (2%)

| Method | Reached | Wilson 95% (%) | Contact-free successes | Wrong / exit / timeout | Any contact | Contact steps (%) | Δ passive (pp) | Δ graph (pp) |
|---|---:|---|---:|---|---:|---:|---|---|
| Graph-Guided (Streamline Selection) | 524/1040 | 50.38 [30.25, 70.39] | 521 | 323 / 0 / 193 | 3 | 0.00 | +36.54 [+34.79, +38.29] | +0.00 [+0.00, +0.00] |
| Passive Drift | 144/1040 | 13.85 [4.63, 34.71] | 135 | 684 / 0 / 212 | 117 | 2.27 | +0.00 [+0.00, +0.00] | -36.54 [-38.29, -34.79] |
| Planned guided | 578/1040 | 55.58 [34.71, 74.64] | 577 | 242 / 0 / 220 | 1 | 0.00 | +41.73 [+40.67, +42.79] | +5.19 [+3.82, +6.57] |
| Planned passive | 218/1040 | 20.96 [8.65, 42.64] | 206 | 579 / 0 / 243 | 80 | 1.55 | +7.12 [+5.57, +8.66] | -29.42 [-31.51, -27.34] |

Active minus passive at the same planned release, in percentage points with a paired 95% interval, is +34.62 [+32.66, +36.57].

## Balloon + shifts

| Method | Reached | Wilson 95% (%) | Contact-free successes | Wrong / exit / timeout | Any contact | Contact steps (%) | Δ passive (pp) | Δ graph (pp) |
|---|---:|---|---:|---|---:|---:|---|---|
| Graph-Guided (Streamline Selection) | 438/1040 | 42.12 [23.53, 63.25] | 437 | 500 / 0 / 102 | 6 | 0.00 | +28.56 [+26.27, +30.84] | +0.00 [+0.00, +0.00] |
| Passive Drift | 141/1040 | 13.56 [4.49, 34.37] | 131 | 669 / 0 / 230 | 146 | 2.58 | +0.00 [+0.00, +0.00] | -28.56 [-30.84, -26.27] |
| Planned guided | 508/1040 | 48.85 [28.97, 69.10] | 508 | 371 / 0 / 161 | 2 | 0.00 | +35.29 [+34.27, +36.31] | +6.73 [+4.46, +9.00] |
| Planned passive | 217/1040 | 20.87 [8.59, 42.53] | 205 | 576 / 0 / 247 | 87 | 1.48 | +7.31 [+5.67, +8.95] | -21.25 [-23.97, -18.53] |

Active minus passive at the same planned release, in percentage points with a paired 95% interval, is +27.98 [+25.93, +30.03].

## Rest (100%)

| Method | Reached | Wilson 95% (%) | Contact-free successes | Wrong / exit / timeout | Any contact | Contact steps (%) | Δ passive (pp) | Δ graph (pp) |
|---|---:|---|---:|---|---:|---:|---|---|
| BC+PPO (GNN) | 179/1040 | 17.21 [6.45, 38.54] | 46 | 859 / 0 / 2 | 785 | 12.61 | +0.29 [-0.24, +0.82] | -1.63 [-2.52, -0.75] |
| BC+PPO (GNN) + CBF | 178/1040 | 17.12 [6.39, 38.43] | 53 | 837 / 0 / 25 | 739 | 12.57 | +0.19 [-0.21, +0.59] | -1.73 [-2.86, -0.60] |
| Flow-Aware Potential Field | 179/1040 | 17.21 [6.45, 38.54] | 42 | 848 / 0 / 13 | 824 | 16.77 | +0.29 [-0.04, +0.62] | -1.63 [-2.52, -0.75] |
| Flow-Aware Potential Field + CBF | 174/1040 | 16.73 [6.18, 38.00] | 45 | 841 / 0 / 25 | 762 | 12.93 | -0.19 [-0.59, +0.21] | -2.12 [-3.08, -1.15] |
| Graph-Guided (Streamline Selection) | 196/1040 | 18.85 [7.38, 40.35] | 48 | 828 / 0 / 16 | 782 | 12.25 | +1.92 [+0.91, +2.93] | +0.00 [+0.00, +0.00] |
| Passive Drift | 176/1040 | 16.92 [6.29, 38.22] | 42 | 840 / 0 / 24 | 804 | 16.93 | +0.00 [+0.00, +0.00] | -1.92 [-2.93, -0.91] |
| Planned guided | 321/1040 | 30.87 [15.15, 52.75] | 68 | 718 / 0 / 1 | 787 | 10.64 | +13.94 [+12.40, +15.48] | +12.02 [+10.22, +13.82] |
| Planned passive | 287/1040 | 27.60 [12.90, 49.51] | 53 | 735 / 0 / 18 | 844 | 15.32 | +10.67 [+8.86, +12.48] | +8.75 [+6.54, +10.96] |
| Residual GNN+PPO | 195/1040 | 18.75 [7.33, 40.24] | 50 | 828 / 0 / 17 | 768 | 12.37 | +1.83 [+0.80, +2.86] | -0.10 [-0.64, +0.45] |
| Residual GNN+PPO + CBF | 182/1040 | 17.50 [6.61, 38.86] | 58 | 834 / 0 / 24 | 741 | 12.27 | +0.58 [-0.14, +1.30] | -1.35 [-2.27, -0.42] |
| Risk-Aware Graph + CBF | 183/1040 | 17.60 [6.67, 38.97] | 54 | 832 / 0 / 25 | 745 | 12.08 | +0.67 [-0.11, +1.46] | -1.25 [-2.23, -0.27] |

Active minus passive at the same planned release, in percentage points with a paired 95% interval, is +3.27 [+2.06, +4.48].
