# Patient-Derived Coronary Anatomy Provenance

## Source Dataset
- **Repository:** NIH-funded **SimVascular Vascular Model Repository (VMR)** (`https://www.vascularmodel.com/`)
- **Model ID:** `0066_H_CORO_H` (legacy image ID `OSMSC0002-cm`)
- **Direct Archive URL:** `https://www.vascularmodel.com/svprojects/0066_H_CORO_H.zip`
- **Subject Metadata (from `dataset-svprojects.csv`):**
  - Anatomy: Human Coronary (`Coronary`), Disease: `Healthy`, Species: `Human`, Sex: `Female`, Age: `63.00`, Modality: `CT`
- **Citation / License:** Open-access NIH SimVascular Vascular Model Repository (`https://www.vascularmodel.com/`, Wilson et al., *SimVascular: An Open Source Pipeline for Cardiovascular Simulation*, Ann Biomed Eng 2017).

## Conversion & Extraction Steps (`scripts/import_vmr_coronary.py`)
1. **Extracted branches:** Left coronary main stem & major branches from `0066_H_CORO_H/Segmentations/*.ctgr`:
   - `LAD` (split at bifurcation stations into `LMCA`, `LAD_prox`, `LAD_mid`, `LAD_dist`)
   - `LCX` (split at bifurcation stations into `LCx_prox`, `LCx_mid`, `LCx_dist`)
   - `LAD_b1` → `D1` (first diagonal)
   - `LAD_b3` → `D2` (second diagonal)
   - `LCX_b2` → `OM1` (first obtuse marginal)
   - `LCX_b4` → `OM2` (second obtuse marginal)
   - Minor/short twigs (`< 40 mm`, e.g., `LAD_b2`, `LAD_b4..b6`, `LCX_b1`, `LCX_b3`, `LCX_b5..b7`, and right coronary `RCA*`) were excluded to keep bifurcations cleanly separated (`> 9 mm` apart) and focus on the left coronary tree.
2. **Coordinate & Unit Conversion:** `.svproj` specifies `OSMSC0002-cm` (centimeters). All contour centroids and mean contour radii $R = \frac{1}{K}\sum_k \|\mathbf{c}_k - \bar{\mathbf{c}}\|_2$ were multiplied by `0.01` (`cm -> m`), and rigidly translated so the LMCA ostium (`root`) sits at `[0, 0, 0]`.
3. **Junction Continuity & Resampling:** Leading child contours located upstream of the parent bifurcation station were trimmed (`D1`: 3 contours trimmed; `OM1`: 2 contours trimmed) before snapping each child start to its parent bifurcation node so all child departure tangents point cleanly downstream (`cos >= 0.41` relative to parent tangent, `< 30°` bend at vertex 1). Polylines were linearly resampled along arc length to `<= 2.5 mm` spacing (`min_pts = 8`) for smooth spline/curvature evaluation.

## Extracted Branch Table (12 nodes, 11 edges, 6 outlets)

| Edge | Upstream → Downstream | Length (mm) | $R_{\text{in}}$ (mm) | $R_{\text{out}}$ (mm) | Vertices |
|---|---|---:|---:|---:|---:|
| `LMCA` | `root` → `bif_main` | 19.00 | 2.643 | 2.436 | 9 |
| `LAD_prox` | `bif_main` → `bif_lad1` | 13.65 | 2.436 | 1.542 | 8 |
| `LAD_mid` | `bif_lad1` → `bif_lad2` | 9.05 | 1.542 | 1.470 | 8 |
| `LAD_dist` | `bif_lad2` → `lad_dist_tip` | 138.37 | 1.470 | 0.685 | 57 |
| `D1` | `bif_lad1` → `d1_tip` | 50.56 | 0.899 | 0.649 | 22 |
| `D2` | `bif_lad2` → `d2_tip` | 83.63 | 1.122 | 0.751 | 35 |
| `LCx_prox` | `bif_main` → `bif_lcx1` | 29.85 | 1.842 | 1.519 | 14 |
| `LCx_mid` | `bif_lcx1` → `bif_lcx2` | 20.10 | 1.519 | 1.664 | 10 |
| `LCx_dist` | `bif_lcx2` → `lcx_dist_tip` | 97.64 | 1.664 | 0.684 | 41 |
| `OM1` | `bif_lcx1` → `om1_tip` | 69.64 | 0.979 | 0.601 | 30 |
| `OM2` | `bif_lcx2` → `om2_tip` | 60.04 | 0.985 | 0.687 | 26 |

## Multi-Patient VMR Cohort (`exported_assets/vmr_cohort/`, `scripts/import_vmr_cohort.py`)
Nine CT-derived human left coronary trees from the NIH SimVascular VMR (`dataset-svprojects.csv`), converted from `cm` → `m`, junction-trimmed (`cos >= 0.60`, `< 70°` turn), and partitioned into strictly disjoint **training** (`PATIENT_TRAIN_MODELS`) and held-out **evaluation** (`PATIENT_EVAL_MODELS`) splits:

| Model ID | Split | Disease | Sex / Age | Nodes / Edges / Outlets | $R$ Range (mm) | Archive URL |
|---|---|---|---:|---:|---:|---|
| `0073_H_CORO_H` | `train` | Healthy | F / 28 | 12 / 11 / 6 | 0.66–2.67 | [zip](https://www.vascularmodel.com/svprojects/0073_H_CORO_H.zip) |
| `0075_H_CORO_CAD` | `train` | Coronary Artery Disease | F / 50 | 14 / 13 / 7 | 0.53–2.91 | [zip](https://www.vascularmodel.com/svprojects/0075_H_CORO_CAD.zip) |
| `0068_H_CORO_KD` | `train` | Kawasaki Disease | M / 14 | 12 / 11 / 6 | 0.57–4.22 | [zip](https://www.vascularmodel.com/svprojects/0068_H_CORO_KD.zip) |
| `0070_H_CORO_KD` | `train` | Kawasaki Disease | M / 24 | 12 / 11 / 6 | 0.56–4.25 | [zip](https://www.vascularmodel.com/svprojects/0070_H_CORO_KD.zip) |
| `0147_H_CORO_SVGD` | `train` | Saphenous Vein Graft Disease | - / - | 10 / 9 / 5 | 0.48–2.70 | [zip](https://www.vascularmodel.com/svprojects/0147_H_CORO_SVGD.zip) |
| `0169_H_CORO_KD` | `train` | Kawasaki Disease | M / 18 | 10 / 9 / 5 | 0.52–2.78 | [zip](https://www.vascularmodel.com/svprojects/0169_H_CORO_KD.zip) |
| `0170_H_CORO_KD` | `train` | Kawasaki Disease | M / 28 | 10 / 9 / 5 | 0.52–4.39 | [zip](https://www.vascularmodel.com/svprojects/0170_H_CORO_KD.zip) |
| `0066_H_CORO_H` | `eval` | Healthy | F / 63 | 12 / 11 / 6 | 0.60–2.64 | [zip](https://www.vascularmodel.com/svprojects/0066_H_CORO_H.zip) |
| `0076_H_CORO_CAD` | `eval` | Coronary Artery Disease | F / 72 | 12 / 11 / 6 | 0.73–2.67 | [zip](https://www.vascularmodel.com/svprojects/0076_H_CORO_CAD.zip) |

**Segmentation check** (`scripts/check_vmr_segmentation.py`, `results/vmr_segmentation_check.md`):
the root radius of every tree matches its first raw contour. `0076_H_CORO_CAD` is the exception in
placement: its first contour is 7.9 mm outside the aortic wall (the other trees start inside the
aorta), its LAD bridges a 17.6 mm unsegmented stretch between `lc1_segment` and `lc1`, and its
`graft_lima` and `graft_svg` segmentations land on OM1 and D3. `0075_H_CORO_CAD` (`graft1` on LCx)
and `0147_H_CORO_SVGD` (`svg_2` on the LAD) also carry grafts that the twin does not feed.
