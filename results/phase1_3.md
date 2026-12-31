# Digital Twin | Rendering, mechanics and steering

**Decision.** Keep Graph-Guided as the default. The new steering variant lost one arrival across 1,040 paired resting-flow trials and produced two additional timeouts. The evidence does not establish an improvement. No model was trained. The existing rigid benchmark, patient splits, inlet assumptions and force calibration remain in place.

## 1. Complete heart replay

[Watch the 1080p movie](animations/CoronaryOrbit.mp4) or open [the source scene](animations/CoronaryOrbit.blend). The movie adds timing, an orientation inset, outcome labels and a closing hold after rendering. The editable scene contains the underlying shots.

All ten independent releases on the procedural heart were regenerated at 2% flow with seed 1000. Exported RAS coordinates agree with the saved tracks within 0.000501 mm per coordinate. Five guided robots arrived, three reached another outlet and both passive controls timed out. These are illustrative cases. The replay does not model interactions among robots.

The first 15 seconds show the orbit at twice simulation speed. Two 4-second intraluminal views replay the start of a successful LAD run and an LCx attempt that entered the LAD. The camera follows the marker. The end card reports the full runs. The 10 µm markers are enlarged. Trails and markers are drawn through tissue for visibility. The common 2 mm translation is prescribed. Contraction, tracer beads and surrounding anatomy are illustrative.

## 2. Mechanics and patient diagnostics

The moving-frame adapter moves all centrelines together and adds wall velocity to the lab-frame fluid velocity. It preserves relative clearance and branch geometry. The compliance prototype uses a linear area response to a uniform pressure oscillation. Flow along a straight tube accounts for blood stored during expansion. These synthetic inputs test conservation and numerical sensitivity. They do not calibrate a patient or model contraction of a living heart.

| Synthetic 40 mm tube | Transit at 10 ms step | Transit at 5 ms step | Minimum clearance at 5 ms |
|---|---:|---:|---:|
| Rigid | 1.074016 s | 1.074041 s | 595.0 µm |
| Translation | 1.074016 s | 1.074041 s | 595.0 µm |
| Compliance | 1.121605 s | 1.121600 s | 592.3 µm |
| Combined | 1.121605 s | 1.121600 s | 592.3 µm |

The test uses 1 mm reference radius, 25 mm/s cycle-mean speed, 1.2 Hz, 2 mm translation amplitude when enabled, and a synthetic 2% area oscillation from 2,000 Pa times 0.00001 per Pa. A passive marker starts at 40% of the radius. No contacts occurred. Halving the step changed transit by less than 0.026 ms. The [tube scene](animations/TubeStudy.blend) animates the sampled walls and marker positions. Each track stops at its own arrival.

**0068.** At 2% flow, Graph-Guided reached six targets in 18 diagnostic trials using tuning seeds 0–2. All 12 other runs timed out. Six ended in LCx segment 2, five in distal LAD and one in LCx segment 1. The six LCx segment 2 timeouts spent 25.8–26.5 seconds in segment 1. Three D1 attempts timed out in distal LAD. A longer time limit alone cannot correct a missed turn. See [per-run measurements](0068_diagnostics.json).

**0076.** The [segmentation check](vmr_segmentation_check.md) identifies the missing proximal left main and two grafts. The native-root-only flow assumption remains a limitation. No change was made to the cohort or inflow.

**Open work.** A coupled pressure and flow solver for branching compliant arteries, patient-specific deformation data and validation against measured motion are still needed. The synthetic tube test cannot establish performance on a moving patient tree.

## 3. Navigation

Four configurations ran on 400 resting cases each across seven development trees. Early steering reached 78, adaptive steering 81, clearance-aware steering 81 and Graph-Guided 82. The two 81-arrival variants tied on contact-free arrivals. Lower mean contact fraction selected the clearance variant among the new designs. Only that variant advanced to the 20 evaluation seeds.

| Resting flow | Arrivals, Wilson 95% interval | Wrong outlet | Inlet exit | Timeout | Runs with contact | Mean contact steps per run, % |
|---|---:|---:|---:|---:|---:|---:|
| Passive | 16.92% [6.29, 38.22] | 840 | 0 | 24 | 833 | 16.54 |
| Graph-Guided | 18.94% [7.44, 40.45] | 823 | 0 | 20 | 786 | 12.04 |
| Clearance variant | 18.85% [7.38, 40.35] | 822 | 0 | 22 | 785 | 12.21 |

Paired differences for the variant were +1.92 percentage points [1.15, 2.70] versus passive and −0.10 [−0.84, 0.65] versus Graph-Guided. On held-out 0066 and 0076, the difference versus Graph-Guided was +0.83 [−0.37, 2.03]. Intervals use 20 independent seeds. The contact-free success rate moved from 4.81% to 4.90%. Average contact fraction and timeouts increased, failing the promotion rule.

In 228 of 303 tuning wrong turns and 583 of 822 evaluation wrong turns, estimated lateral travel needed exceeded the free-space travel budget at the last recorded approach before the first off-route observation. This diagnostic assumes locally constant speed. Transient segment assignments near forks can change, so this is not proof that those turns were impossible.

[Inspect a gain](navigation_gain.html) and [inspect a loss](navigation_loss.html). These deliberately selected examples use the same release for both controllers. [Full tables](navigation_study.md) cover all trees and disease groups. The resting candidate was newly evaluated. Controls use the original cache. For both reduced-flow scenarios, the new controller calls the original rule unchanged, so its rows reuse that rule's outcomes. They provide no independent evidence of improvement.

## Reproduction

From the repository root, use the project Python for scripts and Blender 5.3 for scene builders. Preserve the original cohort cache.

1. Run `scripts/replay_tracks.py`. Run Blender with `-b -P scripts/coronary_movie.py` for stills and repeat with `-- --video` for the raw video. Run `scripts/finish_orbit.py` with the FFmpeg executable path as its argument. The labels use Windows Segoe UI.
2. Run `scripts/patient_diagnostics.py`, then `scripts/navigation_study.py` and `scripts/navigation_report.py`. The latter needs all nine cached controls under `results/.vmr_cohort_cache`.
3. Run `scripts/study_replays.py` and Blender with `-b -P scripts/tube_scene.py`. The interactive replays are self-contained HTML files.
4. Run Ruff and pytest as specified in the repository instructions.
