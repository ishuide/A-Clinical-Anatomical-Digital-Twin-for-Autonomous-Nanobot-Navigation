# Coronary navigation | Phases 4–9

## Decision

Keep standard Graph-Guided as the default. The planned release improved observed success under reduced flow, but produced additional timeouts. At rest the interval for the gain includes zero. No model was trained. The original nine-planner benchmark and patient split remain unchanged.

## Deployment and cohort runs

The paired pilot used all 52 outlets on nine existing trees, fresh seeds 2100–2102, four conditions and two physics models. Each model ran four designs per condition and three extra resting ablations, giving 2,964 episodes per model. Seeds share randomness across outlets. Each group has three independent seed clusters, making statistical intervals especially wide. These exploratory comparisons have no multiplicity correction. They do not replace the 20-seed benchmark.

| Elastic storage | Graph | Planned passive | Planned guided | Guided minus Graph, pp (paired 95%) | Wrong / exit / timeout | Any contact | Contact-free arrival |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rest | 29 | 38 | 41 | +7.69 [−9.53, 24.92] | 114 / 0 / 1 | 105 | 10 |
| Sensor noise | 29 | 38 | 41 | +7.69 [−9.53, 24.92] | 114 / 0 / 1 | 119 | 6 |
| Reduced flow | 71 | 31 | 87 | +10.26 [2.96, 17.55] | 36 / 0 / 33 | 1 | 86 |
| Reduced flow with shifts | 59 | 32 | 77 | +11.54 [1.98, 21.09] | 55 / 0 / 24 | 2 | 77 |

Each count is out of 156. Failure and contact columns refer to planned guided runs. At rest, active steering added 1.92 pp [−2.85, 6.70] over planned passive drift at identical starts. With reduced flow it added 35.90 pp [23.87, 47.92]. At rest, precise release reached 53 targets. Wider positioning scatter alone reached 43, wider timing scatter alone reached 48, and both reached 41. Radius and timing scatter are hypothetical sensitivity settings. Real deployment precision has not been measured. Noisy standard and planned starts share seeds but the latter redraw their initial observation after repositioning.

Open CoronaryAudit.html offline for pooled, split, disease and tree summaries. It reports Wilson bounds at three effective seeds and paired Student t intervals by seed. Raw rates, costs and clearance are in audit_summary.json. Timing depends on concurrent machine load.

## Mechanics and anatomy

PulseNetwork solves periodic linear mass balance using half-segment hydraulic resistances and a midpoint elastic reservoir per segment. Terminal conductance follows the original radius-cubed law. A prescribed inflow drives a 256-sample cycle. Pressure is offset to match the original mean inlet. Relative area compliance is a synthetic 0.00001 per Pa. Segment flow interpolates between inlet and outlet, and area alters axial speed. Resistance, branch geometry and collision boundaries stay fixed. Reservoir pressure represents the segment average. This model lacks local wall velocity, moving contact surfaces, 3D junction recirculation and cardiac tissue mechanics.

Maximum nodal residual divided by mean inflow was below 8e-13. Doubling the grid to 512 changed sampled edge flows by less than 0.069% of mean inflow across all trees at rest. Synthetic tests check a symmetric junction, volume storage and convergence to the analytic sinusoidal tube response.

The VMR 0073 atlas uses exported left coronary geometry and circular sections derived from right coronary and aortic contours. It preserves gaps and uncapped ends. The enlarged illustrative robot and cells appear in the existing successful joint-release film. The projected locator follows 241 positions at 24 fps from the original replay. No audit result changes that film. The atlas is a vessel view. Patient-specific heart surfaces, valve motion and cardiac deformation remain unavailable.

## External checks and open work

source_check.json compares resampled vertices with nearest original contour centres and area-equivalent radii. Sampling gaps, nearby branches and smoothing affect distances. These are source checks only. All nine trees use the same imposed 238.56 mL/min inlet. A historical cine-densitometry study reported 88 mL/min average left coronary flow (https://pubmed.ncbi.nlm.nih.gov/130321/). The 2.71-fold discrepancy motivates sensitivity testing. The samples and measurement methods differ, so the historical mean cannot calibrate individual patients. No independent flow traces, matched moving-wall data or tracked robot experiments were available to validate the model.

Keep 0076 flagged for missing proximal anatomy and bypass inflows. Preserve 0068 timeouts. Before promotion, evaluate a frozen candidate across more seeds and independent anatomies, check reduced-flow timeouts, and measure deployment uncertainty. Full nine-planner replication remains open. The dashboard only explores the completed simulation records.

## Reproduction

Use the project Python environment at the repository root. Run scripts/cohort_audit.py with PULSE unset and again with PULSE=1. Existing complete JSON batches in results/audit and results/pulse_audit are reused. Use empty output folders for a changed protocol. Run scripts/source_check.py with the local raw contours. With the existing lcx_refined.json and CoronaryRefinedClean.mp4, run Blender 5.3 in background with scripts/atlas_scene.py and run scripts/audit_report.py. Run Ruff and pytest. The dashboard embeds its assets and requires no server.
