# Cardio-Env 2.0

A physics-informed digital twin of the left coronary arterial tree for benchmarking how
magnetically steered **small (5 µm) microrobots** can be navigated to a chosen distal branch.

Blender builds the anatomy (`smoke_blender_export.py`); everything physical runs headless in
NumPy (`cardio_env/`), exposed as a Gymnasium environment with classical baselines and a
statistically honest benchmark.

## Physical regime (read this first)

| Quantity | Value | Source |
|---|---|---|
| Robot radius | 5 µm | config |
| Actuation force | 0.25 nN | F = φ·V·M·∇B with 50 vol% magnetite (4.8e5 A/m), ∇B = 2 T/m |
| Stokes drag (μ = 3.5 mPa·s) | 3.30e-7 N·s/m | 6πμa |
| Free-space self speed | **0.76 mm/s** | F / γ |
| Resting LMCA mean flow | **250 mm/s** | Doppler-typical, ~240 ml/min |
| Patient (VMR) tree inflow | **3.98 ml/s** | same resting inflow for every patient (250 mm/s through the procedural 2.25 mm inlet); not scaled by the patient's inlet width |
| Particle Reynolds number | ~1e-5 – 1e-3 | ρ·v_rel·2a/μ |
| Brownian step (20 ms) | ~16 nm | √(2Dt), D = 1.3e-14 m²/s — negligible vs mm lumen |

A small robot is >300× slower than resting coronary blood. It **cannot swim upstream or
"fight" the flow**; the only lever is *lateral*: which streamlines it rides into each
bifurcation. The benchmark therefore spans flow regimes, from rest flow (where no controller
beats passive drift) to proximal balloon occlusion (2% flow), where steering decides the
outcome.

Physics modelled:

- **Hemodynamics.** Poiseuille tree hydraulics. Branch flows come from integrated r⁻⁴
  resistance, with a nonlinear pressure drop across the LAD stenosis. The velocity profile is
  a blunted Womersley-style profile with no-slip at the wall. Coronary flow is
  diastolic-dominant. Flow accelerates through the stenosis by continuity, and there is
  radial inflow where the vessel tapers, so streamlines keep their normalised radius.
- **Robot.** Overdamped Langevin dynamics with near-wall hindered mobility (Faxén parallel,
  Brenner normal) and Stokes–Einstein Brownian noise. The integrator re-chooses every
  sub-step from the local flow, so the deterministic drift never moves a robot more than
  min(0.2 mm, R/4) in one sub-step, even while flow accelerates within a control period.
  Wall contact is geometric: a robot within 1 nm of the wall counts as touching it, whether
  or not it needed projecting back.
- **Geometry.** The lumen is a union of variable-radius tubes, queried by signed distance, so
  points near the carina are not misread as wall penetration. Wall contact is enforced by
  projecting the robot back inside the lumen.

## Task and observations

`CardioNavEnv` (Gymnasium id `CardioNav-v0`):

- **Episode.** A catheter releases the robot in the LMCA at a random point inside a disk of
  0.5 R and at a random cardiac phase. Episodes end with `success`, `wrong_outlet`,
  `exited_inlet` or `timeout` (30 s). Control runs at 50 Hz, i.e. imaging rate.
- **Action.** A normalised force vector inside the unit ball.
- **Observation (16-D, all from *sensed* state).** Position and goal offset in units of 5 cm,
  vessel tangent, log₁₀(|v_flow| / v_self), radial offset / R, clearance / R, and the
  cardiac phase as sin/cos.
- **Distribution shifts** (`DistributionShiftConfig`). Viscosity, heart rate, pulsatility,
  flow level, actuation strength, localisation noise, and flow-sensing noise.

## Planners

| Planner | Idea |
|---|---|
| `PassiveDriftPlanner` | zero actuation: the reference every controller must beat |
| `GradientOnlyPlanner` | full thrust straight at the goal (flow-blind) |
| `FlowAwarePotentialPlanner` | goal attraction + cross-flow cancellation + wall repulsion |
| `GraphGuidedPlanner` | **streamline selection**: for each bifurcation on the shortest path, compute the dividing streamline from the flow split and servo laterally into the region that feeds the target child |
| `CBFSafetyFilter(planner)` | robust control-barrier-function filter around any planner. Its margins are sized from the sensor noise spec (k·σ on position and on flow, using a k-σ bound on the true flow speed). They also budget the second-order drift of a force held for a whole control period. If noise leaves no certified safe set, the filter falls back to a floor and counts it in `uncertified`; the report lists those cells |
| `RiskAwareGraphCBFPlanner` | `CBFSafetyFilter(GraphGuidedPlanner())` |

## Results

Full tables with 95% intervals: [`results/phase4_benchmark.md`](results/phase4_benchmark.md).
Each cell is 5 targets × 20 evaluation seeds. The evaluation seeds are disjoint from the
tuning seeds.

One seed fixes the release point, cardiac phase and noise stream for all five targets, so
episodes that share a seed are not independent (a passive tracer follows the same path
whatever its target). The statistics therefore treat seeds as the sampling unit:

- Success intervals are Wilson intervals at n_eff = number of seeds, a bound that holds for
  any within-seed correlation.
- Planner-versus-passive comparisons are paired by (seed, target), with a t-interval over
  seeds.

The main findings (balloon = 2% flow; "pp" = percentage points, paired against passive drift):

1. **At rest flow, no controller beats passive drift.** Every paired difference is within
   ±5 pp and its interval includes 0. The outcome is set by where the catheter releases the
   robot. That is the physically correct result for sub-nN actuation against ~0.25 m/s blood.
2. **Under balloon occlusion, streamline selection is the only strong controller.**
   - It reaches 80% success [58, 92], +69 pp [+60, +78] over passive drift, with no timeouts.
   - The best local planner manages 51%.
   - Under the combined shift scenario it still reaches 70%, +57 pp [+47, +67].
   - At 10% flow every controller is weak; streamline selection is best at +24 pp.
3. **The CBF filter is a safety layer, not a steering strategy.**
   - In every reduced-flow scenario it cuts wall contact to under 0.4% of steps for every
     planner. For the flow-blind planner under balloon occlusion that is down from 74%.
   - At rest flow it cannot: sub-nN force loses to full blood flow, so filtered planners
     still touch the wall in 4–6% of steps (unfiltered ones in 4–16%).
   - For that planner, avoiding contact also lifts success from 10% to 51%, because a robot
     pinned to the wall sits in near-zero flow until timeout.
   - For the flow-aware planner the gain is smaller (38% → 44%, overlapping intervals).
   - At 10% flow the filter mostly turns wall-stuck timeouts into wrong-outlet outcomes.
   - It changes nothing for streamline selection, which already keeps ~0.6 mm from the wall.
   - Its margins grow with k·σ of the sensor noise. Across a measured sweep on `EVAL_SEEDS`
     under 2% balloon flow (`results/cbf_tradeoff_sweep.md`), `Risk-Aware Graph + CBF` matches
     `Graph-Guided` (`80.0% [58.4, 91.9]`) with `0` uncertified steps for `σ_pos ≤ 100 µm`
     (`k ∈ {1, 2, 3}`), and at `σ_pos = 250 µm` (`76.0%` baseline) drops to `72.0% [50.1, 86.8]`
     (`−4.0 pp [−7.8, −0.2]`) with `1,531` uncertified steps at `k = 3` as `3σ_pos = 750 µm`
     exceeds the safe margin in narrow distal vessels. Every step where noise leaves no
     certified safe set is counted and listed in the report; none occurred in the main
     4-scenario benchmark.

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt pytest ruff
.venv\Scripts\python.exe -m pytest -q                       # ~20-45 s
.venv\Scripts\python.exe demo_phase4_baselines.py --quick   # ~2 min benchmark
.venv\Scripts\python.exe demo_phase4_baselines.py           # full benchmark, 13.1 min measured
```

```python
import gymnasium as gym
import cardio_env  # registers CardioNav-v0
from cardio_env import DistributionShiftConfig

env = gym.make("CardioNav-v0", target_tip="om1_tip")
obs, info = env.reset(seed=0, options={"shift_cfg": DistributionShiftConfig(flow_scale=0.02)})
```

## Testing philosophy

Expected values in `tests/` come from independent oracles, never from running the code:

- hand arithmetic, such as the force and Faxén/Brenner values
- closed forms, such as the parabolic dividing-streamline flux integral and the Wilson interval
- synthetic geometries with exact answers: straight, tapered and Y-bifurcation tubes

Planner claims are asserted with non-overlapping confidence intervals over many episodes,
never on a single tuned seed. `scripts/mutation_check.py` injects 36 listed bugs into the
physics, hydraulics, geometry, CBF, planner, environment, statistics, RL and importer code and
runs the suite against each; it catches all 36 (`results/mutation_check.md`). The first run
caught 24; `tests/test_regression_oracles.py` adds oracle tests for the 12 that got through.

## Known limitations

- Both procedural (`anatomy="procedural"`, default) and patient-derived CT coronary trees
  (`anatomy="patient_vmr"`, NIH SimVascular VMR `0066_H_CORO_H`, 12 nodes / 11 edges / 6
  outlets; see `exported_assets/PATIENT_DATA_PROVENANCE.md`) are supported. Junctions remain
  a union of capsules, so the parent vessel's distal cap forms a low-flow pocket at the outer
  wall of each bifurcation.
- Held-out patient `0076_H_CORO_CAD` starts 7.9 mm downstream of its aortic ostium (the left
  main was not segmented), and two bypass grafts land on its tree. Under the shared resting
  inflow its 1.13 mm root runs at 0.98 m/s against 0.07-0.18 m/s in the other trees
  (`results/vmr_segmentation_check.md`). Read its results as a narrow, graft-fed CAD tree fed only
  through the native root.
- Flow is quasi-steady and lubrication-style: curvature-driven secondary (Dean) vortices at
  bends are modelled via a divergence-free no-slip mode scaled by `De^2 / (1152 + De^2)`,
  while full 3D flow separation at sharp bifurcations is not modelled.
- Near-wall *advection* lag uses the Goldman–Cox–Brenner sphere-in-shear factor
  `1 - (5/16) (a/h)^3` (capped at `a/h = 0.95`) on the wall-parallel flow component, alongside
  Faxén/Brenner hindered actuation and diffusion.
- Near-wall integration uses a Heun predictor-corrector drift step and an adaptive `50 µm`
  sub-step cap whenever wall clearance `< 100 µm` (vs. `0.2 mm` in the bulk lumen). Across
  nine near-wall releases (`15–45 µm` clearance), default integration matches a `25 µm`
  reference on every outlet and within `0.4%–13.3%` on transit time (median `2.1%`).
- Phase 5 RL baselines (`results/phase5_*.md`, `results/patient_vmr_benchmark.md`): on the
  procedural tree under 2% balloon flow (`EVAL_SEEDS`), unprivileged/scratch PPO reaches
  `13–21%`, whereas `BC+PPO (GNN)` reaches `80.0% [58.4, 91.9]` (`79.0%` contact-free,
  `0.00%` contact) and `Residual GNN+PPO` reaches `80.0% [58.4, 91.9]` (`68.0%` contact-free;
  `70.0%` under `Balloon + shifts`). Zero-shot transfer to the unseen 6-outlet VMR patient
  tree yields `60.8% [39.4, 78.8]` (`Balloon 2%`) and `40.0% [21.9, 61.3]` (`Balloon + shifts`)
  for `Residual GNN+PPO` (vs. `59.2%` / `38.3%` `Graph-Guided`), while standalone `BC+PPO (GNN)`
  drops to `23.3% [10.1, 45.1]` (`Balloon 2%`). No RL policy beats streamline selection
  (`Graph-Guided`) on success, on the procedural tree, the 9-patient cohort
  (`results/vmr_cohort_benchmark.md`) or held-out patients; the residual policy only raises
  contact-free success on the procedural tree (`59.0%` -> `68.0%`, overlapping CIs), and the
  multi-anatomy SE(3)-invariant residual policy is worse on held-out patients
  (`-6.2 pp [-9.3, -3.2]`, `results/phase7_invariant_multi_anatomy_ppo.md`).

## Figures

Generated by `scripts/render_figures.py` into `results/figures/`. Each image carries a title and a
caption under it explaining what it shows and how to read it. Path renders replay real
episodes with a fixed rule (seed `EVAL_SEEDS[0]` = 1000, Balloon 2% flow, every distal outlet),
so they are examples, not selected successes; success rates come from the benchmark reports.

- `vmr_cohort_gallery.png`: all 9 patient trees, Graph-Guided path to each outlet coloured by
  outcome.
- `heldout_paths_0066_H_CORO_H.png`, `heldout_paths_0076_H_CORO_CAD.png`: Passive, Graph-Guided,
  zero-shot residual PPO and the multi-anatomy residual PPO on the two held-out trees. On 0076,
  for 5 of 6 targets every active planner follows the main trunk to the LAD tip and stays there
  until timeout, matching its low Graph-Guided rate (`21.7%`).
- `vmr_cohort_success.png`: per-tree Balloon (2%) success with Wilson 95% CIs.
- `phase7_learning_curve.png`, `phase7_vs_graph_guided.png`: task 5 tuning curve and held-out
  paired differences against Graph-Guided.

![VMR cohort gallery](results/figures/vmr_cohort_gallery.png)

## Phases 1–9 extensions (elastic network, moving walls, planned release, Blender replays)

Additional experimental modules keep the rigid baseline and `GraphGuidedPlanner` as the default:

- **Elastic storage & moving walls** (`cardio_env/network.py`, `cardio_env/pulsing.py`):
  `PulseNetwork` solves periodic linear mass balance with half-segment resistances and midpoint
  elastic reservoirs (256-sample cycle; nodal residual `< 8e-13` of mean inflow; grid doubling
  changes edge flows `< 0.069%`). Enabling both `network_enabled` and `moving_walls` updates
  luminal radii and radial wall velocity during sensing, near-wall integration, and projection
  while keeping centrelines, hydraulic resistance, and branch topology fixed
  ([`results/Phases4-9.md`](results/Phases4-9.md), [`results/Replay0066.md`](results/Replay0066.md)).
- **Planned release & anticipation studies** (`cardio_env/release.py`, `cardio_env/anticipation.py`):
  - Rigid-baseline clearance/anticipation variants did not pass the promotion rule
    ([`results/navigation_study.md`](results/navigation_study.md),
    [`results/phase1_3.md`](results/phase1_3.md)); `GraphGuidedPlanner` remains the default.
  - On the moving-wall 9-tree cohort (`EVAL_SEEDS` `1000..1019`, 52 outlets, 1,040 episodes/cell;
    [`results/MovingWalls.md`](results/MovingWalls.md)), `Planned guided` reaches `55.58% [34.71, 74.64]`
    under `Balloon (2%)` (`+5.19 pp [+3.82, +6.57]` vs. `Graph-Guided` `50.38%`, with `220` vs.
    `193` timeouts), `48.85% [28.97, 69.10]` under `Balloon + shifts` (`+6.73 pp [+4.46, +9.00]`),
    and `30.87% [15.15, 52.75]` at `Rest (100%)` (`+12.02 pp [+10.22, +13.82]` vs. `Graph-Guided`
    `18.85%`, `718` wrong outlets, `10.64%` contact steps).
  - Independent resting offset sensitivity (`seeds 2200..2219`, 4,160 episodes;
    [`results/Offset.md`](results/Offset.md)): `Full` planned release reaches `30.87% [15.15, 52.75]`
    vs. `Half` `25.87% [11.75, 47.76]` (`-5.00 pp [-7.65, -2.35]`) and `Graph` `19.33% [7.67, 40.87]`.
  - These release studies use hypothetical radius/timing scatter and have not been validated against
    measured patient flow traces, cardiac motion, or experimentally tracked devices.
- **Blender replays & deliverables** (`results/animations/`, tracked via Git LFS): whole-heart and
  intraluminal coronary replays (`HeartReplay.mp4`, `CoronaryRefined.mp4`, `CoronaryTracked.mp4`,
  `CoronaryCloseup.mp4`, `CoronaryContinuous.mp4`, `CoronaryOrbit.mp4`, editable `.blend` scenes,
  and `results/CardioTwin-deliverables.zip`).

## Clinical realism & 3D Navier–Stokes cross-validation (`clinical_realism=True`)

Full measured tables: [`results/realistic_clinical_validation.md`](results/realistic_clinical_validation.md)
(reproducible via `.venv\Scripts\python.exe scripts/run_realistic_validation.py`).

Passing `CardioNavEnv(..., clinical_realism=True)` switches from the legacy idealized benchmark defaults
to patient-grounded clinical boundary conditions, CT surface-mesh containment, and bypass-graft hydraulics:

1. **SimVascular clinical 24-outlet intramyocardial LPN (`cardio_env/clinical_bc.py`).**
   Solved directly from the NIH SimVascular `0066_H_CORO_H` clinical package (`inflow.flow` `5.00 L/min`
   cardiac output, `rcrt.dat` aortic Windkessel, and 24 Kim et al. 2010 `cort.dat` intramyocardial
   coronary Windkessels at `μ = 4.00 mPa·s`):
   - Ascending aortic pressure: **`128.1 / 86.8 mmHg`** (mean `104.8 mmHg`).
   - Left coronary (`LCA`) mean inflow: **`134.1 mL/min` (`2.234 mL/s`)**, diastolic-dominant
     (`0.98..3.06 mL/s`), correcting the legacy `238.6 mL/min` (`3.98 mL/s`) overestimate (`0066` LMCA
     mean speed drops from `18.1 cm/s` to `10.2 cm/s`); `RCA` mean inflow is `91.7 mL/min` (`4.52%` CO total).
   - Epicardial wall area distensibility uses human IVUS values (`1.5e-5 Pa⁻¹` healthy/KD,
     `0.5e-5 Pa⁻¹` calcified CAD/SVGD).
   - Clinical microvascular resistances concentrate flow in the main trunks (`lad_dist_tip` `35.6%`,
     `lcx_dist_tip` `31.6%`) vs. narrow side branches (`d1_tip` `5.6%`, `om1_tip` `5.1%`).
2. **3D Finite-Element Navier–Stokes bifurcation cross-validation (`cardio_env/cfd_3d.py`).**
   Stabilized P1–P1 SUPG/PSPG 3D incompressible Navier–Stokes solved on the CT-segmented `0066`
   `LMCA → LAD + LCx` tetrahedral mesh (`12,542` vertices, `56,463` tetrahedra):
   - Across a 49-point upstream cross-sectional release disk (`R = 2.45 mm`, `5 µm` robot, `0.25 nN`),
     3D-CFD vs. 1D-twin passive branch-capture agreement is **`85.7%`** at `Rest (100%)` (`101 µm`
     dividing-streamline offset difference; `23.8%` cross-sectional velocity $L_2$ difference from
     non-circular CT lumen geometry) and **`77.6%`** at `Balloon (2%)` (`604 µm` offset shift).
   - Under `Balloon (2%)` with `0.25 nN` lateral actuation, `Steer-LAD` reaches `100.0%` capture in
     both 3D CFD and 1D (`100.0%` agreement), and `Steer-LCx` reaches `100.0%` in 3D CFD vs. `79.6%` in 1D.
3. **Watertight CT lumen surface-mesh containment (`exported_assets/patient_vmr_0066_lumen.stl`).**
   Across `30` `Balloon (2%)` episodes (`EVAL_SEEDS` `1000..1004` × 6 outlets), the legacy capsule union
   allowed `190 / 28,346` trajectory samples (`0.67%`, up to `+1.313 mm` at acute diagonal/marginal
   carinas) outside the SimVascular CT lumen surface (`66.7%` apparent success). Enabling exact VTK
   signed-distance mesh projection yields **`0 / 42,355` samples outside** (`max signed distance = -5.0 µm`,
   matching the `5 µm` robot radius) and a more realistic **`50.0%`** success rate.
4. **Truncated-ostium & bypass-graft hydraulics (`0076_H_CORO_CAD`).**
   Murray physiological wall-shear scaling (`τ_w = 1.5 Pa`) plus Kirchhoff multi-source inflows for
   `graft_lima → OM1` and `graft_svg → D3` (`66.3 mL/min` graft supply) eliminate the legacy `98.3 cm/s`
   truncated-root inlet jet down to **`10.6 cm/s`** (`25.8 mL/min` native inflow). On `EVAL_SEEDS`
   (`1000..1019`), `Graph-Guided` under `Balloon (2%)` achieves `16.7% [6.1, 37.9]` (`0` wrong outlets,
   `0.00%` contact) vs. `2.5% [0.3, 20.0]` Passive (`+14.2 pp [+11.3, +17.0]`).

## Layout

```
cardio_env/      digital_env (geometry, Kirchhoff graft hydraulics, CT SDF), physics, gym_env,
                 clinical_bc (SimVascular Kim-2010 coronary LPN), cfd_3d (3D SUPG/PSPG FEM NS),
                 planners, benchmark, viz, network, pulsing, anticipation, release, graph_rl, rl_ppo
scripts/         VMR clinical/mesh extractors, 3D CFD & cohort benchmarks, mutation check, Blender scenes
tests/           pytest suite (oracle-based, including LPN circuit, Kirchhoff graft & 3D Poiseuille PDE)
exported_assets/ topology JSON, SimVascular clinical BCs, watertight CT lumen STL (Git LFS), 3D tet mesh
results/         generated benchmark & 3D CFD validation reports, figures, and Git-LFS Blender animations
```

`architectural_decision_and_simulation_framework.md` is the original design rationale. Where
its numbers differ from this README (for example, nanobot Reynolds numbers), the
implementation and this README are authoritative.
