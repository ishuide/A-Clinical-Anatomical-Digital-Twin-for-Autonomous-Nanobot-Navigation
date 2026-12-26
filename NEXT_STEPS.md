# Next steps (handoff to Antigravity)

Working branch: `cardio-env-2` (local branch renamed from `main` to match `origin/cardio-env-2`).
Follow `AGENTS.md` for every task: 5 um robots only, `TUNING_SEEDS` / `TRAIN_SEEDS` / `EVAL_SEEDS`
kept disjoint, oracle-based tests, and quote only numbers from verified runs. Run
`.venv\Scripts\ruff.exe check .` and `.venv\Scripts\pytest.exe -q` before finishing any task.
One task per commit.

## Active roadmap — full heart, physiology and navigation

### Execution status

See [the run report](results/phase1_3.md) and [paired tables](results/navigation_study.md).

- Phase 1 rendered. The whole-heart replay includes illustrative contraction, a prescribed
  translation and two intraluminal shots. Use the separate movie composer for captions.
- Phase 2 partially verified. Rigid translation works across forks. Compliance is limited
  to a synthetic straight tube. Next, solve pressure and storage consistently at a fork
  and validate against an independent reference before extending to patient anatomy.
- Phase 3 tested on the rigid baseline. Keep Graph-Guided. The clearance variant failed
  the promotion rule. Reduced-flow rows reuse the unchanged controller's cached results.
  The branch and 0076 decisions remain open. Training remains paused.

Planning baseline `f0a2049`. These are new work phases. Historical task and benchmark
numbers below stay unchanged. Start with 1.1 and use one commit per numbered task.
Keep training paused throughout. Skip the branch and 0076 decisions below.

### Phase 1 — Make coronary navigation visible in Blender

**Goal.** A viewer can follow one robot through a fork, understand why another
misses and see where both paths sit on the whole heart.

1. **Lock the replay data.** Use `scripts/simulate_complete_heart.py` and the existing
   [tracks](results/animations/complete_heart_runs.json) as the reference. Keep seed
   1000, 2% flow, both trees and all ten independent runs. Export release phase,
   heartbeat period, sample times, physical radius, target, final branch and outcome.
   Check units (RAS, mm), increasing timestamps and terminal positions. Confirm the
   reference tally of five arrivals, three wrong outlets and two passive timeouts.
2. **Storyboard and preview.** Extend `scripts/render_complete_heart.py`. Start with
   a whole-heart orbit, highlight the left and right trees, then follow a successful
   LAD run and replay a missed LCx fork from inside the artery. Finish with a map of
   all outcomes. Keep a small orientation view during close-ups. Preview the opening,
   fork, posterior view and ending before rendering the movie. Move labels off anatomy.
3. **Animate and shade.** Improve myocardium, lumen and vessel materials. Bind heart,
   vessels, trails and markers to one illustrative deformation so they move together.
   Show tracer particles, direction arrows and an enlarged robot with a 10 µm diameter
   scale reference. Label illustrative motion and tracer effects. If release phases
   differ, use separate synchronised shots or a static overview. Never imply interaction
   between independent trajectories. Preserve the original integration samples.
4. **Deliver and check.** Save a new editable Blender scene, 1080p MP4 and preview
   stills under a distinct output name. Offer 4K after measuring preview render cost.
   Check camera clipping, text contrast, playback speed, frame count, clock and
   outcome timing. Reopen the saved scene and decode the movie end to end.

**Exit check.** Compare sampled marker centres against the transformed source tracks
at release, forks and termination. Show failures, enlargement, flow level and the
illustrative heartbeat on screen. Keep the original movie available for comparison.

### Phase 2 — Test how heart motion and flow affect the simulation

**Goal.** Separate the effects of moving anatomy, changing vessel radius and flow
assumptions. Keep the current rigid model available as the default reference.

1. **Audit the existing model.** In `cardio_env/physics.py` check the existing
   diastolic waveform, cycle mean, pressure drop and branch flow balance using
   closed-form straight, tapered and symmetric fork fixtures. Characterise the
   low-flow pocket at junction caps. Record current time-step sensitivity and cost.
2. **Diagnose patient outliers.** For 0068, map timeout locations, local velocity,
   distance remaining and residence time by outlet. For 0076, document the missing
   proximal segment, grafts and inlet assumptions against the segmentation report.
   Keep both patients in the cohort. Defer any 0076 boundary or split change.
3. **Prototype moving geometry.** Add an optional time-dependent centreline and
   consistent wall velocity in `digital_env.py` and `physics.py`. Test rigid translation,
   zero motion, cyclic return, branch continuity, clearance and wall-relative contact.
   Separate motion of the vessel from motion of fluid relative to it.
4. **Prototype compliance.** Add an optional pressure–area relation with documented
   parameter sources and units. Check positive radii, the rigid limit and volume
   conservation (inflow minus outflow equals the rate of volume change). Compare
   rigid, motion only, compliance only and combined cases on identical tuning runs.
   Halve the integration step and quantify changes in transit time and contact.
5. **Connect physics to Blender.** Export time-aligned geometry, velocity and robot
   positions from the same simulation. Replace Phase 1 illustrative motion where
   supported. Keep surrounding anatomy clearly labelled. Record model version,
   configuration, seed, runtime and validation limits with every replay.

**Exit check.** Define numerical tolerances from independent fixtures before running
comparisons. Require rigid-mode regression tests, conservation and convergence checks
to pass. If an extension fails, keep it experimental and use the verified rigid
reference in Phase 3. Report synthetic verification separately from patient validation.

### Phase 3 — Improve navigation without additional training

**Goal.** Reduce wrong turns at resting flow without trading them for wall contact,
inlet exits or timeouts. Keep radius 5 µm and maximum force 0.25 nN.

1. **Build a failure map.** Use development anatomies and tuning seeds to log first
   divergent branch, distance to fork, cross-stream offset, time available, required
   lateral travel and contact. Separate late steering, ambiguous junction geometry
   and long residence times. Flag estimated reachability as a diagnostic only.
2. **Test one change at a time.** In `cardio_env/planners.py` compare current
   Graph-Guided with earlier fork targeting, then flow-dependent lookahead, then
   clearance-aware steering. Test symmetric and asymmetric forks with known branch
   directions, mirrored coordinates and zero actuation. Use only observations
   available at decision time. Retain unsuccessful variants in the comparison log.
3. **Freeze before evaluation.** Select settings with `TUNING_SEEDS` on development
   trees only. Keep 0066 and 0076 out of selection. Freeze the physics version,
   controller, thresholds and analysis before opening new evaluation results.
   Treat the existing nine-tree benchmark as a historical comparison. If physics
   changes, rerun all comparators under identical conditions.
4. **Run the cohort.** Compare Passive Drift, original Graph-Guided and the frozen
   candidate on all nine trees, every outlet, Rest, Balloon (2%) and Balloon + shifts.
   Use matched `EVAL_SEEDS` 1000–1019. Report pooled, per-tree and disease-group
   results, with the two held-out trees separately identified. Show representative
   matched success and failure replays using the Phase 1 camera setup.

**Exit check.** Report success and contact-free success with Wilson 95% intervals
at 20 seeds, paired Student-t intervals by seed versus Passive Drift and Graph-Guided,
wrong outlets, inlet exits, timeouts, contact steps, episodes with any contact,
clearance, transit time and compute cost. Proposed promotion rule: the resting-flow
success difference versus Graph-Guided has a positive lower 95% bound, contact-free
success does not drop and wall-contact rate and timeout count do not increase.
Inspect reduced-flow regressions separately. Otherwise retain Graph-Guided and
document the trade-offs. No training job follows automatically.

## Done (since baseline `7458a4d`)
- Phase 5 RL baselines: MLP-PPO, domain-randomised CBF-PPO, GATv2 GNN+PPO, residual GNN+PPO,
  BC-warmstarted GNN+PPO (`results/phase5_*.md`). None beats streamline selection on success
  (best: 80.0% [58.4, 91.9], +0.0 pp vs Graph-Guided).
- CBF k-sigma x position-noise trade-off sweep (`results/cbf_tradeoff_sweep.md`).
- Deterministic success/failure 3D comparison episodes.
- Near-wall Heun drift step + adaptive 50 um cap, Goldman-Cox-Brenner advection lag,
  Dean secondary flow at bends.
- SimVascular VMR patient tree `0066_H_CORO_H` benchmarked (`results/patient_vmr_benchmark.md`);
  9-patient VMR cohort imported (`exported_assets/vmr_cohort/`).
- WIP committed in `74228af`: SE(3)-invariant graph observations and `MultiAnatomyCardioEnv` (verified in `.venv`: 134 passed, ruff clean).

## 1. Verify the WIP commit in the project venv (DONE)
- Ran `.venv\Scripts\pytest.exe -q tests/test_rl_ppo.py tests/test_patient_anatomy.py` (22 passed), `.venv\Scripts\ruff.exe check .` (clean), and `.venv\Scripts\pytest.exe -q` (134 passed).

## 2. CodeRabbit pass (SKIPPED - CLI WebSocket error)
- `coderabbit review --base-commit 7458a4d --agent` failed with `con_err: webSocket connection failed` (non-recoverable); skipped per user instruction.

## 3. GitHub branch layout (USER DECISION, do not do)
`cardio-env-2` and GitHub `main` (older project, paper, UQ section) share no history. Wait for
the user to choose between making `cardio-env-2` the default branch and merging into `main`.

## 4. Evaluate the rest of the VMR cohort (DONE)
- `results/vmr_cohort_benchmark.md` (all 9 trees, EVAL_SEEDS, Kaggle CPU, 264.9 min). Pooled
  Balloon (2%): Graph-Guided 50.3% [30.2, 70.3] vs Passive 13.7% (+36.6 pp [+34.7, +38.6]);
  zero-shot Residual GNN+PPO +0.2 pp [-0.7, +1.1] vs Graph-Guided; BC+PPO -34.8 pp.
- Fixed first: stray `0075` centreline contour (importer), patient inflow fixed at 3.98 mL/s
  instead of scaling with inlet width (crashed `0070`, inflated Kawasaki trees). 0066 rerun:
  `results/patient_vmr_benchmark.md`.
- Known limits: `0068` (KD, wide aneurysm, low speed) times out often; `0076` has the smallest
  inlet (1.13 mm) and the lowest Graph-Guided success (21.7%); not investigated further.

## 5. Train on the SE(3)-invariant, multi-anatomy setup (DONE, negative result)
- `results/phase7_invariant_multi_anatomy_ppo.md`: 1.536 M steps, 106.8 min on Kaggle CPU;
  learning curve flat (tuning success 60.0-62.5% vs Graph-Guided 61.3% on the same 80 episodes).
- Held-out 0066 + 0076, Balloon (2%): 34.2% [17.5, 55.9] vs Graph-Guided 40.4% [22.2, 61.7],
  paired -6.2 pp [-9.3, -3.2] (worse). Balloon + shifts: -2.1 pp [-4.9, +0.7]. It does not
  beat Graph-Guided; the procedural zero-shot residual stays level (+0.4 pp [-1.6, +2.4]).

## 6. Make the mutation-testing claim reproducible (DONE)
- `scripts/mutation_check.py` + `results/mutation_check.md`: 24 / 36 injected bugs caught (the
  earlier "35 / 35" had no script and is not reproduced). README reworded to the measured number.
- Follow-up done: `tests/test_regression_oracles.py` covers the 12 survivors; the check now
  catches 36 / 36. One new test first passed vacuously (`pytest.approx` adds abs=1e-12, larger
  than a 2.6e-14 m^2 variance); tiny-valued approx checks now pass `abs=0.0`.

## 7. README RL summary (DONE)
- README RL paragraph now states that no RL policy beats streamline selection on success, with
  the contact-free gain (59.0% -> 68.0%, overlapping CIs), and quotes the post-inflow-fix 0066
  numbers.

## Follow-ups
- Check `0076_H_CORO_CAD` inlet against its raw segmentation (DONE): `results/vmr_segmentation_check.md`
  (`scripts/check_vmr_segmentation.py`). The 1.13 mm root radius is faithful to the raw first
  contour (area-equivalent 1.12 mm), but that contour sits 7.9 mm outside the aortic wall, while
  every other tree starts 2.8-8.7 mm inside the aorta. The ostium and proximal left main were not
  segmented. With the shared 3.98 mL/s inflow this gives 0.98 m/s at the 0076 inlet against
  0.07-0.18 m/s elsewhere. The LAD also joins `lc1_segment` to `lc1` across a 17.6 mm chord
  (median contour spacing 2.3 mm). Two bypass grafts land on the tree (`graft_lima` on OM1,
  `graft_svg` on D3) and supply flow the twin does not model. These plausibly explain why 0076 has
  the lowest Graph-Guided success, but no run has tested that.
- Fix the 0076 inflow (USER DECISION, do not do): options are to scale its inflow to the native
  left main's share, add the graft inflows, or replace 0076 in `PATIENT_EVAL_MODELS`. Each changes
  the held-out set and needs a full cohort rerun (Kaggle CPU, about 4.5 h).

## Phase 4–9 follow-up
See results/Phases4-9.md for the paired pilot, solver checks, limitations, dashboard and reproduction steps. Keep the original benchmark and Graph-Guided default. Pending work includes moving boundaries, measured patient validation, full-scale replication and the existing branch and 0076 decisions.

## Moving boundaries and VMR 0066
See results/Replay0066.md for methods and limitations, results/MovingWalls.md for resumable full-cohort comparisons and results/Offset.md for the independent-seed displacement test. The static surface constraint is confined to the replay. Patient motion, local flow and tracked device data are still needed for independent validation.
