# Next steps (handoff to Antigravity)

Working branch: `cardio-env-2` (local branch renamed from `main` to match `origin/cardio-env-2`).
Follow `AGENTS.md` for every task: 5 um robots only, `TUNING_SEEDS` / `TRAIN_SEEDS` / `EVAL_SEEDS`
kept disjoint, oracle-based tests, and quote only numbers from verified runs. Run
`.venv\Scripts\ruff.exe check .` and `.venv\Scripts\pytest.exe -q` before finishing any task.
One task per commit.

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
