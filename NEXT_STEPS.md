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
- WIP committed in `74228af`: SE(3)-invariant graph observations and `MultiAnatomyCardioEnv`.

## 1. Verify the WIP commit in the project venv
- Run `.venv\Scripts\pytest.exe -q tests/test_rl_ppo.py tests/test_patient_anatomy.py`
  (torch / torch_geometric tests were not runnable where `74228af` was committed).
- Fix any failures with a regression test.
- Done when: the full suite passes locally and in CI.

## 2. CodeRabbit pass (not yet done)
- Run `coderabbit review --base-commit 7458a4d --agent`.
- Check each finding against the code before acting; fix valid ones with a regression test,
  and list rejected findings with the reason in the commit message.

## 3. GitHub branch layout (USER DECISION, do not do)
`cardio-env-2` and GitHub `main` (older project, paper, UQ section) share no history. Wait for
the user to choose between making `cardio-env-2` the default branch and merging into `main`.

## 4. Evaluate the rest of the VMR cohort
- Benchmark classical planners (and the existing RL checkpoints, zero-shot) on every tree in
  `exported_assets/vmr_cohort/manifest.json`, not only `0066`.
- Report per-patient and pooled success with seed-level Wilson CIs; note outlet counts and
  disease category (H / KD / CAD / SVGD) per tree.

## 5. Train on the SE(3)-invariant, multi-anatomy setup
- Train PPO (residual on Graph-Guided) with `InvariantVascularGraphObsWrapper` in
  `MultiAnatomyCardioEnv` on `TRAIN_SEEDS` and `PATIENT_TRAIN_MODELS` only; select checkpoints on
  `TUNING_SEEDS`; evaluate on held-out patients and `EVAL_SEEDS`.
- Log a learning curve with more than two points; report compute and wall time.
- If it does not beat Graph-Guided, say so.

## 6. Make the mutation-testing claim reproducible
- README states 35/35 injected bugs were caught, but no script is in the repo. Add
  `scripts/mutation_check.py` (or document the tool used) and its output, or reword the claim.

## 7. README RL summary
- Add one plain sentence to the RL paragraph: no RL policy beats streamline selection on
  success; the residual policy only raises contact-free success (59% -> 68%, overlapping CIs).
