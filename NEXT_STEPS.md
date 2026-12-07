# Next steps (handoff to Antigravity)

Prioritised work after commit `8bcb104` (CI green on `cardio-env-2`). Follow `AGENTS.md` for every task:
5 um robots only, tuning seeds disjoint from evaluation seeds, oracle-based tests, and quote only
numbers from verified runs. Run `.venv\Scripts\ruff.exe check .` and `.venv\Scripts\pytest.exe -q`
before finishing any task. One task per commit.

## 1. Fourth CodeRabbit pass
- Run `coderabbit review --base-commit 7458a4d --agent` (reviews everything since the Antigravity
  baseline, including the third-pass fixes that landed inside `8517df0`).
- Check each finding against the code before acting; fix the valid ones with a regression test,
  and list rejected findings with the reason in the commit message.
- Done when: every finding is fixed or rejected with a reason, and lint + tests pass.

## 2. GitHub branch layout (USER DECISION, do not do)
`cardio-env-2` and GitHub `main` (older project, paper, UQ section) share no history. Wait for the
user to choose between making `cardio-env-2` the default branch and merging into `main`.

## 3. Phase 5: reinforcement-learning baseline
- Train PPO (stable-baselines3 or a small hand-written PPO) on `CardioNav-v0`, using the balloon
  scenario (`DistributionShiftConfig(flow_scale=0.02)`) first, `gym.vector` for parallel envs.
- Train and select hyperparameters on `TUNING_SEEDS` only; evaluate on `EVAL_SEEDS` with
  `evaluate_planners`, so it lands in the same report with `clustered_rate_ci` and
  `paired_difference_ci` against passive drift. Add a thin `BasePlanner` wrapper around the policy.
- Report training compute, number of training seeds, and the learning curve. If PPO does not beat
  streamline selection (80% [58, 92] under balloon), say so; do not tune on evaluation seeds.
- Done when: a reproducible training script, a saved policy, a benchmark row, and a test that loads
  the policy and runs one episode.

## 4. Measure the CBF safety-versus-reachability trade-off
- Sweep `noise_k_sigma` in {1, 2, 3} x `position_noise_std_m` in {0, 100e-6, 250e-6} for
  `RiskAwareGraphCBFPlanner` vs `GraphGuidedPlanner` under balloon occlusion, on `EVAL_SEEDS`.
- Report success, contact-free success, and `cbf_uncertified_steps` per cell with seed-level CIs.
- Then replace the README sentence marked "not re-measured here" with the measured result.

## 5. Choose the 3D comparison episode on purpose
- `demo_phase4_baselines.py` currently renders the first evaluation seed, which is a failure for
  streamline selection. Render one success and one failure episode, each labelled as such in the
  image title, chosen by a documented rule (e.g. first success / first failure in seed order).

## 6. Near-wall integration accuracy
- Near-wall transit times are step-size sensitive (one release: 6.0 s at the 0.2 mm cap vs 4.0 s
  with a 25 um reference). Outlet identity is already converged.
- Try a Heun (predictor-corrector) drift step or a smaller cap when clearance < ~50 um, and show
  convergence against the 25 um reference on several releases. Watch the benchmark runtime.
- Done when: near-wall times agree with the reference within a stated tolerance and the README
  limitation is updated with the new numbers.

## 7. Physics gaps listed in README "Known limitations" (in order of effort)
1. Near-wall advection lag (Goldman-Cox-Brenner translation coefficient for a sphere in shear).
2. Secondary Dean flow at bends (needs vessel curvature, already available from the centreline).
3. Patient-derived vessel tree instead of the procedural one (needs imaging data; ask the user).

Each physics change needs a closed-form or literature oracle in `tests/`, and a full benchmark
rerun (`demo_phase4_baselines.py`, ~13 min) so `results/phase4_benchmark.md` stays consistent.
