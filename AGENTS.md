# Agent instructions (Cardio-Env 2.0)

## Repository map
- `cardio_env/`: core headless NumPy twin (`digital_env.py`, `physics.py`, `gym_env.py`, `planners.py`, `benchmark.py`, `viz.py`), clinical realism & 3D FEM CFD (`clinical_bc.py`, `cfd_3d.py`), plus optional/experimental extensions (`network.py`, `pulsing.py`, `anticipation.py`, `release.py`, `graph_rl.py`, `rl_ppo.py`). Importing `cardio_env` registers Gymnasium environment `CardioNav-v0`.
- `scripts/`: VMR cohort importers/audits, benchmark/study runners, mutation check, and Blender replay scripts.
- `tests/`: oracle-based pytest suite (`conftest.py` synthetic geometries, real exported coronary twin, network/pulsing/release/RL oracles).
- `exported_assets/`: `coronary_topology.json`, `vmr_cohort/`, plus Blender-exported `.stl`/`.obj` meshes tracked via Git LFS (`.gitattributes`).
- `results/`: generated benchmark/study Markdown tables, figures, and Git-LFS Blender animations.

## Verified commands (run from repository root)
- **Setup:** `.venv\Scripts\python.exe -m pip install -e ".[rl]" pytest ruff` (`rl` adds torch + torch-geometric for the PPO/GNN baselines; CI installs the CPU torch wheel)
- **Lint (matches CI):** `.venv\Scripts\ruff.exe check .`
- **Test suite (matches CI):** `.venv\Scripts\pytest.exe -q`
- **Quick benchmark (safe; does not overwrite `results/phase4_benchmark.md`):** `.venv\Scripts\python.exe demo_phase4_baselines.py --quick`
- **Full benchmark (20 eval seeds; 13.1 min measured in `results/phase4_benchmark.md`; regenerates report):** `.venv\Scripts\python.exe demo_phase4_baselines.py`
- **Regenerate Blender anatomy/meshes:** `D:\Blender\blender.exe --background --python smoke_blender_export.py`

## Physics calibration and realistic numbers
- Follow the calibrated small-robot physical regime documented in `README.md` (`5 µm` radius, `0.25 nN` force -> `0.76 mm/s` self-speed vs. `250 mm/s` resting LMCA mean flow). Do not inflate forces, velocities, or controller claims beyond physically realistic operating limits.
- Quote numerical results strictly from verified runs and report realistic ranges, uncertainty intervals, failure counts (`wrong_outlet`, `exited_inlet`, `timeout`), wall-contact rates, and known modelling limitations rather than overbloated headline claims.
- Keep `TUNING_SEEDS` (parameter selection) strictly disjoint from `EVAL_SEEDS` (benchmark reporting). Report success rates with Wilson 95% intervals at `n_eff = number of seeds` and planner comparisons with paired Student-$t$ intervals against `PassiveDriftPlanner`.

## Testing and generated assets
- Assert expectations in `tests/` using independent mathematical oracles (hand arithmetic, closed-form integrals, or exact synthetic fixtures in `tests/conftest.py`), never copied implementation outputs.
- Do not hand-edit `results/phase4_benchmark.md`, `exported_assets/coronary_topology.json`, or binary meshes; regenerate them from `demo_phase4_baselines.py` or `smoke_blender_export.py`. Regenerated `*.png` and `*.vtp` files in `exported_assets/` are gitignored.
- Run `.venv\Scripts\ruff.exe check .` and `.venv\Scripts\pytest.exe -q` locally before finishing changes (GitHub Actions in `.github/workflows/ci.yml` enforces both on `main` and `cardio-env-2`).

## Current task list
- Prioritised next steps live in `NEXT_STEPS.md`. Work through them in order, skip any task marked USER DECISION, and use one commit per task.
