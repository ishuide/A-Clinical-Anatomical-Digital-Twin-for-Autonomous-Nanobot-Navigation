"""
Reproducible mutation check for the oracle test suite.

Each mutation is one exact text replacement in the source (an injected bug). For every mutation
the repository is copied to a scratch directory, the mutation is applied there, and the full
pytest suite runs against the copy (PYTHONPATH points at the copy, so the editable install of
the real checkout is not used). A mutation is "caught" when pytest fails.

Before any mutation runs, the unmutated copy must pass the suite (baseline) and must import
`cardio_env` from the copy, otherwise the check aborts.

Usage:
    .venv\\Scripts\\python.exe scripts/mutation_check.py            # all mutations, writes report
    .venv\\Scripts\\python.exe scripts/mutation_check.py --workers 4
Writes results/mutation_check.md.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Mutation:
    area: str
    file: str
    old: str
    new: str
    bug: str


MUTATIONS: tuple[Mutation, ...] = (
    # --- physics: drag, buoyancy, flow profile, waveform, force, collision, mobility, noise, substeps
    Mutation("physics", "cardio_env/physics.py",
             "return 6.0 * math.pi * self.env.blood_viscosity * self.cfg.radius_m",
             "return 4.0 * math.pi * self.env.blood_viscosity * self.cfg.radius_m",
             "Stokes drag 6*pi*mu*a -> 4*pi*mu*a"),
    Mutation("physics", "cardio_env/physics.py",
             "volume = (4.0 / 3.0) * math.pi * radius_m**3",
             "volume = (4.0 / 3.0) * math.pi * radius_m**2",
             "robot volume uses r^2 instead of r^3 (actuation force)"),
    Mutation("physics", "cardio_env/physics.py",
             "v_mag = v_mean * ((n + 2.0) / n) * (1.0 - (rho ** n))",
             "v_mag = v_mean * ((n + 1.0) / n) * (1.0 - (rho ** n))",
             "flow profile normalisation (n+2)/n -> (n+1)/n"),
    Mutation("physics", "cardio_env/physics.py",
             "area = math.pi * (q_geom.local_radius ** 2)",
             "area = math.pi * (q_geom.local_radius ** 2) * 2.0",
             "continuity mean speed halved (area doubled)"),
    Mutation("physics", "cardio_env/physics.py",
             "raw = 0.35 + 1.15 * math.sin(math.pi * (phi - 0.35) / 0.65)",
             "raw = 0.35 + 1.50 * math.sin(math.pi * (phi - 0.35) / 0.65)",
             "coronary waveform diastolic amplitude 1.15 -> 1.50"),
    Mutation("physics", "cardio_env/physics.py",
             "force = force * (f_max / f_mag)",
             "force = force * (f_mag / f_max)",
             "force clipping ratio inverted"),
    Mutation("physics", "cardio_env/physics.py",
             "r_allowed = max(1e-7, geom.local_radius - self.cfg.radius_m - self.cfg.wall_margin_m)",
             "r_allowed = max(1e-7, geom.local_radius + self.cfg.radius_m - self.cfg.wall_margin_m)",
             "collision limit lets the robot body pass through the wall"),
    Mutation("physics", "cardio_env/physics.py",
             "m_par, m_perp = wall_mobility_factors(self.cfg.radius_m, gap)",
             "m_perp, m_par = wall_mobility_factors(self.cfg.radius_m, gap)",
             "Faxen parallel / Brenner normal mobilities swapped"),
    Mutation("physics", "cardio_env/physics.py",
             "sigma = math.sqrt(2.0 * self.diffusivity * dt)",
             "sigma = math.sqrt(20.0 * self.diffusivity * dt)",
             "Brownian step 10x too large in variance"),
    Mutation("physics", "cardio_env/physics.py",
             "disp_cap = min(max_disp_m, 0.25 * cur.last_geom.local_radius)",
             "disp_cap = min(max_disp_m, 2.5 * cur.last_geom.local_radius)",
             "adaptive sub-step cap 0.25 R -> 2.5 R"),
    # --- geometry and hydraulics
    Mutation("hydraulics", "cardio_env/digital_env.py",
             "step_r = (8.0 * self.blood_viscosity * sub_lengths) / (math.pi * (r_mid**4))",
             "step_r = (4.0 * self.blood_viscosity * sub_lengths) / (math.pi * (r_mid**4))",
             "Poiseuille resistance 8 mu L / pi r^4 -> 4 mu L / pi r^4"),
    Mutation("hydraulics", "cardio_env/digital_env.py",
             "step_r = (8.0 * self.blood_viscosity * sub_lengths) / (math.pi * (r_mid**4))",
             "step_r = (8.0 * self.blood_viscosity * sub_lengths) / (math.pi * (r_mid**3))",
             "Poiseuille resistance r^4 -> r^3"),
    Mutation("hydraulics", "cardio_env/digital_env.py",
             "q_branch = q_in * (g_branch / g_sum)",
             "q_branch = q_in * (1.0 - g_branch / g_sum)",
             "bifurcation flow split inverted"),
    Mutation("hydraulics", "cardio_env/digital_env.py",
             "equiv_cond[node] = (r_tip**3)",
             "equiv_cond[node] = (r_tip**2)",
             "terminal bed conductance r^3 -> r^2 (Murray)"),
    Mutation("hydraulics", "cardio_env/digital_env.py",
             "RESTING_PATIENT_INFLOW_M3S = DEFAULT_INLET_MEAN_SPEED * math.pi * 0.00225**2",
             "RESTING_PATIENT_INFLOW_M3S = DEFAULT_INLET_MEAN_SPEED * math.pi * 0.0025**2",
             "patient resting inflow uses a 2.5 mm reference radius"),
    Mutation("geometry", "cardio_env/digital_env.py",
             "t_all = np.clip(t_raw, 0.0, 1.0)",
             "t_all = np.clip(t_raw, 0.0, 2.0)",
             "centerline projection not clamped to the segment"),
    # --- statistics
    Mutation("statistics", "cardio_env/benchmark.py",
             "    denom = 1.0 + z * z / n\n",
             "    denom = 1.0 + z * z / (2.0 * n)\n",
             "Wilson interval denominator"),
    Mutation("statistics", "cardio_env/benchmark.py",
             "n_eff = n / max(sizes.values())",
             "n_eff = n",
             "clustered CI ignores within-seed correlation (n_eff = n)"),
    Mutation("statistics", "cardio_env/benchmark.py",
             "float(arr.std(ddof=1))",
             "float(arr.std(ddof=0))",
             "Student-t interval uses population std"),
    Mutation("statistics", "cardio_env/benchmark.py",
             "diffs = [float(ka[k]) - float(kb[k]) for k in keys]",
             "diffs = [float(kb[k]) - float(ka[k]) for k in keys]",
             "paired difference sign flipped"),
    Mutation("statistics", "cardio_env/benchmark.py",
             "counts[r.outcome] = counts.get(r.outcome, 0) + 1",
             "counts[r.outcome] = counts.get(r.outcome, 0) + 2",
             "outcome counts double-counted"),
    # --- environment
    Mutation("environment", "cardio_env/gym_env.py",
             'return "success" if outlet == self.target_tip else "wrong_outlet"',
             'return "wrong_outlet" if outlet == self.target_tip else "success"',
             "success / wrong_outlet classification swapped"),
    Mutation("environment", "cardio_env/gym_env.py",
             "max_force_n=self.robot_cfg.force_limit_n * shift.actuation_scale",
             "max_force_n=self.robot_cfg.force_limit_n / shift.actuation_scale",
             "actuation shift divides instead of multiplies"),
    Mutation("environment", "cardio_env/gym_env.py",
             "reward = progress * 1000.0 - effort_penalty - risk_penalty - contact_penalty",
             "reward = progress * 1000.0 - effort_penalty - risk_penalty + contact_penalty",
             "wall contact rewarded"),
    Mutation("environment", "cardio_env/gym_env.py",
             "rho = jitter * math.sqrt(float(self.np_random.uniform(0.0, 1.0)))",
             "rho = jitter * float(self.np_random.uniform(0.0, 1.0))",
             "catheter release not uniform over the disk"),
    Mutation("environment", "cardio_env/gym_env.py",
             "obs = np.clip(obs, -10.0, 10.0).astype(np.float32)",
             "obs = np.clip(obs, -1.0, 1.0).astype(np.float32)",
             "observation clipped to [-1, 1]"),
    # --- planners and safety filter
    Mutation("planners", "cardio_env/planners.py",
             "        return np.zeros(3, dtype=np.float32)\n",
             "        return np.ones(3, dtype=np.float32) / np.sqrt(3.0)\n",
             "passive drift planner actuates"),
    Mutation("planners", "cardio_env/planners.py",
             "return _unit(sensed.goal_delta).astype(np.float32)",
             "return (-_unit(sensed.goal_delta)).astype(np.float32)",
             "goal-seeking planner pushes away from the goal"),
    Mutation("cbf", "cardio_env/planners.py",
             "f_safe = self.project_cbf_ball(f_nom, r, b)",
             "f_safe = f_nom",
             "CBF safety filter disabled"),
    Mutation("rl", "cardio_env/rl.py",
             "    if norm > 1.0:\n        return arr / norm",
             "    if norm > 2.0:\n        return arr / norm",
             "unit-ball projection lets actions reach norm 2"),
    # --- RL graph code
    Mutation("rl", "cardio_env/graph_rl.py",
             "u_exec = project_unit_ball(u_base + self.alpha * delta_u).astype(np.float32)",
             "u_exec = project_unit_ball(u_base - self.alpha * delta_u).astype(np.float32)",
             "residual action subtracted"),
    Mutation("rl", "cardio_env/graph_rl.py",
             "goal_local = np.clip((frame.T @ sensed.goal_delta) / self.length_scale, -10.0, 10.0)",
             "goal_local = np.clip((frame @ sensed.goal_delta) / self.length_scale, -10.0, 10.0)",
             "goal expressed with the wrong frame transform (breaks SE(3) invariance)"),
    Mutation("rl", "cardio_env/graph_rl.py",
             'default=lambda o: o.item() if hasattr(o, "item") else str(o)',
             "default=str",
             "checkpoint metadata numbers saved as strings"),
    Mutation("rl", "cardio_env/graph_rl.py",
             "return tuple(sorted(env.digital_env.outlet_nodes))",
             "return tuple(env.DISTAL_TARGETS)",
             "multi-anatomy targets use procedural tip names"),
    # --- importer
    Mutation("importer", "scripts/import_vmr_cohort.py",
             "if a > jump_factor * med and b > jump_factor * med and across < 0.5 * min(a, b):",
             "if (a > jump_factor * med or b > jump_factor * med) and across < 0.5 * min(a, b):",
             "spike filter removes single long gaps"),
    Mutation("importer", "scripts/import_vmr_cohort.py",
             "            keep[i] = False\n",
             "            keep[i] = True\n",
             "spike filter never removes anything"),
)

_IGNORE = shutil.ignore_patterns(
    ".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".ruff_cache", "data", "results", "*.egg-info"
)


def _copy_repo(dst: Path) -> None:
    shutil.copytree(ROOT, dst, ignore=_IGNORE)


def _pytest(repo: Path, timeout_s: float) -> tuple[bool, str, float]:
    env = dict(os.environ, PYTHONPATH=str(repo), PYTHONDONTWRITEBYTECODE="1")
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests"],
            cwd=repo, env=env, capture_output=True, text=True, timeout=timeout_s,
        )
        tail = (proc.stdout.strip().splitlines() or [""])[-1]
        return proc.returncode == 0, tail, time.perf_counter() - t0
    except subprocess.TimeoutExpired:
        return False, f"timeout after {timeout_s:.0f}s (counted as caught)", time.perf_counter() - t0


def _run_one(idx: int, scratch: str, timeout_s: float) -> tuple[int, bool, str, float]:
    m = MUTATIONS[idx]
    repo = Path(scratch) / f"m{idx:02d}"
    _copy_repo(repo)
    path = repo / m.file
    src = path.read_text(encoding="utf-8")
    if src.count(m.old) != 1:
        shutil.rmtree(repo, ignore_errors=True)
        raise RuntimeError(f"mutation {idx} ({m.bug}): pattern found {src.count(m.old)} times in {m.file}")
    path.write_text(src.replace(m.old, m.new), encoding="utf-8")
    passed, tail, wall = _pytest(repo, timeout_s)
    shutil.rmtree(repo, ignore_errors=True)
    return idx, not passed, tail, wall


def main() -> None:
    ap = argparse.ArgumentParser(description="Inject known bugs and check the test suite catches each one.")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=900.0, help="per-mutation pytest timeout (s)")
    ap.add_argument("--report", type=Path, default=ROOT / "results" / "mutation_check.md")
    args = ap.parse_args()

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="cardio_mut_") as scratch:
        base = Path(scratch) / "baseline"
        _copy_repo(base)
        probe = subprocess.run(
            [sys.executable, "-c", "import cardio_env; print(cardio_env.__file__)"],
            cwd=base, env=dict(os.environ, PYTHONPATH=str(base)), capture_output=True, text=True, check=True,
        ).stdout.strip()
        if not Path(probe).resolve().is_relative_to(base.resolve()):
            raise SystemExit(f"copy imports cardio_env from {probe}, not from the copy; aborting")
        ok, tail, base_wall = _pytest(base, args.timeout)
        print(f"[baseline] {'pass' if ok else 'FAIL'}: {tail} ({base_wall:.0f}s)", flush=True)
        if not ok:
            raise SystemExit("unmutated suite fails; fix it before running the mutation check")
        shutil.rmtree(base, ignore_errors=True)

        results: dict[int, tuple[bool, str, float]] = {}
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_run_one, i, scratch, args.timeout) for i in range(len(MUTATIONS))]
            for fut in concurrent.futures.as_completed(futs):
                idx, caught, tail, wall = fut.result()
                results[idx] = (caught, tail, wall)
                print(f"[{'caught' if caught else 'SURVIVED'}] {idx:02d} {MUTATIONS[idx].bug} ({wall:.0f}s)", flush=True)

    total_wall = time.perf_counter() - t0
    n_caught = sum(1 for c, _, _ in results.values() if c)
    rows = [
        f"| {i:02d} | {m.area} | `{m.file}` | {m.bug} | {'caught' if results[i][0] else '**survived**'} | "
        f"{results[i][1].replace('|', '/')} |"
        for i, m in enumerate(MUTATIONS)
    ]
    survivors = [f"- {i:02d} {m.bug} (`{m.file}`)" for i, m in enumerate(MUTATIONS) if not results[i][0]]
    lines = [
        "# Mutation Check",
        "",
        "Generated by `scripts/mutation_check.py`. Each row injects one bug (an exact text replacement listed",
        "in the script) into a scratch copy of the repository and runs `pytest -q -x tests` against it.",
        "",
        f"- **Caught:** {n_caught} / {len(MUTATIONS)}",
        f"- **Baseline (unmutated) suite:** passed in {base_wall:.0f} s",
        f"- **Wall time:** {total_wall / 60:.1f} min with {args.workers} workers",
        "",
        "## Survivors",
        *(survivors or ["- none"]),
        "",
        "## All mutations",
        "| # | Area | File | Injected bug | Result | pytest summary |",
        "|---:|---|---|---|---|---|",
        *rows,
        "",
    ]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n{n_caught}/{len(MUTATIONS)} caught; wrote {args.report}", flush=True)


if __name__ == "__main__":
    main()
