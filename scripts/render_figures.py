"""
Render README figures: 3D robot paths on the VMR patient trees and result charts.

Path renders replay real episodes (no hand-placed paths) with a fixed selection rule so nothing
is cherry-picked: seed `EVAL_SEEDS[0]`, Balloon (2%) flow, and *every* distal outlet of the tree.
Charts are drawn from the generated reports in `results/` (they are not re-simulated here).

Usage:
    .venv\\Scripts\\python.exe scripts/render_figures.py            # all figures
    .venv\\Scripts\\python.exe scripts/render_figures.py --charts-only
Writes PNGs to results/figures/.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from cardio_env import EVAL_SEEDS, CardioNavEnv, DistributionShiftConfig, run_episode
from cardio_env.planners import GraphGuidedPlanner, PassiveDriftPlanner

ROOT = Path(__file__).resolve().parent.parent
COHORT_DIR = ROOT / "exported_assets" / "vmr_cohort"
RESULTS = ROOT / "results"
OUT = RESULTS / "figures"
BALLOON = DistributionShiftConfig(flow_scale=0.02)
SEED = EVAL_SEEDS[0]

OUTCOME_COLORS = {"success": "#22c55e", "wrong_outlet": "#f97316", "exited_inlet": "#a855f7", "timeout": "#94a3b8"}
OUTCOME_SHORT = {"success": "ok", "wrong_outlet": "wrong", "exited_inlet": "exit", "timeout": "t/o"}


# ----------------------------------------------------------------------------- 3D helpers
def _tree_mesh(env: CardioNavEnv):
    """Vessel lumen as tubes of the true local radius along every centreline."""
    import pyvista as pv

    blocks = []
    for seg in env.digital_env.segments.values():
        line = pv.lines_from_points(np.asarray(seg.centerline))
        line["r"] = np.asarray(seg.local_radii, dtype=float)
        blocks.append(line.tube(scalars="r", absolute=True, n_sides=24))
    return pv.merge(blocks)


def _camera(env: CardioNavEnv) -> list[tuple[float, float, float]]:
    """Look along the tree's thinnest principal axis, with its longest axis pointing up."""
    pts = np.vstack([s.centerline for s in env.digital_env.segments.values()])
    center = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
    _, _, vt = np.linalg.svd(pts - pts.mean(axis=0), full_matrices=False)
    up, view = vt[0], vt[2]
    inlet = env.digital_env.segments[env.digital_env.inlet_segment_id()].centerline[0]
    if np.dot(inlet - center, up) < 0.0:  # inlet at the top of the frame
        up = -up
    span = float(np.max(pts.max(axis=0) - pts.min(axis=0)))
    return [tuple(center + view * span * 2.3), tuple(center), tuple(up)]


def _outlet_pos(env: CardioNavEnv, tip: str) -> np.ndarray:
    return np.asarray(env.digital_env.graph.nodes[tip]["pos"], dtype=float)


def _setup(plotter) -> None:
    plotter.set_background("white")
    plotter.enable_anti_aliasing("msaa")


def _frame(plotter, cam: list[tuple[float, float, float]], zoom: float = 1.0) -> None:
    """Keep the chosen view direction, fit the whole tree, and leave a margin for captions."""
    plotter.camera_position = cam
    plotter.reset_camera()
    plotter.camera.zoom(zoom)


def _env(model_id: str) -> CardioNavEnv:
    return CardioNavEnv(anatomy="patient_vmr", topology_path=COHORT_DIR / f"{model_id}.json", load_trimesh=False)


# ----------------------------------------------------------------------------- figure 1: cohort gallery
def render_cohort_gallery(manifest: dict) -> Path:
    import pyvista as pv

    models = manifest["models"]
    plotter = pv.Plotter(shape=(3, 3), off_screen=True, window_size=(2400, 2400), border=False)
    for k, info in enumerate(models):
        env = _env(info["model_id"])
        tips = sorted(env.digital_env.outlet_nodes)
        results = [run_episode(env, GraphGuidedPlanner(), "Balloon (2%)", tip, SEED, BALLOON) for tip in tips]
        plotter.subplot(k // 3, k % 3)
        _setup(plotter)
        plotter.add_mesh(_tree_mesh(env), color="#fca5a5", opacity=0.35, smooth_shading=True)
        for tip, r in zip(tips, results, strict=True):
            if len(r.positions) >= 2:
                plotter.add_mesh(pv.lines_from_points(r.positions), color=OUTCOME_COLORS[r.outcome], line_width=4)
            plotter.add_points(_outlet_pos(env, tip)[None], color="#334155", point_size=9, render_points_as_spheres=True)
        n_ok = sum(r.outcome == "success" for r in results)
        plotter.add_text(
            f"{info['model_id']}  ({info['split']}, {info['disease']})\nGraph-Guided reached {n_ok}/{len(tips)} outlets",
            font_size=11, color="black", position="upper_left",
        )
        _frame(plotter, _camera(env))
        print(f"[gallery] {info['model_id']}: {n_ok}/{len(tips)}", flush=True)
    plotter.subplot(2, 2)
    plotter.add_text(
        "Graph-Guided paths, seed 1000, Balloon (2%)\n"
        "green = reached target   orange = wrong outlet\ngrey = timeout   purple = exited inlet",
        font_size=11, color="black", position="lower_right",
    )
    out = OUT / "vmr_cohort_gallery.png"
    plotter.screenshot(str(out))
    plotter.close()
    return out


# ----------------------------------------------------------------------------- figure 2: held-out paths
def render_heldout_paths(model_id: str) -> Path:
    import pyvista as pv

    from cardio_env.graph_rl import ResidualGNNPlanner

    planners = [
        # drawn widest first, so where paths coincide every colour stays visible as a band
        ("Passive Drift", "#64748b", 13, lambda: PassiveDriftPlanner()),
        ("Graph-Guided", "#2563eb", 9, lambda: GraphGuidedPlanner()),
        ("Residual PPO (zero-shot)", "#16a34a", 5.5,
         lambda: ResidualGNNPlanner(ROOT / "checkpoints/ppo_residual_gnn_balloon.pt", device="cpu")),
        ("Inv. multi-anatomy PPO", "#db2777", 2.5,
         lambda: ResidualGNNPlanner(ROOT / "checkpoints/ppo_inv_multi_residual_gnn.pt", device="cpu")),
    ]
    env = _env(model_id)
    tips = sorted(env.digital_env.outlet_nodes)
    cols = 3
    rows = int(np.ceil(len(tips) / cols))
    plotter = pv.Plotter(shape=(rows, cols), off_screen=True, window_size=(800 * cols, 800 * rows), border=False)
    tree = _tree_mesh(env)
    cam = _camera(env)
    for k, tip in enumerate(tips):
        plotter.subplot(k // cols, k % cols)
        _setup(plotter)
        plotter.add_mesh(tree, color="#fca5a5", opacity=0.30, smooth_shading=True)
        lines = []
        for name, color, width, make in planners:
            r = run_episode(env, make(), "Balloon (2%)", tip, SEED, BALLOON)
            if len(r.positions) >= 2:
                plotter.add_mesh(pv.lines_from_points(r.positions), color=color, line_width=width)
            lines.append(f"{name}: {OUTCOME_SHORT[r.outcome]}")
        plotter.add_points(_outlet_pos(env, tip)[None], color="#facc15", point_size=18, render_points_as_spheres=True)
        plotter.add_text(f"target {tip}\n" + "\n".join(lines), font_size=10, color="black", position="upper_left")
        _frame(plotter, cam)
        print(f"[heldout] {model_id} {tip}: " + "; ".join(lines), flush=True)
    plotter.subplot(rows - 1, cols - 1)
    plotter.add_text(
        "grey (widest) = Passive   blue = Graph-Guided\ngreen = Residual PPO (zero-shot)\n"
        "pink (thinnest) = Inv. multi-anatomy PPO\nyellow sphere = target outlet",
        font_size=11, color="black", position="lower_right",
    )
    out = OUT / f"heldout_paths_{model_id}.png"
    plotter.screenshot(str(out))
    plotter.close()
    return out


# ----------------------------------------------------------------------------- charts from reports
_CI = re.compile(r"([\d.]+)% \[([\d.]+), ([\d.]+)\]")


def chart_cohort_success() -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    text = (RESULTS / "vmr_cohort_benchmark.md").read_text(encoding="utf-8")
    header = next(ln for ln in text.splitlines() if ln.startswith("| Model | Split"))
    names = [c.strip() for c in header.strip("|").split("|")][5:-1]
    rows = []
    for ln in text.splitlines():
        cells = [c.strip() for c in ln.strip("|").split("|")]
        if len(cells) > 5 and cells[0].startswith("`") and cells[4] == "Balloon (2%)":
            vals = [tuple(float(x) for x in _CI.search(c).groups()) for c in cells[5:5 + len(names)]]
            rows.append((cells[0].strip("`"), cells[1], cells[2], vals))
    colors = ["#64748b", "#2563eb", "#16a34a", "#db2777"]
    fig, ax = plt.subplots(figsize=(13, 5), dpi=150)
    width = 0.8 / len(names)
    x = np.arange(len(rows))
    for j, name in enumerate(names):
        mean = np.array([r[3][j][0] for r in rows])
        lo = np.array([r[3][j][1] for r in rows])
        hi = np.array([r[3][j][2] for r in rows])
        ax.bar(x + (j - (len(names) - 1) / 2) * width, mean, width, yerr=[mean - lo, hi - mean],
               color=colors[j % len(colors)], capsize=2, label=name, error_kw={"lw": 0.8})
    ax.set_xticks(x, [f"{m}\n{d} ({s})" for m, s, d, _ in rows], fontsize=8)
    ax.set_ylabel("Success % (Wilson 95% CI, n_eff = 20 seeds)")
    ax.set_ylim(0, 100)
    ax.set_title("VMR cohort, Balloon (2%) flow: success per patient tree (eval = held-out)")
    ax.legend(fontsize=8, ncols=len(names), loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = OUT / "vmr_cohort_success.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def chart_phase7() -> tuple[Path, Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    text = (RESULTS / "phase7_invariant_multi_anatomy_ppo.md").read_text(encoding="utf-8")
    gg = float(re.search(r"Graph-Guided on the same 80 tuning episodes: ([\d.]+)% success", text).group(1))
    steps, tune = [], []
    for ln in text.splitlines():
        cells = [c.strip() for c in ln.strip("|").split("|")]
        if len(cells) == 7 and re.fullmatch(r"\d+", cells[0]):
            steps.append(int(cells[1].replace(",", "")))
            tune.append(float(cells[5].rstrip("%")))
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.plot(np.array(steps) / 1e6, tune, "o-", color="#db2777", label="Inv. multi-anatomy residual PPO")
    ax.axhline(gg, ls="--", color="#2563eb", label=f"Graph-Guided ({gg:.1f}%)")
    ax.set_xlabel("Environment steps (millions)")
    ax.set_ylabel("Tuning success % (80 episodes, TUNING_SEEDS)")
    ax.set_ylim(40, 80)
    ax.set_title("Task 5 learning curve: flat, level with Graph-Guided")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    curve = OUT / "phase7_learning_curve.png"
    fig.savefig(curve)
    plt.close(fig)

    pat = re.compile(r"- \*\*(.+?) \| (.+?)\*\* vs Passive Drift: `.+?` \| vs Graph-Guided: `([+-][\d.]+) pp \[([+-][\d.]+), ([+-][\d.]+)\]`")
    diffs = [(m.group(1), m.group(2), *(float(m.group(i)) for i in (3, 4, 5))) for m in pat.finditer(text)]
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(diffs) + 1.4), dpi=150)
    for i, (_, _, d, lo, hi) in enumerate(diffs):
        color = "#dc2626" if hi < 0 else ("#16a34a" if lo > 0 else "#475569")
        ax.errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt="o", color=color, capsize=4)
    ax.axvline(0.0, color="black", lw=0.8)
    ax.set_yticks(range(len(diffs)), [f"{n}\n{s}" for s, n, *_ in diffs], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Success difference vs Graph-Guided, pp (paired Student-t 95% CI, 20 seeds)")
    ax.set_title("Held-out patients 0066 + 0076: no RL policy beats Graph-Guided")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    forest = OUT / "phase7_vs_graph_guided.png"
    fig.savefig(forest)
    plt.close(fig)
    return curve, forest


def main() -> None:
    ap = argparse.ArgumentParser(description="Render README figures (3D paths + result charts).")
    ap.add_argument("--charts-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    outs = [chart_cohort_success(), *chart_phase7()]
    if not args.charts_only:
        import torch

        torch.set_num_threads(1)
        manifest = json.loads((COHORT_DIR / "manifest.json").read_text(encoding="utf-8"))
        outs.append(render_cohort_gallery(manifest))
        outs += [render_heldout_paths(m) for m in manifest["patient_eval_models"]]
    for p in outs:
        print(f"wrote {p.relative_to(ROOT)}")
    print(f"done in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
