"""
demo_phase4_baselines.py
========================
Phase 4 Benchmark & Visual Comparison for Cardio-Env 2.0.

Compares 4 classical planners across all 5 distal coronary targets under:
  1. Nominal Physiology
  2. Tachycardia + High Pulsatility (120 bpm, Gamma=0.90)
  3. High Viscosity (+35%) + Noisy Sensing Shift

Outputs:
  - Printed benchmark table (Success, Safe Success, Efficiency, Collisions, Clearance, Effort, CPU us/step)
  - exported_assets/phase4_baselines_benchmark.png (2x2 bar charts)
  - exported_assets/phase4_3d_comparison.png (3D trajectories reaching OM1 under shift)

Run:
    .venv/Scripts/python.exe demo_phase4_baselines.py
Interactive 3D view:
    .venv/Scripts/python.exe demo_phase4_baselines.py --show
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv

from cardio_env import (
    AggregateMetrics,
    CardioNavEnv,
    DistributionShiftConfig,
    EpisodeResult,
    FlowAwarePotentialPlanner,
    GradientOnlyPlanner,
    GraphGuidedPlanner,
    RiskAwareGraphCBFPlanner,
    evaluate_planners,
)


def print_summary_table(summaries: list[AggregateMetrics]) -> None:
    """Print structured comparison table across scenarios and planners."""
    header = (
        f"{'Scenario':22s} | {'Planner':34s} | {'Succ%':>5s} | {'Safe%':>5s} | "
        f"{'Eff%':>5s} | {'Colls':>6s} | {'MinClr(um)':>10s} | {'Effort':>6s} | {'us/step':>7s}"
    )
    print(header)
    print("-" * len(header))
    for m in summaries:
        print(
            f"{m.scenario_name:22s} | {m.planner_name:34s} | "
            f"{m.success_rate_pct:5.1f} | {m.safe_success_rate_pct:5.1f} | "
            f"{m.mean_efficiency_pct:5.1f} | {m.mean_collisions:6.1f} | "
            f"{m.mean_min_clearance_um:10.1f} | {m.mean_effort:6.3f} | {m.planner_us_per_step:7.1f}"
        )


def save_benchmark_chart(summaries: list[AggregateMetrics], out_path: Path) -> None:
    """Save 2x2 grouped bar chart comparing classical baselines across shifts."""
    scenarios = list(dict.fromkeys(m.scenario_name for m in summaries))
    planners = list(dict.fromkeys(m.planner_name for m in summaries))
    lookup = {(m.scenario_name, m.planner_name): m for m in summaries}

    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=150)
    fig.patch.set_facecolor("#0b1120")
    for ax in axes.flat:
        ax.set_facecolor("#111827")
        ax.grid(True, axis="y", alpha=0.22, linestyle="--")

    colors = ["#ef4444", "#f59e0b", "#38bdf8", "#22c55e"]
    x = np.arange(len(scenarios))
    width = 0.19

    panels = [
        (axes[0, 0], "Navigation Success Rate (%)", lambda m: m.success_rate_pct, (0, 110)),
        (axes[0, 1], "Collision-Free Success Rate (%)", lambda m: m.safe_success_rate_pct, (0, 110)),
        (axes[1, 0], "Mean Wall Collisions / Episode", lambda m: m.mean_collisions, None),
        (axes[1, 1], "Mean Minimum Wall Clearance (um)", lambda m: m.mean_min_clearance_um, None),
    ]

    for ax, title, getter, ylim in panels:
        for i, p_name in enumerate(planners):
            vals = [getter(lookup[(s, p_name)]) for s in scenarios]
            ax.bar(x + (i - 1.5) * width, vals, width, label=p_name, color=colors[i], alpha=0.9)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(scenarios, fontsize=9)
        if ylim is not None:
            ax.set_ylim(*ylim)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=4,
        fontsize=9.5,
        frameon=True,
        facecolor="#111827",
        edgecolor="#334155",
    )
    fig.suptitle(
        "Cardio-Env 2.0 Phase 4: Classical Navigation Baselines Under Distribution Shifts",
        fontsize=13,
        fontweight="bold",
        color="white",
        y=0.985,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.895))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def render_3d_planner_comparison(
    env: CardioNavEnv,
    episodes: list[EpisodeResult],
    out_path: Path,
    show_interactive: bool = False,
) -> None:
    """Render 3D trajectories of all 4 planners targeting OM1 under High Visc + Noise shift."""
    plotter = pv.Plotter(off_screen=not show_interactive, window_size=(1400, 1000))
    plotter.set_background("#0b1120", top="#1a2438")
    plotter.enable_anti_aliasing("msaa")
    plotter.enable_depth_peeling(number_of_peels=4)

    plotter.remove_all_lights()
    plotter.add_light(pv.Light(position=(0.25, 0.30, 0.25), focal_point=(0, 0, 0), intensity=0.95))
    plotter.add_light(pv.Light(position=(-0.25, 0.15, 0.05), focal_point=(0, 0, 0), intensity=0.45, color="#cbd5e1"))

    pv_heart = pv.read(env.digital_env.heart_stl_path) if env.digital_env.heart_stl_path else None
    pv_lumen = pv.read(env.digital_env.lumen_stl_path)
    if pv_heart is not None:
        plotter.add_mesh(pv_heart, color="#8b3a44", opacity=0.20, smooth_shading=True)
    plotter.add_mesh(pv_lumen, color="#fb7185", opacity=0.28, smooth_shading=True, specular=0.45)

    p_colors = {
        "Gradient-Only (Flow-Blind)": "#ef4444",
        "Flow-Aware Potential Field": "#f59e0b",
        "Graph-Guided (Dijkstra + FlowComp)": "#38bdf8",
        "Risk-Aware Graph + CBF": "#22c55e",
    }

    for ep in episodes:
        col = p_colors[ep.planner_name]
        plotter.add_mesh(pv.lines_from_points(ep.positions), color=col, line_width=4.0, label=ep.planner_name)
        plotter.add_points(ep.positions[-1:], color=col, point_size=12, render_points_as_spheres=True)

    goal_pos = env.digital_env.graph.nodes["om1_tip"]["pos"]
    plotter.add_points(goal_pos[None, :], color="#fde047", point_size=15, render_points_as_spheres=True)
    plotter.add_point_labels(
        goal_pos[None, :],
        ["Target: OM1_tip"],
        font_size=12,
        text_color="#fef08a",
        shape_color="#0f172a",
        shape_opacity=0.75,
        always_visible=True,
    )

    plotter.add_legend(loc="lower left", bcolor="#0f172a", border=True, size=(0.33, 0.18))
    plotter.add_text(
        "Cardio-Env 2.0 Phase 4: Planner Comparison (Target: OM1_tip)\n"
        "High Viscosity (+35%) + Noisy Flow/Goal Sensing",
        position="upper_left",
        font_size=11,
        color="white",
    )

    bounds = np.array(pv_heart.bounds if pv_heart is not None else pv_lumen.bounds)
    center = np.array([
        0.5 * (bounds[0] + bounds[1]),
        0.5 * (bounds[2] + bounds[3]),
        0.5 * (bounds[4] + bounds[5]),
    ])
    span = max(bounds[1] - bounds[0], bounds[3] - bounds[2], bounds[5] - bounds[4])
    cam_dir = np.array([0.52, 0.84, 0.16])
    cam_dir = cam_dir / np.linalg.norm(cam_dir)
    plotter.camera_position = [tuple(center + cam_dir * (span * 2.15)), tuple(center), (0.0, 0.0, 1.0)]

    if show_interactive:
        plotter.show(auto_close=False)
    plotter.screenshot(str(out_path))
    plotter.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 classical navigation benchmark.")
    parser.add_argument("--show", action="store_true", help="Open interactive 3D comparison window.")
    args = parser.parse_args()

    assets_dir = Path(__file__).resolve().parent / "exported_assets"
    env = CardioNavEnv(assets_dir=assets_dir, dt=2.0e-3, max_steps=500, load_trimesh=False)

    planners = [
        GradientOnlyPlanner(),
        FlowAwarePotentialPlanner(),
        GraphGuidedPlanner(),
        RiskAwareGraphCBFPlanner(),
    ]

    scenarios = {
        "Nominal": DistributionShiftConfig(),
        "Tachycardia + Pulse": DistributionShiftConfig(
            viscosity_scale=0.90,
            heart_rate_hz=2.0,
            pulsatility=0.90,
        ),
        "High Visc + Noise": DistributionShiftConfig(
            viscosity_scale=1.35,
            heart_rate_hz=1.4,
            pulsatility=0.80,
            brownian_scale=5.0,
            flow_sense_noise_std=0.04,
            goal_noise_std=0.0004,
        ),
    }

    summaries, raw_results = evaluate_planners(
        env,
        planners,
        scenarios,
        targets=CardioNavEnv.DISTAL_TARGETS,
        seeds=(101, 202),
    )
    print_summary_table(summaries)

    bench_png = assets_dir / "phase4_baselines_benchmark.png"
    save_benchmark_chart(summaries, bench_png)

    # Pick one episode per planner targeting om1_tip under High Visc + Noise for 3D visual
    demo_eps = [
        r for r in raw_results
        if r.scenario_name == "High Visc + Noise" and r.target_tip == "om1_tip" and r.seed == 101
    ]
    comp_png = assets_dir / "phase4_3d_comparison.png"
    render_3d_planner_comparison(env, demo_eps, comp_png, show_interactive=args.show)
    print(f"\n[Visual] Saved benchmark chart : {bench_png}")
    print(f"[Visual] Saved 3D comparison   : {comp_png}")


if __name__ == "__main__":
    main()
