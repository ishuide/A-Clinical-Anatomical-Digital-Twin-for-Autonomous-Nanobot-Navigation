"""
demo_phase4_baselines.py
========================
Phase 4 benchmark for Cardio-Env 2.0 (calibrated small-robot regime).

Compares planners (passive drift, flow-blind, potential field, streamline selection, each
optionally wrapped in the robust CBF safety filter) on all 5 distal coronary targets under:
  1. Rest flow (100%)                       - physiological resting coronary flow
  2. Partial occlusion (10%)
  3. Balloon occlusion (2%)                 - proximal balloon, near-stasis
  4. Balloon + shifts                       - 2% flow, 108 bpm, Gamma 0.9, +20% viscosity,
                                              70% field strength, 100 um localisation noise,
                                              10% flow-sensing noise

Headline numbers use EVAL_SEEDS (20 per target), disjoint from the TUNING_SEEDS used to
choose planner parameters. Rates carry Wilson 95% intervals.

Outputs:
  - results/phase4_benchmark.md (tables with confidence intervals; tracked in git)
  - exported_assets/phase4_baselines_benchmark.png
  - exported_assets/phase4_3d_comparison.png

Run:
    .venv/Scripts/python.exe demo_phase4_baselines.py            # full evaluation (~10 min)
    .venv/Scripts/python.exe demo_phase4_baselines.py --quick    # 3 seeds per target
    .venv/Scripts/python.exe demo_phase4_baselines.py --show     # interactive 3D view
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pyvista as pv  # noqa: E402

from cardio_env import (  # noqa: E402
    EVAL_SEEDS,
    AggregateMetrics,
    CardioNavEnv,
    CBFSafetyFilter,
    DistributionShiftConfig,
    EpisodeResult,
    FlowAwarePotentialPlanner,
    GradientOnlyPlanner,
    GraphGuidedPlanner,
    PassiveDriftPlanner,
    RiskAwareGraphCBFPlanner,
    add_studio_lighting,
    compute_cardiac_camera,
    evaluate_planners,
    format_summary_table,
    paired_difference_ci,
)

PLANNER_COLORS = ["#94a3b8", "#ef4444", "#fca5a5", "#f59e0b", "#fde68a", "#38bdf8", "#22c55e"]

SCENARIOS = {
    "Rest flow (100%)": DistributionShiftConfig(),
    "Partial occlusion (10%)": DistributionShiftConfig(flow_scale=0.10),
    "Balloon occlusion (2%)": DistributionShiftConfig(flow_scale=0.02),
    "Balloon + shifts": DistributionShiftConfig(
        flow_scale=0.02,
        heart_rate_hz=1.8,
        pulsatility=0.90,
        viscosity_scale=1.20,
        actuation_scale=0.70,
        position_noise_std_m=1.0e-4,
        flow_sense_noise_frac=0.10,
    ),
}


def make_planners() -> list:
    return [
        PassiveDriftPlanner(),
        GradientOnlyPlanner(),
        CBFSafetyFilter(GradientOnlyPlanner()),
        FlowAwarePotentialPlanner(),
        CBFSafetyFilter(FlowAwarePotentialPlanner()),
        GraphGuidedPlanner(),
        RiskAwareGraphCBFPlanner(),
    ]


def save_benchmark_chart(summaries: list[AggregateMetrics], out_path: Path) -> None:
    """2x2 grouped bars: success (seed-clustered 95% CI), safe success, contact %, time to goal."""
    scenarios = list(dict.fromkeys(m.scenario_name for m in summaries))
    planners = list(dict.fromkeys(m.planner_name for m in summaries))
    lookup = {(m.scenario_name, m.planner_name): m for m in summaries}

    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), dpi=150)
    fig.patch.set_facecolor("#0b1120")
    for ax in axes.flat:
        ax.set_facecolor("#111827")
        ax.grid(True, axis="y", alpha=0.22, linestyle="--")

    x = np.arange(len(scenarios))
    width = 0.8 / len(planners)
    panels = [
        (axes[0, 0], "Success rate (%) with Wilson 95% CI", lambda m: m.success_rate_pct, lambda m: m.success_ci_pct, (0, 105)),
        (axes[0, 1], "Contact-free success rate (%)", lambda m: m.safe_success_rate_pct, lambda m: m.safe_success_ci_pct, (0, 105)),
        (axes[1, 0], "Control steps in wall contact (%)", lambda m: 100.0 * m.mean_contact_fraction, None, None),
        (axes[1, 1], "Mean time to goal, successes (s)", lambda m: m.mean_time_to_goal_s, None, None),
    ]
    for ax, title, getter, ci_getter, ylim in panels:
        for i, p_name in enumerate(planners):
            ms = [lookup[(s, p_name)] for s in scenarios]
            vals = np.array([getter(m) for m in ms])
            offs = x + (i - (len(planners) - 1) / 2) * width
            if ci_getter is not None:
                cis = np.array([ci_getter(m) for m in ms])
                yerr = np.vstack([vals - cis[:, 0], cis[:, 1] - vals])
                ax.bar(offs, vals, width, yerr=yerr, capsize=2, label=p_name, color=PLANNER_COLORS[i], alpha=0.9, error_kw={"elinewidth": 0.8})
            else:
                # Undefined values (e.g. time to goal with zero successes) get no bar, not a zero bar
                ok = np.isfinite(vals)
                ax.bar(offs[ok], vals[ok], width, label=p_name, color=PLANNER_COLORS[i], alpha=0.9)
                for xo in offs[~ok]:
                    ax.text(xo, 0.0, "n/a", rotation=90, ha="center", va="bottom", fontsize=6, color="#94a3b8")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(scenarios, fontsize=9)
        if ylim is not None:
            ax.set_ylim(*ylim)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.95), ncol=4, fontsize=9,
               frameon=True, facecolor="#111827", edgecolor="#334155")
    fig.suptitle("Cardio-Env 2.0 Phase 4: calibrated 5 um robot (0.76 mm/s) across coronary flow regimes",
                 fontsize=13, fontweight="bold", color="white", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_markdown_report(
    summaries: list[AggregateMetrics],
    raw: list[EpisodeResult],
    seeds: tuple[int, ...],
    elapsed_s: float,
    out_path: Path,
    reference: str = PassiveDriftPlanner.name,
) -> None:
    lines = [
        "# Phase 4 benchmark results",
        "",
        "Generated by `demo_phase4_baselines.py`. Robot: 5 um radius, F_max = 0.25 nN "
        "(0.76 mm/s free-space speed). Control at 50 Hz, 30 s episode limit.",
        f"Seeds: {len(seeds)} per target ({seeds[0]}..{seeds[-1]}), 5 targets -> {5 * len(seeds)} episodes per cell. "
        f"Wall time {elapsed_s / 60:.1f} min.",
        "Planner parameters were chosen on TUNING_SEEDS (0..9) only.",
        "",
        "Statistics: one seed fixes the release point, cardiac phase and noise stream for all five "
        "targets, so seeds (not episodes) are the independent unit. Success intervals are Wilson "
        "intervals at n_eff = number of seeds (valid for any within-seed correlation); contact and "
        f"time intervals are Student-t over per-seed means. 'vs {reference}' is the paired "
        "success-rate difference over matched (seed, target) episodes, Student-t over seeds; "
        "an interval excluding 0 is a significant difference.",
        "",
    ]
    for scen in dict.fromkeys(m.scenario_name for m in summaries):
        lines += [f"## {scen}", "",
                  f"| Planner | Success % [95% CI] | vs {reference} pp [95% CI] | Contact-free % [95% CI] "
                  "| Wrong outlet | Inlet exit | Timeout | Time to goal s [95% CI] | Contact steps % | Min clearance um |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        ref_eps = [r for r in raw if r.scenario_name == scen and r.planner_name == reference]
        for m in (m for m in summaries if m.scenario_name == scen):
            eps = [r for r in raw if r.scenario_name == scen and r.planner_name == m.planner_name]
            if m.planner_name == reference or not ref_eps:
                d = "-"
            else:
                dm, dlo, dhi = paired_difference_ci(eps, ref_eps)
                d = f"{100 * dm:+.1f}" + ("" if np.isnan(dlo) else f" [{100 * dlo:+.1f}, {100 * dhi:+.1f}]")
            if np.isnan(m.mean_time_to_goal_s):
                t = "n/a"
            elif np.isnan(m.time_to_goal_ci_s[0]):
                t = f"{m.mean_time_to_goal_s:.2f} (n=1)"
            else:
                t = f"{m.mean_time_to_goal_s:.2f} [{m.time_to_goal_ci_s[0]:.2f}, {m.time_to_goal_ci_s[1]:.2f}]"
            lines.append(
                f"| {m.planner_name} | {m.success_rate_pct:.1f} [{m.success_ci_pct[0]:.1f}, {m.success_ci_pct[1]:.1f}] | {d} "
                f"| {m.safe_success_rate_pct:.1f} [{m.safe_success_ci_pct[0]:.1f}, {m.safe_success_ci_pct[1]:.1f}] "
                f"| {m.outcome_counts['wrong_outlet']} | {m.outcome_counts['exited_inlet']} "
                f"| {m.outcome_counts['timeout']} | {t} "
                f"| {100 * m.mean_contact_fraction:.2f} | {m.mean_min_clearance_um:.0f} |"
            )
        uncert = [m for m in summaries if m.scenario_name == scen and m.cbf_uncertified_steps]
        if uncert:
            lines.append("")
            lines.append("CBF fell back to its R_safe floor (guarantee not certified at this noise level) in: "
                         + ", ".join(f"{m.planner_name} ({m.cbf_uncertified_steps} steps)" for m in uncert))
        lines.append("")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def select_comparison_episodes(
    raw_results: list[EpisodeResult],
    scenario_name: str = "Balloon occlusion (2%)",
    planner_name: str = "Risk-Aware Graph + CBF",
    seeds: tuple[int, ...] = EVAL_SEEDS,
) -> tuple[tuple[int, str, list[EpisodeResult]] | None, tuple[int, str, list[EpisodeResult]] | None]:
    """
    Deterministically select (first success, first failure) for `planner_name` in `seeds` order.

    Returns ((succ_seed, succ_target, succ_episodes), (fail_seed, fail_target, fail_episodes)).
    """
    seed_rank = {s: idx for idx, s in enumerate(seeds)}
    candidates = [
        r for r in raw_results
        if r.scenario_name == scenario_name and r.planner_name == planner_name and r.seed in seed_rank
    ]
    candidates.sort(key=lambda r: (seed_rank[r.seed], r.target_tip))

    first_succ = next((r for r in candidates if r.success), None)
    first_fail = next((r for r in candidates if not r.success), None)

    def _gather(pick: EpisodeResult | None) -> tuple[int, str, list[EpisodeResult]] | None:
        if pick is None:
            return None
        eps = [
            r for r in raw_results
            if r.scenario_name == scenario_name and r.target_tip == pick.target_tip and r.seed == pick.seed
        ]
        return (pick.seed, pick.target_tip, eps)

    return _gather(first_succ), _gather(first_fail)


def render_3d_planner_comparison(
    env: CardioNavEnv,
    episodes: list[EpisodeResult],
    out_path: Path,
    title_tag: str = "Comparison",
    show_interactive: bool = False,
) -> None:
    """Render 3D trajectories of every planner for one (scenario, target, seed) episode."""
    target_tip = episodes[0].target_tip
    seed = episodes[0].seed
    plotter = pv.Plotter(off_screen=not show_interactive, window_size=(1400, 1000))
    plotter.set_background("#0b1120", top="#1a2438")
    plotter.enable_anti_aliasing("msaa")
    plotter.enable_depth_peeling(number_of_peels=4)
    add_studio_lighting(plotter)

    pv_heart = pv.read(env.digital_env.heart_stl_path) if env.digital_env.heart_stl_path else None
    pv_lumen = pv.read(env.digital_env.lumen_stl_path)
    if pv_heart is not None:
        plotter.add_mesh(pv_heart, color="#8b3a44", opacity=0.20, smooth_shading=True)
    plotter.add_mesh(pv_lumen, color="#fb7185", opacity=0.28, smooth_shading=True, specular=0.45)

    for i, ep in enumerate(episodes):
        col = PLANNER_COLORS[i % len(PLANNER_COLORS)]
        plotter.add_mesh(pv.lines_from_points(ep.positions), color=col, line_width=4.0, label=ep.planner_name)
        plotter.add_points(ep.positions[-1:], color=col, point_size=12, render_points_as_spheres=True)

    goal_pos = env.digital_env.graph.nodes[target_tip]["pos"]
    plotter.add_points(goal_pos[None, :], color="#fde047", point_size=15, render_points_as_spheres=True)
    plotter.add_point_labels(
        goal_pos[None, :],
        [f"Target: {target_tip}"],
        font_size=12,
        text_color="#fef08a",
        shape_color="#0f172a",
        shape_opacity=0.75,
        always_visible=True,
    )

    plotter.add_legend(loc="lower left", bcolor="#0f172a", border=True, size=(0.33, 0.18))
    plotter.add_text(
        f"Cardio-Env 2.0 Phase 4: {title_tag} (Target: {target_tip}, Seed: {seed})\n{episodes[0].scenario_name}",
        position="upper_left",
        font_size=11,
        color="white",
    )

    bounds = np.array(pv_heart.bounds if pv_heart is not None else pv_lumen.bounds)
    plotter.camera_position = compute_cardiac_camera(bounds)

    if show_interactive:
        plotter.show(auto_close=False)
    plotter.screenshot(str(out_path))
    plotter.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Phase 4 navigation benchmark.")
    parser.add_argument("--show", action="store_true", help="Open interactive 3D comparison window.")
    parser.add_argument("--quick", action="store_true", help="3 evaluation seeds per target instead of 20.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    assets_dir = root / "exported_assets"
    env = CardioNavEnv(assets_dir=assets_dir)
    seeds = EVAL_SEEDS[:3] if args.quick else EVAL_SEEDS

    t0 = time.perf_counter()
    summaries, raw_results = evaluate_planners(env, make_planners(), SCENARIOS, seeds=seeds)
    elapsed = time.perf_counter() - t0
    print(format_summary_table(summaries))

    report = root / "results" / ("phase4_benchmark_quick.md" if args.quick else "phase4_benchmark.md")
    write_markdown_report(summaries, raw_results, seeds, elapsed, report)
    # Quick runs must not overwrite the full-benchmark chart
    bench_png = assets_dir / ("phase4_baselines_benchmark_quick.png" if args.quick else "phase4_baselines_benchmark.png")
    save_benchmark_chart(summaries, bench_png)

    succ_pick, fail_pick = select_comparison_episodes(raw_results, seeds=seeds)
    suffix = "_quick" if args.quick else ""
    rendered: list[Path] = []
    if succ_pick is not None:
        succ_png = assets_dir / f"phase4_3d_comparison_success{suffix}.png"
        render_3d_planner_comparison(env, succ_pick[2], succ_png, title_tag="Success", show_interactive=args.show)
        rendered.append(succ_png)
    if fail_pick is not None:
        fail_png = assets_dir / f"phase4_3d_comparison_failure{suffix}.png"
        render_3d_planner_comparison(env, fail_pick[2], fail_png, title_tag="Failure", show_interactive=args.show)
        rendered.append(fail_png)
    vis_msg = " ".join(f"[Visual] {p}" for p in rendered)
    print(f"\n[Report] {report}\n[Visual] {bench_png}\n{vis_msg}  ({elapsed / 60:.1f} min)")


if __name__ == "__main__":
    main()
