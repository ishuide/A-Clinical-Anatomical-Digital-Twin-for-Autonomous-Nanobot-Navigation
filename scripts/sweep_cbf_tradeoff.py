"""
Measure the CBF safety-vs-reachability trade-off across sensor position noise
and k-sigma confidence margins on EVAL_SEEDS under balloon occlusion (2% flow).
"""

from __future__ import annotations

from pathlib import Path

from cardio_env.benchmark import EVAL_SEEDS, evaluate_planners, paired_difference_ci
from cardio_env.gym_env import CardioNavEnv, DistributionShiftConfig
from cardio_env.planners import GraphGuidedPlanner, RiskAwareGraphCBFPlanner

NOISE_LEVELS_M = (0.0, 100e-6, 250e-6)
K_SIGMA_LEVELS = (1.0, 2.0, 3.0)


def run_sweep(report_path: Path = Path("results/cbf_tradeoff_sweep.md")) -> None:
    env = CardioNavEnv(load_trimesh=False)
    scenarios = {
        f"sigma_pos={int(round(sig * 1e6))}um": DistributionShiftConfig(
            flow_scale=0.02,
            position_noise_std_m=sig,
        )
        for sig in NOISE_LEVELS_M
    }
    planners = [
        GraphGuidedPlanner(),
        *[RiskAwareGraphCBFPlanner(noise_k_sigma=k) for k in K_SIGMA_LEVELS],
    ]
    # Give each k-sigma planner a distinct name for grouping.
    for p in planners[1:]:
        p.name = f"Risk-Aware Graph + CBF (k={int(p.noise_k_sigma)})"

    summaries, raw_results = evaluate_planners(env, planners, scenarios, seeds=EVAL_SEEDS)

    lines = [
        "# CBF Safety-vs-Reachability Trade-Off Sweep (EVAL_SEEDS 1000..1019, Balloon 2%)",
        "",
        "| Position Noise | Planner | Success % [95% CI] | Safe % [95% CI] | Uncertified Steps | Delta vs Graph-Guided (pp) |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for scen_name in scenarios:
        gg_eps = [
            r
            for r in raw_results
            if r.scenario_name == scen_name and r.planner_name == "Graph-Guided (Streamline Selection)"
        ]
        for s in [m for m in summaries if m.scenario_name == scen_name]:
            if s.planner_name == "Graph-Guided (Streamline Selection)":
                delta_str = "ref"
            else:
                cand_eps = [
                    r for r in raw_results if r.scenario_name == scen_name and r.planner_name == s.planner_name
                ]
                d, lo, hi = paired_difference_ci(cand_eps, gg_eps)
                delta_str = f"{100.0 * d:+.1f} [{100.0 * lo:+.1f}, {100.0 * hi:+.1f}]"
            lines.append(
                f"| {scen_name.replace('sigma_pos=', '')} | {s.planner_name} | "
                f"{s.success_rate_pct:.1f}% [{s.success_ci_pct[0]:.1f}, {s.success_ci_pct[1]:.1f}] | "
                f"{s.safe_success_rate_pct:.1f}% [{s.safe_success_ci_pct[0]:.1f}, {s.safe_success_ci_pct[1]:.1f}] | "
                f"{s.cbf_uncertified_steps:,} | {delta_str} |"
            )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(f"\nWrote {report_path}", flush=True)


if __name__ == "__main__":
    run_sweep()
