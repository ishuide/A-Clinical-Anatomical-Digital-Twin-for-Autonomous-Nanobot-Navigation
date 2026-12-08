"""
Benchmark classical and zero-shot RL planners on the SimVascular VMR patient coronary tree.

Evaluates EVAL_SEEDS (1000..1019) across all 6 distal outlets under Rest (100%),
Balloon (2%), and Balloon + shifts, saving results to results/patient_vmr_benchmark.md.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import time
from pathlib import Path

import torch

from cardio_env.benchmark import (
    EVAL_SEEDS,
    evaluate_planners,
    format_summary_table,
    paired_difference_ci,
)
from cardio_env.graph_rl import GNNPPOPlanner, ResidualGNNPlanner
from cardio_env.gym_env import CardioNavEnv, DistributionShiftConfig
from cardio_env.planners import (
    CBFSafetyFilter,
    FlowAwarePotentialPlanner,
    GraphGuidedPlanner,
    PassiveDriftPlanner,
    RiskAwareGraphCBFPlanner,
)

SCENARIOS = {
    "Rest (100%)": DistributionShiftConfig(),
    "Balloon (2%)": DistributionShiftConfig(flow_scale=0.02),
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


def run_benchmark(report_path: Path = Path("results/patient_vmr_benchmark.md")) -> None:
    torch.set_num_threads(1)
    env = CardioNavEnv(anatomy="patient_vmr", load_trimesh=False)
    outlets = tuple(env.digital_env.outlet_nodes)
    res_ckpt = Path("checkpoints/ppo_residual_gnn_balloon.pt")
    bc_ckpt = Path("checkpoints/ppo_bc_gnn_balloon.pt")

    planners = [
        PassiveDriftPlanner(),
        FlowAwarePotentialPlanner(),
        CBFSafetyFilter(FlowAwarePotentialPlanner()),
        GraphGuidedPlanner(),
        RiskAwareGraphCBFPlanner(),
        ResidualGNNPlanner(res_ckpt, name="Residual GNN+PPO", device="cpu"),
        CBFSafetyFilter(
            ResidualGNNPlanner(res_ckpt, name="Residual GNN+PPO", device="cpu"),
            name="Residual GNN+PPO + CBF",
        ),
        GNNPPOPlanner(bc_ckpt, name="BC+PPO (GNN)", device="cpu"),
        CBFSafetyFilter(
            GNNPPOPlanner(bc_ckpt, name="BC+PPO (GNN)", device="cpu"),
            name="BC+PPO (GNN) + CBF",
        ),
    ]

    t0 = time.perf_counter()
    summaries, raw_results = evaluate_planners(env, planners, SCENARIOS, targets=outlets, seeds=EVAL_SEEDS)
    wall_s = time.perf_counter() - t0
    table = format_summary_table(summaries)
    print("\n" + table, flush=True)

    paired_lines: list[str] = []
    for scen_name in SCENARIOS:
        passive_eps = [r for r in raw_results if r.scenario_name == scen_name and r.planner_name == "Passive Drift"]
        gg_eps = [
            r
            for r in raw_results
            if r.scenario_name == scen_name and r.planner_name == "Graph-Guided (Streamline Selection)"
        ]
        for s in [m for m in summaries if m.scenario_name == scen_name]:
            if s.planner_name == "Passive Drift":
                continue
            cand_eps = [r for r in raw_results if r.scenario_name == scen_name and r.planner_name == s.planner_name]
            dp, lp, hp = paired_difference_ci(cand_eps, passive_eps)
            line = (
                f"- **{scen_name} | {s.planner_name}** vs Passive Drift: "
                f"`{100.0 * dp:+.1f} pp [{100.0 * lp:+.1f}, {100.0 * hp:+.1f}]`"
            )
            if "GNN" in s.planner_name:
                dg, lg, hg = paired_difference_ci(cand_eps, gg_eps)
                line += f" | vs Graph-Guided: `{100.0 * dg:+.1f} pp [{100.0 * lg:+.1f}, {100.0 * hg:+.1f}]`"
            paired_lines.append(line)

    md_lines = [
        "# Patient-Derived SimVascular VMR Coronary Benchmark (`0066_H_CORO_H`)",
        "",
        "## Setup",
        "- **Anatomy:** `anatomy='patient_vmr'` ([`exported_assets/patient_vmr_coronary_topology.json`](../exported_assets/patient_vmr_coronary_topology.json), 12 nodes, 11 edges, 6 distal outlets)",
        f"- **Outlets ({len(outlets)}):** `{', '.join(outlets)}`",
        f"- **Seeds:** `EVAL_SEEDS` (`1000..1019`, {len(EVAL_SEEDS)} seeds -> {len(EVAL_SEEDS) * len(outlets)} episodes/cell, `n_eff = {len(EVAL_SEEDS)}`)",
        f"- **Wall time:** {wall_s:.2f} s ({wall_s / 60.0:.2f} min)",
        "- **RL Transfer:** Zero-shot evaluation of checkpoints trained on procedural `TRAIN_SEEDS` (no fine-tuning on patient anatomy)",
        "",
        "## Summary Table (Wilson 95% CIs at n_eff = 20 seeds)",
        "```text",
        table,
        "```",
        "",
        "### Paired Differences (Student-t 95% CI, n_eff = 20 seeds)",
        *paired_lines,
        "",
        "### Outcome Breakdown",
    ]
    for s in summaries:
        oc = s.outcome_counts
        md_lines.append(
            f"- **{s.scenario_name} | {s.planner_name}**: success={oc['success']}, "
            f"wrong_outlet={oc['wrong_outlet']}, exited_inlet={oc['exited_inlet']}, "
            f"timeout={oc['timeout']}, contact_frac={100.0 * s.mean_contact_fraction:.2f}%, "
            f"min_clr={s.mean_min_clearance_um:.1f}um, cbf_uncertified={s.cbf_uncertified_steps}"
        )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nWrote {report_path} ({wall_s / 60.0:.2f} min)", flush=True)


if __name__ == "__main__":
    run_benchmark()
