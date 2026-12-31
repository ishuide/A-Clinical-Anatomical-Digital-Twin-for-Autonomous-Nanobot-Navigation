"""
Benchmark classical and zero-shot RL planners across the full SimVascular VMR cohort.

Evaluates EVAL_SEEDS (1000..1019) across all distal outlets of every tree in
exported_assets/vmr_cohort/manifest.json under Rest (100%), Balloon (2%), and
Balloon + shifts, saving results to results/vmr_cohort_benchmark.md.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import concurrent.futures
import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import torch

from cardio_env.benchmark import (
    EVAL_SEEDS,
    EpisodeResult,
    aggregate,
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


CACHE_DIR = Path("results/.vmr_cohort_cache")


def _disease_code(model_id: str) -> str:
    return model_id.rsplit("_", 1)[-1]


def _cache_path(model_id: str) -> Path:
    return CACHE_DIR / f"{model_id}.json"


def _summaries_from_raw(raw: list[EpisodeResult]) -> list:
    cells: dict[tuple[str, str], list[EpisodeResult]] = {}
    for r in raw:
        cells.setdefault((r.scenario_name, r.planner_name), []).append(r)
    return [aggregate(batch) for batch in cells.values()]


def _load_cached(model_info: dict) -> tuple[dict, list, list[EpisodeResult], float] | None:
    """Per-tree results from an earlier (possibly interrupted) run, so finished trees are not rerun."""
    path = _cache_path(model_info["model_id"])
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    raw = [EpisodeResult(**d, positions=np.empty((0, 3))) for d in data["episodes"]]
    return model_info, _summaries_from_raw(raw), raw, float(data["wall_s"])


def _save_cache(model_id: str, raw: list[EpisodeResult], wall_s: float) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    # Trajectories (`positions`) are not used by the report and are dropped to keep the cache small.
    episodes = [
        {
            f.name: getattr(r, f.name).item() if hasattr(getattr(r, f.name), "item") else getattr(r, f.name)
            for f in dataclasses.fields(r)
            if f.name != "positions"
        }
        for r in raw
    ]
    payload = {"wall_s": wall_s, "episodes": episodes}
    _cache_path(model_id).write_text(json.dumps(payload), encoding="utf-8")


def _tag_tree(raw: list[EpisodeResult], model_id: str) -> list[EpisodeResult]:
    """Outlet names (tip_*) repeat across trees; prefix them so pooled (seed, target) pairing stays unique."""
    return [dataclasses.replace(r, target_tip=f"{model_id}/{r.target_tip}") for r in raw]


def _evaluate_one_model(model_info: dict) -> tuple[dict, float, int]:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    topo_path = Path("exported_assets/vmr_cohort") / model_info["file"]
    env = CardioNavEnv(anatomy="patient_vmr", topology_path=topo_path, load_trimesh=False)
    outlets = tuple(env.digital_env.outlet_nodes)
    return _run_model(model_info, env, outlets)


def cohort_planners():
    res_ckpt = Path("checkpoints/ppo_residual_gnn_balloon.pt")
    bc_ckpt = Path("checkpoints/ppo_bc_gnn_balloon.pt")

    return [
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


def _run_model(model_info, env, outlets):
    model_id = model_info["model_id"]
    planners = cohort_planners()
    t0 = time.perf_counter()
    summaries, raw_results = evaluate_planners(env, planners, SCENARIOS, targets=outlets, seeds=EVAL_SEEDS)
    wall_s = time.perf_counter() - t0
    _save_cache(model_id, raw_results, wall_s)
    return model_info, wall_s, len(raw_results)


def run_benchmark(
    manifest_path: Path = Path("exported_assets/vmr_cohort/manifest.json"),
    report_path: Path = Path("results/vmr_cohort_benchmark.md"),
    max_workers: int = 9,
) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    models = manifest["models"]

    t0 = time.perf_counter()
    per_model_outputs: list[tuple[dict, list, list[EpisodeResult], float]] = []
    pending = []
    for m in models:
        cached = _load_cached(m)
        if cached is None:
            pending.append(m)
        else:
            per_model_outputs.append(cached)
            print(f"[cached] {m['model_id']} ({len(cached[2])} episodes, {cached[3]:.1f}s)", flush=True)
    if pending:
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(max_workers, len(pending))) as pool:
            futures = {pool.submit(_evaluate_one_model, m): m for m in pending}
            for fut in concurrent.futures.as_completed(futures):
                m = futures[fut]
                _, wall_s, n_eps = fut.result()
                cached = _load_cached(m)
                assert cached is not None
                per_model_outputs.append(cached)
                print(f"[done] {m['model_id']} in {wall_s:.1f}s ({n_eps} episodes)", flush=True)

    total_wall_s = time.perf_counter() - t0
    order = {m["model_id"]: i for i, m in enumerate(models)}
    per_model_outputs.sort(key=lambda item: order[item[0]["model_id"]])

    all_raw: list[EpisodeResult] = []
    for info, _, raw, _ in per_model_outputs:
        all_raw.extend(_tag_tree(raw, info["model_id"]))
    # Each worker's wall time is its own; parallel totals depend on how many trees were cached.
    sum_worker_s = sum(w for _, _, _, w in per_model_outputs)

    pooled_summaries = []
    for scen_name in SCENARIOS:
        for pname in [
            "Passive Drift",
            "Flow-Aware Potential Field",
            "Flow-Aware Potential Field + CBF",
            "Graph-Guided (Streamline Selection)",
            "Risk-Aware Graph + CBF",
            "Residual GNN+PPO",
            "Residual GNN+PPO + CBF",
            "BC+PPO (GNN)",
            "BC+PPO (GNN) + CBF",
        ]:
            eps = [r for r in all_raw if r.scenario_name == scen_name and r.planner_name == pname]
            if eps:
                pooled_summaries.append(aggregate(eps))
    pooled_table = format_summary_table(pooled_summaries)

    paired_lines: list[str] = []
    for scen_name in SCENARIOS:
        passive_eps = [r for r in all_raw if r.scenario_name == scen_name and r.planner_name == "Passive Drift"]
        gg_eps = [
            r
            for r in all_raw
            if r.scenario_name == scen_name and r.planner_name == "Graph-Guided (Streamline Selection)"
        ]
        for s in [m for m in pooled_summaries if m.scenario_name == scen_name]:
            if s.planner_name == "Passive Drift":
                continue
            cand_eps = [r for r in all_raw if r.scenario_name == scen_name and r.planner_name == s.planner_name]
            dp, lp, hp = paired_difference_ci(cand_eps, passive_eps)
            line = (
                f"- **{scen_name} | {s.planner_name}** vs Passive Drift: "
                f"`{100.0 * dp:+.1f} pp [{100.0 * lp:+.1f}, {100.0 * hp:+.1f}]`"
            )
            if "GNN" in s.planner_name:
                dg, lg, hg = paired_difference_ci(cand_eps, gg_eps)
                line += f" | vs Graph-Guided: `{100.0 * dg:+.1f} pp [{100.0 * lg:+.1f}, {100.0 * hg:+.1f}]`"
            paired_lines.append(line)

    per_patient_rows: list[str] = []
    for info, summaries, _, model_wall_s in per_model_outputs:
        mid = info["model_id"]
        cat = _disease_code(mid)
        split = info["split"]
        n_out = info["num_outlets"]
        by_key = {(s.scenario_name, s.planner_name): s for s in summaries}
        for scen in ("Rest (100%)", "Balloon (2%)", "Balloon + shifts"):
            p_pass = by_key[(scen, "Passive Drift")]
            p_gg = by_key[(scen, "Graph-Guided (Streamline Selection)")]
            p_res = by_key[(scen, "Residual GNN+PPO")]
            p_bc = by_key[(scen, "BC+PPO (GNN)")]
            per_patient_rows.append(
                f"| `{mid}` | {split} | {cat} | {n_out} | {scen} | "
                f"{p_pass.success_rate_pct:.1f}% [{p_pass.success_ci_pct[0]:.1f}, {p_pass.success_ci_pct[1]:.1f}] | "
                f"{p_gg.success_rate_pct:.1f}% [{p_gg.success_ci_pct[0]:.1f}, {p_gg.success_ci_pct[1]:.1f}] | "
                f"{p_res.success_rate_pct:.1f}% [{p_res.success_ci_pct[0]:.1f}, {p_res.success_ci_pct[1]:.1f}] | "
                f"{p_bc.success_rate_pct:.1f}% [{p_bc.success_ci_pct[0]:.1f}, {p_bc.success_ci_pct[1]:.1f}] | "
                f"{model_wall_s:.0f}s |"
            )

    # Also compute pooled Wilson CI by disease category for Balloon (2%)
    cat_lines: list[str] = []
    for cat in ("H", "CAD", "KD", "SVGD"):
        cat_raw = [
            r
            for info, _, raw, _ in per_model_outputs
            if _disease_code(info["model_id"]) == cat
            for r in _tag_tree(raw, info["model_id"])
            if r.scenario_name == "Balloon (2%)"
        ]
        if not cat_raw:
            continue
        n_trees = sum(1 for info, _, _, _ in per_model_outputs if _disease_code(info["model_id"]) == cat)
        parts = []
        for pname, label in (
            ("Passive Drift", "Passive"),
            ("Graph-Guided (Streamline Selection)", "Graph-Guided"),
            ("Residual GNN+PPO", "Residual GNN+PPO"),
            ("BC+PPO (GNN)", "BC+PPO (GNN)"),
        ):
            # Seed-clustered Wilson interval (n_eff = number of seeds), same as the pooled table.
            m = aggregate([r for r in cat_raw if r.planner_name == pname])
            parts.append(
                f"{label}: {m.success_rate_pct:.1f}% [{m.success_ci_pct[0]:.1f}, {m.success_ci_pct[1]:.1f}]"
            )
        cat_lines.append(f"- **{cat}** ({n_trees} trees): " + " | ".join(parts))

    lines = [
        f"# SimVascular VMR Cohort Benchmark (All {len(models)} Patient Trees)",
        "",
        "## Setup",
        f"- **Cohort:** All {len(models)} trees in [`exported_assets/vmr_cohort/manifest.json`](../exported_assets/vmr_cohort/manifest.json)",
        "- **Seeds:** `EVAL_SEEDS` (`1000..1019`, 20 seeds per tree, `n_eff = 20` seeds for Wilson 95% CIs and paired Student-t CIs)",
        f"- **Wall time:** {total_wall_s / 60.0:.1f} min for this invocation (up to {max_workers} parallel workers); "
        f"sum of per-tree worker times {sum_worker_s / 60.0:.1f} min (see Worker Time column)",
        "- **RL Transfer:** Zero-shot evaluation of checkpoints trained on procedural `TRAIN_SEEDS` (no fine-tuning on patient anatomy)",
        "",
        f"## Pooled Summary Table (All {len(models)} Trees, Wilson 95% CIs at n_eff = 20 seeds, seeds clustered across trees)",
        "```text",
        pooled_table,
        "```",
        "",
        "### Pooled Paired Differences (Student-t 95% CI, n_eff = 20 seeds)",
        *paired_lines,
        "",
        "## Balloon (2%) Pooled by Disease Category (Wilson 95% CIs at n_eff = 20 seeds)",
        *cat_lines,
        "",
        "## Per-Patient Breakdown (Success % [95% CI] at n_eff = 20 seeds)",
        "| Model | Split | Disease | Outlets | Scenario | Passive Drift | Graph-Guided | Residual GNN+PPO | BC+PPO (GNN) | Worker Time |",
        "|---|---|---|---:|---|---|---|---|---|---:|",
        *per_patient_rows,
        "",
    ]

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved VMR cohort benchmark report to {report_path}")


if __name__ == "__main__":
    run_benchmark()
