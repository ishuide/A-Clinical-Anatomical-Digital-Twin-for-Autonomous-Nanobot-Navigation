"""
benchmark.py (Phase 4: Controlled Benchmarking Suite)
====================================================
Evaluates classical and learned planners across distal coronary targets and
physiological/sensing distribution shifts, recording:
  - Navigation success rate & collision-free success rate
  - Geodesic path efficiency (graph_length / actual_path_length)
  - Collision count & minimum endothelial wall clearance
  - Mean normalized control effort & planner CPU compute cost (us/step)
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from cardio_env.gym_env import CardioNavEnv, DistributionShiftConfig
from cardio_env.planners import BasePlanner


@dataclass
class EpisodeResult:
    planner_name: str
    scenario_name: str
    target_tip: str
    seed: int
    success: bool
    collision_free_success: bool
    steps: int
    path_length_m: float
    geodesic_length_m: float
    geodesic_efficiency_pct: float
    collisions: int
    min_clearance_um: float
    mean_effort: float
    planner_us_per_step: float
    positions: np.ndarray


@dataclass
class AggregateMetrics:
    planner_name: str
    scenario_name: str
    episodes: int
    success_rate_pct: float
    safe_success_rate_pct: float
    mean_efficiency_pct: float
    mean_collisions: float
    mean_min_clearance_um: float
    mean_effort: float
    planner_us_per_step: float


def _geodesic_length(env: CardioNavEnv, target_tip: str, start_pos: np.ndarray) -> float:
    """Remaining centerline arc length from episode start_pos to target minus goal tolerance."""
    full_rem = env.digital_env.path_geodesic_length(start_pos, target_tip)
    return float(max(1e-9, full_rem - env.goal_tol_m))


def run_episode(
    env: CardioNavEnv,
    planner: BasePlanner,
    scenario_name: str,
    target_tip: str,
    seed: int,
    shift_cfg: DistributionShiftConfig,
) -> EpisodeResult:
    """Execute one controlled rollout of `planner` in `env`."""
    obs, info = env.reset(seed=seed, options={"target_tip": target_tip, "shift_cfg": shift_cfg})
    planner.reset(env, target_tip)

    positions = [info["pos"].copy()]
    efforts = []
    plan_time_s = 0.0
    terminated = False
    truncated = False

    while not (terminated or truncated):
        t0 = time.perf_counter()
        action = planner.act(obs, info)
        plan_time_s += time.perf_counter() - t0

        obs, _, terminated, truncated, info = env.step(action)
        positions.append(info["pos"].copy())
        efforts.append(float(info["action_effort"]) ** 2)

    geo_len = _geodesic_length(env, target_tip, env.start_pos)
    actual_len = max(float(info["total_path_length"]), 1e-9)
    success = bool(info.get("reached_goal", False))
    collisions = int(info["collision_count"])
    steps = max(int(info["step"]), 1)

    return EpisodeResult(
        planner_name=planner.name,
        scenario_name=scenario_name,
        target_tip=target_tip,
        seed=seed,
        success=success,
        collision_free_success=success and (collisions == 0),
        steps=steps,
        path_length_m=actual_len,
        geodesic_length_m=geo_len,
        geodesic_efficiency_pct=min(100.0, geo_len / actual_len * 100.0) if success else 0.0,
        collisions=collisions,
        min_clearance_um=float(info["min_clearance_m"]) * 1e6,
        mean_effort=float(np.mean(efforts)) if efforts else 0.0,
        planner_us_per_step=(plan_time_s / steps) * 1e6,
        positions=np.asarray(positions),
    )


def evaluate_planners(
    env: CardioNavEnv,
    planners: Iterable[BasePlanner],
    scenarios: dict[str, DistributionShiftConfig],
    targets: Iterable[str] = CardioNavEnv.DISTAL_TARGETS,
    seeds: Iterable[int] = (101, 202),
) -> tuple[list[AggregateMetrics], list[EpisodeResult]]:
    """Run all planners across all scenarios, distal targets, and seeds."""
    raw_results: list[EpisodeResult] = []
    summaries: list[AggregateMetrics] = []
    target_list = list(targets)
    seed_list = list(seeds)

    try:
        for scen_name, shift_cfg in scenarios.items():
            for planner in planners:
                ep_batch: list[EpisodeResult] = []
                for tip in target_list:
                    for seed in seed_list:
                        res = run_episode(env, planner, scen_name, tip, seed, shift_cfg)
                        ep_batch.append(res)
                        raw_results.append(res)

                succ_effs = [r.geodesic_efficiency_pct for r in ep_batch if r.success]
                summaries.append(
                    AggregateMetrics(
                        planner_name=planner.name,
                        scenario_name=scen_name,
                        episodes=len(ep_batch),
                        success_rate_pct=float(np.mean([r.success for r in ep_batch]) * 100.0),
                        safe_success_rate_pct=float(np.mean([r.collision_free_success for r in ep_batch]) * 100.0),
                        mean_efficiency_pct=float(np.mean(succ_effs)) if succ_effs else 0.0,
                        mean_collisions=float(np.mean([r.collisions for r in ep_batch])),
                        mean_min_clearance_um=float(np.mean([r.min_clearance_um for r in ep_batch])),
                        mean_effort=float(np.mean([r.mean_effort for r in ep_batch])),
                        planner_us_per_step=float(np.mean([r.planner_us_per_step for r in ep_batch])),
                    )
                )
    finally:
        env._apply_shift(env.default_shift_cfg)

    return summaries, raw_results
