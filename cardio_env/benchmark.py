"""
benchmark.py (Phase 4: Controlled Benchmarking Suite)
====================================================
Evaluates planners across distal coronary targets, flow regimes and distribution shifts.

Statistical hygiene:
  - Planner parameters may only be tuned on TUNING_SEEDS; headline numbers use EVAL_SEEDS
    (disjoint), so reported results are not fitted to the evaluation episodes.
  - Rates are reported with Wilson 95% intervals, means with Student-t 95% intervals.
  - No metric is clipped: path_ratio = travelled / geodesic length is reported raw
    (values < 1 mean the robot cut inside curves; it is a shape statistic, not a score).

Per episode:
  outcome (success / wrong_outlet / exited_inlet / timeout), time to outcome, number of
  wall-contact events and fraction of control steps in contact, minimum wall clearance,
  mean normalised control effort, planner CPU time per step.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from cardio_env.gym_env import CardioNavEnv, DistributionShiftConfig
from cardio_env.planners import BasePlanner

TUNING_SEEDS: tuple[int, ...] = tuple(range(0, 10))
TRAIN_SEEDS: tuple[int, ...] = tuple(range(100, 1000))
EVAL_SEEDS: tuple[int, ...] = tuple(range(1000, 1020))

PATIENT_TRAIN_MODELS: tuple[str, ...] = (
    "0073_H_CORO_H",
    "0075_H_CORO_CAD",
    "0068_H_CORO_KD",
    "0070_H_CORO_KD",
    "0147_H_CORO_SVGD",
    "0169_H_CORO_KD",
    "0170_H_CORO_KD",
)
PATIENT_EVAL_MODELS: tuple[str, ...] = ("0066_H_CORO_H", "0076_H_CORO_CAD")

# Two-sided 97.5% Student-t quantiles for df <= 30 (table); Cornish-Fisher expansion above.
_T975 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
    10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110,
    18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
    26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}
_Z975 = 1.959963984540054


def t_quantile_975(df: int) -> float:
    """97.5% Student-t quantile: exact table for df <= 30, 4-term Cornish-Fisher beyond (err < 1e-4)."""
    if df < 1:
        raise ValueError(f"df must be >= 1, got {df}")
    if df in _T975:
        return _T975[df]
    z = _Z975
    return (
        z
        + (z**3 + z) / (4 * df)
        + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)
        + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * df**3)
    )


def wilson_interval(successes: int, n: int, z: float = _Z975) -> tuple[float, float]:
    """Wilson score 95% interval for a binomial proportion; (0, 1) when n == 0."""
    if n < 0 or successes < 0 or successes > n:
        raise ValueError(f"invalid counts successes={successes}, n={n}")
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    # At p = 0 or 1 the bound is exactly 0 or 1 analytically; avoid round-off like 0.9999999999999999
    lo = 0.0 if successes == 0 else max(0.0, center - half)
    hi = 1.0 if successes == n else min(1.0, center + half)
    return lo, hi


def clustered_rate_ci(flags: Sequence[bool], clusters: Sequence[object], z: float = _Z975) -> tuple[float, float]:
    """
    Conservative 95% interval for a pooled success rate whose episodes share clusters.

    Episodes that share an evaluation seed share the release point, cardiac phase and noise
    stream, so they are not independent (a passive tracer's trajectory is identical for every
    target). The Kish design effect 1 + (m - 1) ICC never exceeds the cluster size m, so a
    Wilson score interval at the pooled rate with n_eff = n / m_max is valid for any
    within-seed correlation. With one episode per seed this is the plain Wilson interval.
    """
    n = len(flags)
    if n != len(clusters):
        raise ValueError("flags and clusters must have the same length")
    if n == 0:
        return 0.0, 1.0
    sizes: dict[object, int] = {}
    for c in clusters:
        sizes[c] = sizes.get(c, 0) + 1
    n_eff = n / max(sizes.values())
    succ = sum(bool(f) for f in flags)
    p = succ / n
    denom = 1.0 + z * z / n_eff
    center = (p + z * z / (2.0 * n_eff)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n_eff + z * z / (4.0 * n_eff * n_eff)) / denom
    lo = 0.0 if succ == 0 else max(0.0, center - half)
    hi = 1.0 if succ == n else min(1.0, center + half)
    return lo, hi


def _cluster_means(values: Sequence[float], clusters: Sequence[object]) -> list[float]:
    groups: dict[object, list[float]] = {}
    for v, c in zip(values, clusters, strict=True):
        groups.setdefault(c, []).append(float(v))
    return [float(np.mean(g)) for g in groups.values()]


def paired_difference_ci(a: Sequence[EpisodeResult], b: Sequence[EpisodeResult]) -> tuple[float, float, float]:
    """
    Success-rate difference a - b (fraction) with a Student-t 95% interval over seeds.

    Episodes are matched on (seed, target); each seed contributes the mean difference over
    its targets, so the interval treats seeds, the independent sampling unit, as samples.
    """
    ka = {(r.seed, r.target_tip): r.success for r in a}
    kb = {(r.seed, r.target_tip): r.success for r in b}
    if set(ka) != set(kb):
        raise ValueError("paired comparison needs the same (seed, target) episodes in both batches")
    keys = sorted(ka, key=str)
    diffs = [float(ka[k]) - float(kb[k]) for k in keys]
    return mean_ci(_cluster_means(diffs, [k[0] for k in keys]))


def mean_ci(values: Sequence[float]) -> tuple[float, float, float]:
    """Return (mean, lo, hi) Student-t 95% interval. Empty -> all NaN; n == 1 -> (x, NaN, NaN),
    since one sample carries no information about spread."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return math.nan, math.nan, math.nan
    m = float(arr.mean())
    if arr.size == 1:
        return m, math.nan, math.nan
    tq = t_quantile_975(arr.size - 1)
    half = tq * float(arr.std(ddof=1)) / math.sqrt(arr.size)
    return m, m - half, m + half


@dataclass
class EpisodeResult:
    planner_name: str
    scenario_name: str
    target_tip: str
    seed: int
    outcome: str
    success: bool
    safe_success: bool
    steps: int
    time_s: float
    path_length_m: float
    geodesic_length_m: float
    path_ratio: float
    contact_events: int
    contact_fraction: float
    min_clearance_um: float
    mean_effort: float
    planner_us_per_step: float
    positions: np.ndarray
    cbf_uncertified_steps: int = 0  # steps where a CBF filter fell back to its R_safe floor


@dataclass
class AggregateMetrics:
    """
    Summary of one (planner, scenario) cell. Seeds are the independent sampling unit:
    success intervals use `clustered_rate_ci`, and contact / time intervals are Student-t
    intervals over per-seed means (`n_seeds` samples), not over pooled episodes.
    """

    planner_name: str
    scenario_name: str
    episodes: int
    successes: int
    success_rate_pct: float
    success_ci_pct: tuple[float, float]
    safe_successes: int
    safe_success_rate_pct: float
    safe_success_ci_pct: tuple[float, float]
    outcome_counts: dict[str, int]
    mean_time_to_goal_s: float
    time_to_goal_ci_s: tuple[float, float]
    mean_contact_fraction: float
    contact_fraction_ci: tuple[float, float]
    mean_contact_events: float
    mean_min_clearance_um: float
    mean_effort: float
    planner_us_per_step: float
    cbf_uncertified_steps: int = 0
    n_seeds: int = 0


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
    geodesic = float(info["geodesic_to_goal"])

    positions = [info["pos"].copy()]
    efforts: list[float] = []
    plan_time_s = 0.0
    terminated = truncated = False
    while not (terminated or truncated):
        t0 = time.perf_counter()
        action = planner.act(obs, info)
        plan_time_s += time.perf_counter() - t0
        obs, _, terminated, truncated, info = env.step(action)
        positions.append(info["pos"].copy())
        efforts.append(float(info["action_effort"]) ** 2)

    steps = max(int(info["step"]), 1)
    outcome = str(info["outcome"])
    success = outcome == "success"
    contact_events = int(info["contact_events"])
    path_len = float(info["total_path_length"])
    return EpisodeResult(
        planner_name=planner.name,
        scenario_name=scenario_name,
        target_tip=target_tip,
        seed=seed,
        outcome=outcome,
        success=success,
        safe_success=success and contact_events == 0,
        steps=steps,
        time_s=float(info["t"]),
        path_length_m=path_len,
        geodesic_length_m=geodesic,
        path_ratio=path_len / max(geodesic, 1e-9),
        contact_events=contact_events,
        contact_fraction=int(info["contact_steps"]) / steps,
        min_clearance_um=float(info["min_clearance_m"]) * 1e6,
        mean_effort=float(np.mean(efforts)) if efforts else 0.0,
        planner_us_per_step=(plan_time_s / steps) * 1e6,
        positions=np.asarray(positions),
        cbf_uncertified_steps=int(getattr(planner, "uncertified", 0)),
    )


def aggregate(batch: Sequence[EpisodeResult]) -> AggregateMetrics:
    """Summarise a batch of episodes of one (planner, scenario) cell."""
    if not batch:
        raise ValueError("cannot aggregate an empty batch")
    n = len(batch)
    succ = sum(r.success for r in batch)
    safe = sum(r.safe_success for r in batch)
    seeds = [r.seed for r in batch]
    lo, hi = clustered_rate_ci([r.success for r in batch], seeds)
    slo, shi = clustered_rate_ci([r.safe_success for r in batch], seeds)
    won = [r for r in batch if r.success]
    t_mean, t_lo, t_hi = mean_ci(_cluster_means([r.time_s for r in won], [r.seed for r in won]))
    c_mean, c_lo, c_hi = mean_ci(_cluster_means([r.contact_fraction for r in batch], seeds))
    counts = {k: 0 for k in ("success", "wrong_outlet", "exited_inlet", "timeout")}
    for r in batch:
        counts[r.outcome] = counts.get(r.outcome, 0) + 1
    return AggregateMetrics(
        planner_name=batch[0].planner_name,
        scenario_name=batch[0].scenario_name,
        episodes=n,
        successes=succ,
        success_rate_pct=100.0 * succ / n,
        success_ci_pct=(100.0 * lo, 100.0 * hi),
        safe_successes=safe,
        safe_success_rate_pct=100.0 * safe / n,
        safe_success_ci_pct=(100.0 * slo, 100.0 * shi),
        outcome_counts=counts,
        mean_time_to_goal_s=t_mean,
        time_to_goal_ci_s=(t_lo, t_hi),
        mean_contact_fraction=c_mean,
        contact_fraction_ci=(c_lo, c_hi),
        mean_contact_events=float(np.mean([r.contact_events for r in batch])),
        mean_min_clearance_um=float(np.mean([r.min_clearance_um for r in batch])),
        mean_effort=float(np.mean([r.mean_effort for r in batch])),
        planner_us_per_step=float(np.mean([r.planner_us_per_step for r in batch])),
        cbf_uncertified_steps=sum(r.cbf_uncertified_steps for r in batch),
        n_seeds=len(set(seeds)),
    )


def evaluate_planners(
    env: CardioNavEnv,
    planners: Iterable[BasePlanner],
    scenarios: dict[str, DistributionShiftConfig],
    targets: Iterable[str] | None = None,
    seeds: Iterable[int] = EVAL_SEEDS,
) -> tuple[list[AggregateMetrics], list[EpisodeResult]]:
    """Run every planner on every scenario x target x seed; returns (summaries, raw episodes)."""
    raw_results: list[EpisodeResult] = []
    summaries: list[AggregateMetrics] = []
    target_list = list(targets) if targets is not None else list(env.digital_env.outlet_nodes)
    seed_list = list(seeds)
    planner_list = list(planners)
    try:
        for scen_name, shift_cfg in scenarios.items():
            for planner in planner_list:
                batch = [
                    run_episode(env, planner, scen_name, tip, seed, shift_cfg)
                    for tip in target_list
                    for seed in seed_list
                ]
                raw_results.extend(batch)
                summaries.append(aggregate(batch))
    finally:
        env._apply_shift(env.default_shift_cfg)
    return summaries, raw_results


def format_summary_table(summaries: Sequence[AggregateMetrics]) -> str:
    """Render summaries as a fixed-width text table with 95% intervals."""
    head = (
        f"{'Scenario':<26} {'Planner':<36} {'Success % [95% CI]':<22} {'Safe % [95% CI]':<22} "
        f"{'Wrong':>5} {'T/O':>4} {'Time s':>7} {'Contact %':>9} {'MinClr um':>9}"
    )
    lines = [head, "-" * len(head)]
    for m in summaries:
        lines.append(
            f"{m.scenario_name:<26} {m.planner_name:<36} "
            f"{m.success_rate_pct:5.1f} [{m.success_ci_pct[0]:4.1f},{m.success_ci_pct[1]:5.1f}]   "
            f"{m.safe_success_rate_pct:5.1f} [{m.safe_success_ci_pct[0]:4.1f},{m.safe_success_ci_pct[1]:5.1f}]   "
            f"{m.outcome_counts['wrong_outlet']:>5} {m.outcome_counts['timeout']:>4} "
            f"{m.mean_time_to_goal_s:7.2f} {100.0 * m.mean_contact_fraction:9.2f} {m.mean_min_clearance_um:9.1f}"
        )
    return "\n".join(lines)
