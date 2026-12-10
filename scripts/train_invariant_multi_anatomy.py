"""
Train residual GNN+PPO on SE(3)-invariant graph observations across multiple anatomies (Task 5).

Policy: u_exec = project_unit_ball(u_graph_guided + alpha * R_local_to_world @ delta_u_local).

Seed / anatomy split (AGENTS.md):
- Training: `TRAIN_SEEDS` (100..999) on the procedural tree + `PATIENT_TRAIN_MODELS` (7 trees).
- Checkpoint selection: `TUNING_SEEDS` (0..9) on the same training anatomies (no held-out tree).
- Final evaluation: `EVAL_SEEDS` (1000..1019) on held-out `PATIENT_EVAL_MODELS` (0066, 0076),
  every distal outlet, Balloon (2%) and Balloon + shifts.

Writes `checkpoints/ppo_inv_multi_residual_gnn.pt` and `results/phase7_invariant_multi_anatomy_ppo.md`.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import concurrent.futures
import dataclasses
import functools
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from cardio_env.benchmark import (
    EVAL_SEEDS,
    PATIENT_EVAL_MODELS,
    PATIENT_TRAIN_MODELS,
    TRAIN_SEEDS,
    TUNING_SEEDS,
    EpisodeResult,
    aggregate,
    format_summary_table,
    paired_difference_ci,
    run_episode,
)
from cardio_env.gym_env import CardioNavEnv, DistributionShiftConfig

TRAIN_ANATOMIES: tuple[str, ...] = ("procedural",) + tuple(PATIENT_TRAIN_MODELS)
COHORT_DIR = Path("exported_assets/vmr_cohort")
OLD_RESIDUAL_CKPT = Path("checkpoints/ppo_residual_gnn_balloon.pt")
BALLOON = DistributionShiftConfig(flow_scale=0.02)
EVAL_SCENARIOS = {
    "Balloon (2%)": BALLOON,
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
GG = "Graph-Guided (Streamline Selection)"
NEW = "Inv. Multi-Anatomy Residual GNN+PPO"


def _make_train_env(worker_idx: int, alpha: float, base_seed: int) -> gym.Env:
    from cardio_env.graph_rl import MultiAnatomyCardioEnv

    return MultiAnatomyCardioEnv(
        anatomies=TRAIN_ANATOMIES,
        seeds=TRAIN_SEEDS,
        flow_scale=0.02,
        randomize_shifts=True,
        frame_invariant=True,
        residual_base="graph_guided",
        alpha=alpha,
        worker_seed=base_seed + 173 * (worker_idx + 1),
    )


def _tuning_episodes() -> list[tuple[str, str, int]]:
    """(anatomy, target, seed) per training anatomy and tuning seed; targets cycle through outlets."""
    from cardio_env.graph_rl import MultiAnatomyCardioEnv

    probe = MultiAnatomyCardioEnv(anatomies=TRAIN_ANATOMIES, seeds=TUNING_SEEDS, frame_invariant=True)
    out = []
    for anat in TRAIN_ANATOMIES:
        pool = probe.target_pool(anat)
        out.extend((anat, pool[i % len(pool)], seed) for i, seed in enumerate(TUNING_SEEDS))
    return out


def _run_tuning_chunk(ckpt: str | None, chunk: list[tuple[str, str, int]]) -> list[tuple[bool, bool]]:
    """Run deterministic Balloon (2%) episodes; ckpt=None evaluates plain Graph-Guided."""
    import torch

    from cardio_env.graph_rl import MultiAnatomyCardioEnv, ResidualGNNPlanner
    from cardio_env.planners import GraphGuidedPlanner

    torch.set_num_threads(1)
    anats = tuple(sorted({a for a, _, _ in chunk}))
    multi = MultiAnatomyCardioEnv(anatomies=anats, seeds=TUNING_SEEDS, frame_invariant=True)
    planner = GraphGuidedPlanner() if ckpt is None else ResidualGNNPlanner(ckpt, name=NEW, device="cpu")
    res = []
    for anat, tip, seed in chunk:
        r = run_episode(multi.anatomy_env(anat), planner, "Balloon (2%)", tip, seed, BALLOON)
        res.append((bool(r.success), bool(r.safe_success)))
    return res


def _tuning_eval(pool: concurrent.futures.Executor, ckpt: str | None, n_chunks: int) -> tuple[float, float]:
    eps = _tuning_episodes()
    chunks = [eps[i::n_chunks] for i in range(n_chunks)]
    flags = [f for part in pool.map(functools.partial(_run_tuning_chunk, ckpt), chunks) for f in part]
    return 100.0 * np.mean([s for s, _ in flags]), 100.0 * np.mean([s for _, s in flags])


def train(
    checkpoint_path: Path,
    total_timesteps: int,
    alpha: float,
    seed: int,
    max_wall_s: float,
    n_curve_points: int,
    tune_workers: int,
) -> dict[str, Any]:
    import torch
    import torch.nn as nn

    from cardio_env.graph_rl import (
        INV_EDGE_DIM,
        INV_NODE_DIM,
        INV_OBS_DIM,
        GNNPPOConfig,
        build_gnn_actor_critic,
        save_gnn_ppo_checkpoint,
    )

    cfg = GNNPPOConfig(
        obs_dim=INV_OBS_DIM,
        node_dim=INV_NODE_DIM,
        edge_dim=INV_EDGE_DIM,
        frame_invariant=True,
        total_timesteps=total_timesteps,
        seed=seed,
        learning_rate=2e-4,
        ent_coef=0.002,
        gamma=0.995,
    )
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(2)
    device = torch.device("cpu")
    ckpt_meta = {"alpha": alpha, "frame_invariant": True, "base_planner": "graph_guided"}

    envs = gym.vector.AsyncVectorEnv(
        [functools.partial(_make_train_env, i, alpha, cfg.seed) for i in range(cfg.num_envs)],
        context="spawn",
    )
    tune_pool = concurrent.futures.ProcessPoolExecutor(max_workers=tune_workers)
    tmp_dir = Path(tempfile.mkdtemp(prefix="inv_multi_ckpt_"))

    model = build_gnn_actor_critic(cfg, actor_init_std=1e-4).to(device)
    with torch.no_grad():
        model.actor_logstd.fill_(-1.5)  # std ~ 0.22: gentle residual exploration
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-5)

    t_gg = time.perf_counter()
    gg_tune_succ, gg_tune_safe = _tuning_eval(tune_pool, None, tune_workers)
    print(f"[tune] Graph-Guided baseline: {gg_tune_succ:.1f}% (safe {gg_tune_safe:.1f}%)", flush=True)
    gg_tune_wall = time.perf_counter() - t_gg

    obs_dict, _ = envs.reset(seed=cfg.seed)
    n_nodes = obs_dict["node_x"].shape[1]
    n_edges = obs_dict["edge_attr"].shape[1]
    batch_size = cfg.num_envs * cfg.num_steps
    num_updates = max(1, cfg.total_timesteps // batch_size)
    eval_every = max(1, num_updates // n_curve_points)

    def z(*shape: int, dtype: Any = torch.float32) -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype, device=device)

    S, E = cfg.num_steps, cfg.num_envs
    obs_buf, nx_buf = z(S, E, cfg.obs_dim), z(S, E, n_nodes, cfg.node_dim)
    ei_buf, ea_buf = z(S, E, 2, n_edges, dtype=torch.long), z(S, E, n_edges, cfg.edge_dim)
    rn_buf, act_buf = z(S, E, 1, dtype=torch.long), z(S, E, cfg.act_dim)
    logp_buf, rew_buf, done_buf, val_buf = z(S, E), z(S, E), z(S, E), z(S, E)

    def to_t(d: dict[str, np.ndarray]) -> tuple[torch.Tensor, ...]:
        return (
            torch.as_tensor(d["obs"], dtype=torch.float32),
            torch.as_tensor(d["node_x"], dtype=torch.float32),
            torch.as_tensor(d["edge_index"], dtype=torch.long),
            torch.as_tensor(d["edge_attr"], dtype=torch.float32),
            torch.as_tensor(d["robot_node_idx"], dtype=torch.long),
        )

    cur = to_t(obs_dict)
    next_done = z(E)
    ep_returns = np.zeros(E)
    recent_returns: list[float] = []
    recent_successes: list[float] = []
    curve: list[dict[str, float]] = []
    best_score, best_update = -1.0, 0
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    tune_wall = 0.0
    actual_steps = 0

    t_start = time.perf_counter()
    try:
        for update in range(1, num_updates + 1):
            if time.perf_counter() - t_start > max_wall_s:
                print(f"[train] wall-time cap {max_wall_s:.0f}s reached after update {update - 1}", flush=True)
                break
            optimizer.param_groups[0]["lr"] = cfg.learning_rate * (1.0 - (update - 1.0) / num_updates)

            for step in range(S):
                obs_buf[step], nx_buf[step], ei_buf[step], ea_buf[step], rn_buf[step] = cur
                done_buf[step] = next_done
                with torch.no_grad():
                    a, lp, _, v = model.get_action_and_value(*cur)
                act_buf[step], logp_buf[step], val_buf[step] = a, lp, v
                nd, r, term, trunc, infos = envs.step(a.numpy().astype(np.float32))
                done = np.logical_or(term, trunc)
                rew_buf[step] = torch.as_tensor(r, dtype=torch.float32)
                cur = to_t(nd)
                next_done = torch.as_tensor(done, dtype=torch.float32)
                ep_returns += r
                if np.any(done):
                    outcomes = infos.get("outcome", np.array([""] * E))
                    for i in np.flatnonzero(done):
                        recent_returns.append(float(ep_returns[i]))
                        recent_successes.append(1.0 if str(outcomes[i]) == "success" else 0.0)
                        ep_returns[i] = 0.0
            actual_steps = update * batch_size

            with torch.no_grad():
                next_value = model.get_value(*cur)
                adv = torch.zeros_like(rew_buf)
                last = 0.0
                for t in reversed(range(S)):
                    nonterm = 1.0 - (next_done if t == S - 1 else done_buf[t + 1])
                    nv = next_value if t == S - 1 else val_buf[t + 1]
                    delta = rew_buf[t] + cfg.gamma * nv * nonterm - val_buf[t]
                    last = delta + cfg.gamma * cfg.gae_lambda * nonterm * last
                    adv[t] = last
                ret = adv + val_buf

            b = (
                obs_buf.reshape(-1, cfg.obs_dim),
                nx_buf.reshape(-1, n_nodes, cfg.node_dim),
                ei_buf.reshape(-1, 2, n_edges),
                ea_buf.reshape(-1, n_edges, cfg.edge_dim),
                rn_buf.reshape(-1, 1),
            )
            b_act, b_logp = act_buf.reshape(-1, cfg.act_dim), logp_buf.reshape(-1)
            b_adv, b_ret, b_val = adv.reshape(-1), ret.reshape(-1), val_buf.reshape(-1)
            inds = np.arange(batch_size)
            for _ in range(cfg.update_epochs):
                np.random.shuffle(inds)
                for start in range(0, batch_size, cfg.minibatch_size):
                    mb = inds[start : start + cfg.minibatch_size]
                    _, new_lp, ent, new_v = model.get_action_and_value(*(x[mb] for x in b), b_act[mb])
                    ratio = (new_lp - b_logp[mb]).exp()
                    mb_adv = (b_adv[mb] - b_adv[mb].mean()) / (b_adv[mb].std() + 1e-8)
                    pg = torch.max(
                        -mb_adv * ratio, -mb_adv * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef)
                    ).mean()
                    v_clip = b_val[mb] + torch.clamp(new_v - b_val[mb], -cfg.clip_coef, cfg.clip_coef)
                    v_loss = 0.5 * torch.max((new_v - b_ret[mb]) ** 2, (v_clip - b_ret[mb]) ** 2).mean()
                    loss = pg - cfg.ent_coef * ent.mean() + cfg.vf_coef * v_loss
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                    optimizer.step()

            if update == 1 or update % eval_every == 0 or update == num_updates:
                t_tune = time.perf_counter()
                tmp_ckpt = tmp_dir / f"upd{update}.pt"
                save_gnn_ppo_checkpoint(tmp_ckpt, model, cfg, metadata=ckpt_meta)
                tune_succ, tune_safe = _tuning_eval(tune_pool, str(tmp_ckpt), tune_workers)
                tune_wall += time.perf_counter() - t_tune
                score = tune_succ + 0.01 * tune_safe
                if score >= best_score:
                    best_score, best_update = score, update
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                pt = {
                    "update": float(update),
                    "step": float(actual_steps),
                    "wall_s": time.perf_counter() - t_start,
                    "mean_return": float(np.mean(recent_returns[-100:])) if recent_returns else 0.0,
                    "train_success_pct": 100.0 * float(np.mean(recent_successes[-100:])) if recent_successes else 0.0,
                    "tune_success_pct": tune_succ,
                    "tune_safe_pct": tune_safe,
                }
                curve.append(pt)
                print(
                    f"[train] upd {update}/{num_updates} steps={actual_steps} wall={pt['wall_s']:.0f}s "
                    f"ret={pt['mean_return']:.2f} train_succ={pt['train_success_pct']:.1f}% "
                    f"tune_succ={tune_succ:.1f}% safe={tune_safe:.1f}%",
                    flush=True,
                )
    finally:
        envs.close()
        tune_pool.shutdown()

    model.load_state_dict(best_state)
    wall_s = time.perf_counter() - t_start
    metadata = {
        **ckpt_meta,
        "train_anatomies": list(TRAIN_ANATOMIES),
        "wall_time_s": round(wall_s, 1),
        "tuning_eval_wall_s": round(tune_wall, 1),
        "gg_tuning_wall_s": round(gg_tune_wall, 1),
        "total_timesteps": actual_steps,
        "planned_timesteps": total_timesteps,
        "hardware": f"CPU ({os.cpu_count()} logical cores; {cfg.num_envs} env workers, {tune_workers} tuning workers)",
        "num_train_seeds": len(TRAIN_SEEDS),
        "num_tuning_seeds": len(TUNING_SEEDS),
        "num_tuning_episodes": len(_tuning_episodes()),
        "best_update": best_update,
        "gg_tune_success_pct": gg_tune_succ,
        "gg_tune_safe_pct": gg_tune_safe,
        "learning_curve": curve,
    }
    save_gnn_ppo_checkpoint(checkpoint_path, model, cfg, metadata=metadata)
    print(f"[train] saved {checkpoint_path} (best update {best_update})", flush=True)
    return metadata


def _eval_tree(model_id: str, ckpt: str) -> tuple[str, list[EpisodeResult], float]:
    import torch

    from cardio_env.benchmark import evaluate_planners
    from cardio_env.graph_rl import ResidualGNNPlanner
    from cardio_env.planners import CBFSafetyFilter, GraphGuidedPlanner, PassiveDriftPlanner

    torch.set_num_threads(1)
    env = CardioNavEnv(anatomy="patient_vmr", topology_path=COHORT_DIR / f"{model_id}.json", load_trimesh=False)
    planners = [
        PassiveDriftPlanner(),
        GraphGuidedPlanner(),
        ResidualGNNPlanner(OLD_RESIDUAL_CKPT, name="Residual GNN+PPO (procedural, zero-shot)", device="cpu"),
        ResidualGNNPlanner(ckpt, name=NEW, device="cpu"),
        CBFSafetyFilter(ResidualGNNPlanner(ckpt, name=NEW, device="cpu"), name=f"{NEW} + CBF"),
    ]
    t0 = time.perf_counter()
    _, raw = evaluate_planners(
        env, planners, EVAL_SCENARIOS, targets=tuple(env.digital_env.outlet_nodes), seeds=EVAL_SEEDS
    )
    return model_id, raw, time.perf_counter() - t0


def evaluate_and_report(ckpt: Path, report_path: Path) -> None:
    from cardio_env.graph_rl import load_gnn_ppo_checkpoint

    _, cfg, meta = load_gnn_ppo_checkpoint(ckpt)
    t0 = time.perf_counter()
    per_tree: dict[str, tuple[list[EpisodeResult], float]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(PATIENT_EVAL_MODELS)) as pool:
        for mid, raw, wall in pool.map(_eval_tree, PATIENT_EVAL_MODELS, [str(ckpt)] * len(PATIENT_EVAL_MODELS)):
            per_tree[mid] = (raw, wall)
            print(f"[eval] {mid}: {len(raw)} episodes in {wall:.0f}s", flush=True)
    eval_wall = time.perf_counter() - t0

    # Outlet names repeat across trees; tag them so pooled (seed, target) pairing stays unique.
    pooled = [
        dataclasses.replace(r, target_tip=f"{mid}/{r.target_tip}") for mid, (raw, _) in per_tree.items() for r in raw
    ]
    names = list(dict.fromkeys(r.planner_name for r in pooled))

    def cell(eps: list[EpisodeResult], scen: str, name: str) -> list[EpisodeResult]:
        return [r for r in eps if r.scenario_name == scen and r.planner_name == name]

    pooled_summ = [aggregate(cell(pooled, s, n)) for s in EVAL_SCENARIOS for n in names]
    paired = []
    for s in EVAL_SCENARIOS:
        for n in names[1:]:
            dp = paired_difference_ci(cell(pooled, s, n), cell(pooled, s, "Passive Drift"))
            line = f"- **{s} | {n}** vs Passive Drift: `{100 * dp[0]:+.1f} pp [{100 * dp[1]:+.1f}, {100 * dp[2]:+.1f}]`"
            if n != GG:
                dg = paired_difference_ci(cell(pooled, s, n), cell(pooled, s, GG))
                line += f" | vs Graph-Guided: `{100 * dg[0]:+.1f} pp [{100 * dg[1]:+.1f}, {100 * dg[2]:+.1f}]`"
            paired.append(line)

    tree_rows = []
    for mid, (raw, wall) in per_tree.items():
        for s in EVAL_SCENARIOS:
            cells = []
            for n in names:
                m = aggregate(cell(raw, s, n))
                cells.append(f"{m.success_rate_pct:.1f}% [{m.success_ci_pct[0]:.1f}, {m.success_ci_pct[1]:.1f}]")
            tree_rows.append(f"| `{mid}` | {s} | " + " | ".join(cells) + f" | {wall:.0f}s |")

    curve = meta.get("learning_curve", [])
    curve_rows = [
        f"| {int(p['update'])} | {int(p['step']):,} | {p['wall_s'] / 60:.1f} | {p['mean_return']:.2f} | "
        f"{p['train_success_pct']:.1f}% | {p['tune_success_pct']:.1f}% | {p['tune_safe_pct']:.1f}% |"
        for p in curve
    ]
    outcome_lines = []
    for m in pooled_summ:
        oc = m.outcome_counts
        outcome_lines.append(
            f"- **{m.scenario_name} | {m.planner_name}**: success={oc['success']}, wrong_outlet={oc['wrong_outlet']}, "
            f"exited_inlet={oc['exited_inlet']}, timeout={oc['timeout']}, "
            f"contact_frac={100 * m.mean_contact_fraction:.2f}%, cbf_uncertified={m.cbf_uncertified_steps}"
        )

    n_tune = meta.get("num_tuning_episodes", 0)
    lines = [
        "# Phase 7 Task 5: SE(3)-Invariant Multi-Anatomy Residual GNN+PPO",
        "",
        "## Setup and Compute",
        f"- **Checkpoint:** `{ckpt.as_posix()}` (best tuning update {meta.get('best_update')})",
        "- **Policy:** `project_unit_ball(u_graph_guided + alpha * R_local_to_world @ delta_u_local)`, "
        f"`alpha={meta.get('alpha')}`, SE(3)-invariant local-frame graph observations "
        f"(obs {cfg.obs_dim}-D, node {cfg.node_dim}-D, edge {cfg.edge_dim}-D, padded to 16 nodes / 32 edges)",
        f"- **Training anatomies:** {', '.join(f'`{a}`' for a in meta.get('train_anatomies', []))}",
        f"- **Training seeds:** `TRAIN_SEEDS` ({meta.get('num_train_seeds')} seeds), Balloon (2%) with 50% "
        "randomised flow / heart-rate / viscosity / actuation / sensing shifts",
        f"- **Checkpoint selection:** `TUNING_SEEDS` ({meta.get('num_tuning_seeds')} seeds) x training anatomies, "
        f"{n_tune} deterministic Balloon (2%) episodes per evaluation (one outlet per seed, cycling)",
        f"- **Held-out evaluation:** `EVAL_SEEDS` (20 seeds) on `PATIENT_EVAL_MODELS` "
        f"({', '.join(f'`{m}`' for m in PATIENT_EVAL_MODELS)}), every distal outlet; no tuning on these trees",
        f"- **Environment steps:** {meta.get('total_timesteps', 0):,} of {meta.get('planned_timesteps', 0):,} planned",
        f"- **Training wall time:** {meta.get('wall_time_s', 0) / 60:.1f} min, of which tuning evaluation "
        f"{meta.get('tuning_eval_wall_s', 0) / 60:.1f} min; hardware: {meta.get('hardware')}",
        f"- **Held-out evaluation wall time:** {eval_wall / 60:.1f} min",
        "",
        "## Learning Curve (training anatomies; tuning success on TUNING_SEEDS)",
        f"Graph-Guided on the same {n_tune} tuning episodes: {meta.get('gg_tune_success_pct', 0):.1f}% "
        f"success ({meta.get('gg_tune_safe_pct', 0):.1f}% contact-free).",
        "",
        "| Update | Env steps | Wall min | Train return (last 100) | Train success | Tuning success | Tuning safe |",
        "|---:|---:|---:|---:|---:|---:|---:|",
        *curve_rows,
        "",
        "## Held-Out Patients, Pooled (Wilson 95% CIs at n_eff = 20 seeds, seeds clustered across trees)",
        "```text",
        format_summary_table(pooled_summ),
        "```",
        "",
        "### Paired Differences (Student-t 95% CI over 20 seeds)",
        *paired,
        "",
        "## Per Held-Out Tree (Success % [Wilson 95% CI, n_eff = 20 seeds])",
        "| Model | Scenario | " + " | ".join(names) + " | Worker Time |",
        "|---|---|" + "---|" * len(names) + "---:|",
        *tree_rows,
        "",
        "### Outcome Breakdown (pooled)",
        *outcome_lines,
        "",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {report_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", type=Path, default=Path("checkpoints/ppo_inv_multi_residual_gnn.pt"))
    ap.add_argument("--report", type=Path, default=Path("results/phase7_invariant_multi_anatomy_ppo.md"))
    ap.add_argument("--timesteps", type=int, default=1_536_000)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--max-wall-s", type=float, default=3.0 * 3600)
    ap.add_argument("--curve-points", type=int, default=8)
    ap.add_argument("--tune-workers", type=int, default=6)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    if not args.eval_only:
        meta = train(
            args.checkpoint, args.timesteps, args.alpha, args.seed, args.max_wall_s, args.curve_points, args.tune_workers
        )
        print(json.dumps({k: v for k, v in meta.items() if k != "learning_curve"}, indent=2), flush=True)
    evaluate_and_report(args.checkpoint, args.report)


if __name__ == "__main__":
    main()
