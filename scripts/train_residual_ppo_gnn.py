"""
Train and evaluate a residual GATv2Conv GNN+PPO policy on TRAIN_SEEDS (Task B2).

Residual policy: u_exec = project_unit_ball(u_graph_guided + alpha * delta_u).
Training uses TRAIN_SEEDS (100..999) only; checkpoint selection uses TUNING_SEEDS (0..9)
only; final evaluation reports on disjoint EVAL_SEEDS (1000..1019).
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import functools
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from cardio_env.benchmark import (
    EVAL_SEEDS,
    TRAIN_SEEDS,
    TUNING_SEEDS,
    evaluate_planners,
    format_summary_table,
    paired_difference_ci,
)
from cardio_env.graph_rl import ResidualGraphEnvWrapper
from cardio_env.gym_env import CardioNavEnv, DistributionShiftConfig
from cardio_env.planners import (
    CBFSafetyFilter,
    GraphGuidedPlanner,
    PassiveDriftPlanner,
    RiskAwareGraphCBFPlanner,
)


def _create_residual_train_env(worker_idx: int, alpha: float, flow_scale: float, base_seed: int) -> gym.Env:
    env = CardioNavEnv(load_trimesh=False)
    return ResidualGraphEnvWrapper(
        env,
        alpha=alpha,
        seeds=TRAIN_SEEDS,
        targets=CardioNavEnv.DISTAL_TARGETS,
        flow_scale=flow_scale,
        randomize_shifts=True,
        worker_seed=base_seed + 173 * (worker_idx + 1),
    )


def _eval_on_tuning_seeds(model: Any, cfg: Any, alpha: float, device: str) -> tuple[float, float]:
    """Evaluate current residual policy deterministically on TUNING_SEEDS (0..9) under Balloon (2%)."""
    import torch

    from cardio_env.graph_rl import VascularGraphBuilder
    from cardio_env.rl import project_unit_ball

    env = CardioNavEnv(load_trimesh=False)
    shift = DistributionShiftConfig(flow_scale=0.02)
    base_planner = GraphGuidedPlanner()
    builder = VascularGraphBuilder(env)

    model.eval()
    succ = 0
    safe_succ = 0
    total = 0
    with torch.no_grad():
        for tip in CardioNavEnv.DISTAL_TARGETS:
            for seed in TUNING_SEEDS:
                obs, info = env.reset(seed=seed, options={"target_tip": tip, "shift_cfg": shift})
                base_planner.reset(env, tip)
                builder.update_for_episode(env, tip)
                term = trunc = False
                while not (term or trunc):
                    u_base = base_planner.act(obs, info)
                    g = builder.build_dict(env, obs, info["sensed"])
                    t_obs = torch.as_tensor(g["obs"], dtype=torch.float32, device=device).unsqueeze(0)
                    t_nx = torch.as_tensor(g["node_x"], dtype=torch.float32, device=device).unsqueeze(0)
                    t_ei = torch.as_tensor(g["edge_index"], dtype=torch.long, device=device).unsqueeze(0)
                    t_ea = torch.as_tensor(g["edge_attr"], dtype=torch.float32, device=device).unsqueeze(0)
                    t_rn = torch.as_tensor(g["robot_node_idx"], dtype=torch.long, device=device).unsqueeze(0)
                    delta = model.act_deterministic(t_obs, t_nx, t_ei, t_ea, t_rn).squeeze(0).cpu().numpy()
                    act = project_unit_ball(u_base + alpha * delta).astype(np.float32)
                    obs, _, term, trunc, info = env.step(act)
                total += 1
                if info["outcome"] == "success":
                    succ += 1
                    if int(info["contact_events"]) == 0:
                        safe_succ += 1
    model.train()
    return 100.0 * succ / total, 100.0 * safe_succ / total


def train_residual_gnn_ppo(
    checkpoint_path: Path,
    total_timesteps: int = 1_536_000,
    alpha: float = 0.5,
    flow_scale: float = 0.02,
    seed: int = 10,
    max_wall_s: float = 1380.0,
) -> dict[str, Any]:
    """Train residual GNN+PPO on TRAIN_SEEDS with TUNING_SEEDS checkpoint selection."""
    import torch
    import torch.nn as nn

    from cardio_env.graph_rl import GNNPPOConfig, build_gnn_actor_critic, save_gnn_ppo_checkpoint

    cfg = GNNPPOConfig(
        total_timesteps=total_timesteps,
        seed=seed,
        learning_rate=2e-4,
        ent_coef=0.002,
        gamma=0.995,
    )
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hw_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    env_fns = [
        functools.partial(
            _create_residual_train_env, worker_idx=i, alpha=alpha, flow_scale=flow_scale, base_seed=cfg.seed
        )
        for i in range(cfg.num_envs)
    ]
    envs = gym.vector.AsyncVectorEnv(env_fns, context="spawn")

    model = build_gnn_actor_critic(cfg, actor_init_std=1e-4).to(device)
    with torch.no_grad():
        model.actor_logstd.fill_(-1.5)  # std ~ 0.22 so residual exploration stays gentle
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-5)

    obs_dict, _ = envs.reset(seed=cfg.seed)
    n_nodes = obs_dict["node_x"].shape[1]
    n_edges = obs_dict["edge_attr"].shape[1]

    batch_size = cfg.num_envs * cfg.num_steps
    num_updates = max(1, cfg.total_timesteps // batch_size)

    obs_buf = torch.zeros((cfg.num_steps, cfg.num_envs, cfg.obs_dim), dtype=torch.float32, device=device)
    nx_buf = torch.zeros((cfg.num_steps, cfg.num_envs, n_nodes, cfg.node_dim), dtype=torch.float32, device=device)
    ei_buf = torch.zeros((cfg.num_steps, cfg.num_envs, 2, n_edges), dtype=torch.long, device=device)
    ea_buf = torch.zeros((cfg.num_steps, cfg.num_envs, n_edges, cfg.edge_dim), dtype=torch.float32, device=device)
    rn_buf = torch.zeros((cfg.num_steps, cfg.num_envs, 1), dtype=torch.long, device=device)

    act_buf = torch.zeros((cfg.num_steps, cfg.num_envs, cfg.act_dim), dtype=torch.float32, device=device)
    logp_buf = torch.zeros((cfg.num_steps, cfg.num_envs), dtype=torch.float32, device=device)
    rew_buf = torch.zeros((cfg.num_steps, cfg.num_envs), dtype=torch.float32, device=device)
    done_buf = torch.zeros((cfg.num_steps, cfg.num_envs), dtype=torch.float32, device=device)
    val_buf = torch.zeros((cfg.num_steps, cfg.num_envs), dtype=torch.float32, device=device)

    def _to_tensors(d: dict[str, np.ndarray]) -> tuple[torch.Tensor, ...]:
        return (
            torch.as_tensor(d["obs"], dtype=torch.float32, device=device),
            torch.as_tensor(d["node_x"], dtype=torch.float32, device=device),
            torch.as_tensor(d["edge_index"], dtype=torch.long, device=device),
            torch.as_tensor(d["edge_attr"], dtype=torch.float32, device=device),
            torch.as_tensor(d["robot_node_idx"], dtype=torch.long, device=device),
        )

    cur_obs, cur_nx, cur_ei, cur_ea, cur_rn = _to_tensors(obs_dict)
    next_done = torch.zeros(cfg.num_envs, dtype=torch.float32, device=device)

    ep_returns = np.zeros(cfg.num_envs, dtype=np.float64)
    recent_returns: list[float] = []
    recent_successes: list[float] = []
    learning_curve: list[dict[str, float]] = []

    best_tune_score = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    eval_every = max(1, num_updates // 5)
    actual_steps = 0

    t_start = time.perf_counter()
    try:
        for update in range(1, num_updates + 1):
            if time.perf_counter() - t_start > max_wall_s:
                print(f"[Res-GNN] Reached wall-time cap ({max_wall_s:.0f}s) at update {update - 1}.", flush=True)
                break

            frac = 1.0 - (update - 1.0) / num_updates
            optimizer.param_groups[0]["lr"] = cfg.learning_rate * frac

            for step in range(cfg.num_steps):
                obs_buf[step] = cur_obs
                nx_buf[step] = cur_nx
                ei_buf[step] = cur_ei
                ea_buf[step] = cur_ea
                rn_buf[step] = cur_rn
                done_buf[step] = next_done

                with torch.no_grad():
                    raw_act, logp, _, val = model.get_action_and_value(cur_obs, cur_nx, cur_ei, cur_ea, cur_rn)
                act_buf[step] = raw_act
                logp_buf[step] = logp
                val_buf[step] = val

                # ResidualGraphEnvWrapper applies project_unit_ball(u_base + alpha * delta_u).
                next_dict, reward_np, term_np, trunc_np, infos = envs.step(raw_act.cpu().numpy().astype(np.float32))
                done_np = np.logical_or(term_np, trunc_np)

                rew_buf[step] = torch.as_tensor(reward_np, dtype=torch.float32, device=device)
                cur_obs, cur_nx, cur_ei, cur_ea, cur_rn = _to_tensors(next_dict)
                next_done = torch.as_tensor(done_np, dtype=torch.float32, device=device)

                ep_returns += reward_np
                if np.any(done_np):
                    outcomes = infos.get("outcome", np.array([""] * cfg.num_envs))
                    for i, is_done in enumerate(done_np):
                        if is_done:
                            recent_returns.append(float(ep_returns[i]))
                            recent_successes.append(1.0 if str(outcomes[i]) == "success" else 0.0)
                            ep_returns[i] = 0.0

            actual_steps = update * batch_size

            with torch.no_grad():
                next_value = model.get_value(cur_obs, cur_nx, cur_ei, cur_ea, cur_rn)
                advantages = torch.zeros_like(rew_buf)
                last_gae = 0.0
                for t in reversed(range(cfg.num_steps)):
                    if t == cfg.num_steps - 1:
                        next_nonterminal = 1.0 - next_done
                        next_vals = next_value
                    else:
                        next_nonterminal = 1.0 - done_buf[t + 1]
                        next_vals = val_buf[t + 1]
                    delta = rew_buf[t] + cfg.gamma * next_vals * next_nonterminal - val_buf[t]
                    last_gae = delta + cfg.gamma * cfg.gae_lambda * next_nonterminal * last_gae
                    advantages[t] = last_gae
                returns = advantages + val_buf

            b_obs = obs_buf.reshape(-1, cfg.obs_dim)
            b_nx = nx_buf.reshape(-1, n_nodes, cfg.node_dim)
            b_ei = ei_buf.reshape(-1, 2, n_edges)
            b_ea = ea_buf.reshape(-1, n_edges, cfg.edge_dim)
            b_rn = rn_buf.reshape(-1, 1)
            b_act = act_buf.reshape(-1, cfg.act_dim)
            b_logp = logp_buf.reshape(-1)
            b_adv = advantages.reshape(-1)
            b_ret = returns.reshape(-1)
            b_val = val_buf.reshape(-1)

            inds = np.arange(batch_size)
            for _ in range(cfg.update_epochs):
                np.random.shuffle(inds)
                for start in range(0, batch_size, cfg.minibatch_size):
                    mb = inds[start : start + cfg.minibatch_size]
                    _, new_logp, entropy, new_val = model.get_action_and_value(
                        b_obs[mb], b_nx[mb], b_ei[mb], b_ea[mb], b_rn[mb], b_act[mb]
                    )
                    ratio = (new_logp - b_logp[mb]).exp()
                    mb_adv = (b_adv[mb] - b_adv[mb].mean()) / (b_adv[mb].std() + 1e-8)

                    pg_loss = torch.max(
                        -mb_adv * ratio,
                        -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef),
                    ).mean()
                    v_clipped = b_val[mb] + torch.clamp(new_val - b_val[mb], -cfg.clip_coef, cfg.clip_coef)
                    v_loss = 0.5 * torch.max((new_val - b_ret[mb]) ** 2, (v_clipped - b_ret[mb]) ** 2).mean()
                    loss = pg_loss - cfg.ent_coef * entropy.mean() + cfg.vf_coef * v_loss

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                    optimizer.step()

            if update == 1 or update % eval_every == 0 or update == num_updates:
                mean_ret = float(np.mean(recent_returns[-100:])) if recent_returns else 0.0
                succ_pct = 100.0 * float(np.mean(recent_successes[-100:])) if recent_successes else 0.0
                tune_succ, tune_safe = _eval_on_tuning_seeds(model, cfg, alpha, str(device))
                tune_score = tune_succ + 0.01 * tune_safe
                if tune_score >= best_tune_score:
                    best_tune_score = tune_score
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                learning_curve.append(
                    {
                        "step": float(actual_steps),
                        "mean_return": mean_ret,
                        "train_success_pct": succ_pct,
                        "tune_success_pct": tune_succ,
                        "tune_safe_pct": tune_safe,
                    }
                )
                print(
                    f"[Res-GNN] upd {update:3d}/{num_updates} | steps={actual_steps:7d} | "
                    f"train_ret={mean_ret:6.2f} | train_succ={succ_pct:5.1f}% | "
                    f"tune_succ={tune_succ:5.1f}% (safe={tune_safe:5.1f}%)",
                    flush=True,
                )
    finally:
        envs.close()

    model.load_state_dict(best_state)
    wall_s = time.perf_counter() - t_start
    metadata = {
        "wall_time_s": round(wall_s, 2),
        "total_timesteps": actual_steps,
        "hardware": hw_name,
        "alpha": alpha,
        "num_train_seeds": len(TRAIN_SEEDS),
        "num_tuning_seeds": len(TUNING_SEEDS),
        "best_tune_score": round(best_tune_score, 2),
        "learning_curve": learning_curve,
    }
    save_gnn_ppo_checkpoint(checkpoint_path, model, cfg, metadata=metadata)
    return metadata


def evaluate_and_write_report(checkpoint_path: Path, report_path: Path) -> None:
    """Evaluate Residual GNN+PPO (raw + CBF) on EVAL_SEEDS under Balloon (2%) and Balloon + shifts."""
    from cardio_env.graph_rl import ResidualGNNPlanner

    env = CardioNavEnv(load_trimesh=False)
    scenarios = {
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
    res_raw = ResidualGNNPlanner(checkpoint_path, name="Residual GNN+PPO")
    res_cbf = CBFSafetyFilter(
        ResidualGNNPlanner(checkpoint_path, name="Residual GNN+PPO"),
        name="Residual GNN+PPO + CBF",
    )
    planners = [
        PassiveDriftPlanner(),
        GraphGuidedPlanner(),
        RiskAwareGraphCBFPlanner(),
        res_raw,
        res_cbf,
    ]
    summaries, raw_results = evaluate_planners(env, planners, scenarios, seeds=EVAL_SEEDS)
    table = format_summary_table(summaries)
    print("\n" + table, flush=True)

    paired_lines: list[str] = []
    for scen_name in scenarios:
        passive_eps = [r for r in raw_results if r.scenario_name == scen_name and r.planner_name == "Passive Drift"]
        gg_eps = [
            r
            for r in raw_results
            if r.scenario_name == scen_name and r.planner_name == "Graph-Guided (Streamline Selection)"
        ]
        for name in ("Residual GNN+PPO", "Residual GNN+PPO + CBF"):
            cand_eps = [r for r in raw_results if r.scenario_name == scen_name and r.planner_name == name]
            dp, lp, hp = paired_difference_ci(cand_eps, passive_eps)
            dg, lg, hg = paired_difference_ci(cand_eps, gg_eps)
            paired_lines.append(
                f"- **{scen_name} | {name}** vs Passive Drift: "
                f"`{100.0 * dp:+.1f} pp [{100.0 * lp:+.1f}, {100.0 * hp:+.1f}]` | "
                f"vs Graph-Guided: `{100.0 * dg:+.1f} pp [{100.0 * lg:+.1f}, {100.0 * hg:+.1f}]`"
            )

    meta = res_raw.metadata
    curve_lines = [
        "| Steps | Train Return (last 100) | Train Success % | Tuning Success % | Tuning Safe % |",
        "|---:|---:|---:|---:|---:|",
    ]
    for pt in meta.get("learning_curve", []):
        curve_lines.append(
            f"| {int(pt['step']):,} | {pt['mean_return']:.2f} | {pt['train_success_pct']:.1f}% | "
            f"{pt['tune_success_pct']:.1f}% | {pt['tune_safe_pct']:.1f}% |"
        )

    md_lines = [
        "# Phase 5 Task B2: Residual GNN+PPO",
        "",
        "## Training Compute & Seed Split",
        f"- **Checkpoint:** `{checkpoint_path.as_posix()}`",
        f"- **Hardware:** {meta.get('hardware', 'unknown')}",
        f"- **Residual scale:** `alpha={meta.get('alpha', 0.5)}` (`project_unit_ball(u_graph_guided + alpha * delta_u)`)",
        f"- **Training seeds:** `TRAIN_SEEDS` (`100..999`, {meta.get('num_train_seeds', 900)} seeds)",
        f"- **Checkpoint selection:** `TUNING_SEEDS` (`0..9`, {meta.get('num_tuning_seeds', 10)} seeds)",
        f"- **Total environment steps:** {meta.get('total_timesteps', 0):,}",
        f"- **Wall time:** {meta.get('wall_time_s', 0.0):.2f} s ({meta.get('wall_time_s', 0.0) / 60.0:.2f} min)",
        "",
        "## Learning Curve",
        *curve_lines,
        "",
        "## Evaluation on Disjoint EVAL_SEEDS (1000..1019, 100 episodes/planner/scenario)",
        "```text",
        table,
        "```",
        "",
        "### Paired Difference vs. Passive Drift & Graph-Guided (Student-t 95% CI, n_eff = 20 seeds)",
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
            f"cbf_uncertified={s.cbf_uncertified_steps}"
        )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nWrote {report_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/evaluate Residual GNN+PPO on TRAIN_SEEDS.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/ppo_residual_gnn_balloon.pt"))
    parser.add_argument("--report", type=Path, default=Path("results/phase5_residual_gnn_ppo.md"))
    parser.add_argument("--steps", type=int, default=1_536_000)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    if not args.eval_only:
        train_residual_gnn_ppo(args.checkpoint, total_timesteps=args.steps, alpha=args.alpha, seed=args.seed)
    evaluate_and_write_report(args.checkpoint, args.report)


if __name__ == "__main__":
    main()
