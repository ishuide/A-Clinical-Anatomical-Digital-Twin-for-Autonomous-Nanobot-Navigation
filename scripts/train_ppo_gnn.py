"""
Train and evaluate a topology-aware PyTorch Geometric GNN + PPO policy (Stage 3C).

Uses VascularGraphObsWrapper (10-node / 9-edge vascular graph) in AsyncVectorEnv(8)
workers without importing torch in subprocesses. Trains on TUNING_SEEDS (0..9) and
evaluates on disjoint EVAL_SEEDS (1000..1019) via evaluate_planners.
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
    TUNING_SEEDS,
    evaluate_planners,
    format_summary_table,
    paired_difference_ci,
)
from cardio_env.graph_rl import VascularGraphObsWrapper
from cardio_env.gym_env import CardioNavEnv, DistributionShiftConfig
from cardio_env.planners import CBFSafetyFilter, GraphGuidedPlanner, PassiveDriftPlanner


class _GraphTuningWrapper(gym.Wrapper):
    """Samples (seed, target_tip) strictly from TUNING_SEEDS on every reset."""

    def __init__(
        self,
        env: VascularGraphObsWrapper,
        seeds: tuple[int, ...],
        targets: tuple[str, ...],
        flow_scale: float,
        worker_seed: int,
    ) -> None:
        super().__init__(env)
        self._seeds = seeds
        self._targets = targets
        self._shift_cfg = DistributionShiftConfig(flow_scale=flow_scale)
        self._rng = np.random.default_rng(worker_seed)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        chosen_seed = int(self._seeds[int(self._rng.integers(0, len(self._seeds)))]) if seed is None else seed
        opts = dict(options or {})
        if "target_tip" not in opts:
            opts["target_tip"] = str(self._targets[int(self._rng.integers(0, len(self._targets)))])
        if "shift_cfg" not in opts:
            opts["shift_cfg"] = self._shift_cfg
        return self.env.reset(seed=chosen_seed, options=opts)


def _create_graph_tuning_env(worker_idx: int, flow_scale: float, base_seed: int) -> gym.Env:
    base = CardioNavEnv(load_trimesh=False)
    wrapped = VascularGraphObsWrapper(base)
    return _GraphTuningWrapper(
        wrapped,
        seeds=TUNING_SEEDS,
        targets=CardioNavEnv.DISTAL_TARGETS,
        flow_scale=flow_scale,
        worker_seed=base_seed + 151 * (worker_idx + 1),
    )


def _project_unit_ball_batch(actions: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(actions, axis=-1, keepdims=True)
    return actions / np.maximum(1.0, norms)


def train_gnn_ppo(
    checkpoint_path: Path,
    total_timesteps: int = 409_600,
    flow_scale: float = 0.02,
    seed: int = 2,
) -> dict[str, Any]:
    """Train topology-aware GNN + PPO on TUNING_SEEDS."""
    import torch
    import torch.nn as nn

    from cardio_env.graph_rl import GNNPPOConfig, build_gnn_actor_critic, save_gnn_ppo_checkpoint

    cfg = GNNPPOConfig(total_timesteps=total_timesteps, seed=seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hw_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    env_fns = [
        functools.partial(_create_graph_tuning_env, worker_idx=i, flow_scale=flow_scale, base_seed=cfg.seed)
        for i in range(cfg.num_envs)
    ]
    envs = gym.vector.AsyncVectorEnv(env_fns, context="spawn")

    model = build_gnn_actor_critic(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-5)

    obs_dict, _ = envs.reset(seed=cfg.seed)
    n_nodes = obs_dict["node_x"].shape[1]
    n_edges = obs_dict["edge_attr"].shape[1]

    batch_size = cfg.num_envs * cfg.num_steps
    num_updates = max(1, cfg.total_timesteps // batch_size)
    actual_steps = num_updates * batch_size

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

    t_start = time.perf_counter()
    try:
        for update in range(1, num_updates + 1):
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

                exec_act = _project_unit_ball_batch(raw_act.cpu().numpy()).astype(np.float32)
                next_dict, reward_np, term_np, trunc_np, infos = envs.step(exec_act)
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

            if update == 1 or update % max(1, num_updates // 10) == 0 or update == num_updates:
                step_count = update * batch_size
                mean_ret = float(np.mean(recent_returns[-50:])) if recent_returns else 0.0
                succ_pct = 100.0 * float(np.mean(recent_successes[-50:])) if recent_successes else 0.0
                learning_curve.append(
                    {"step": float(step_count), "mean_return": mean_ret, "train_success_pct": succ_pct}
                )
                print(
                    f"[PPO-GNN] update {update:3d}/{num_updates} | steps={step_count:7d} | "
                    f"mean_ret={mean_ret:6.2f} | train_succ={succ_pct:5.1f}%",
                    flush=True,
                )
    finally:
        envs.close()

    wall_s = time.perf_counter() - t_start
    metadata = {
        "wall_time_s": round(wall_s, 2),
        "total_timesteps": actual_steps,
        "hardware": hw_name,
        "num_tuning_seeds": len(TUNING_SEEDS),
        "tuning_seeds": list(TUNING_SEEDS),
        "flow_scale": flow_scale,
        "learning_curve": learning_curve,
    }
    save_gnn_ppo_checkpoint(checkpoint_path, model, cfg, metadata=metadata)
    return metadata


def evaluate_and_write_report(checkpoint_path: Path, report_path: Path, flow_scale: float = 0.02) -> None:
    """Evaluate GNN-PPO (raw + CBF) against baselines on EVAL_SEEDS."""
    from cardio_env.graph_rl import GNNPPOPlanner

    env = CardioNavEnv(load_trimesh=False)
    scenarios = {"Balloon (2%)": DistributionShiftConfig(flow_scale=flow_scale)}
    gnn_raw = GNNPPOPlanner(checkpoint_path, name="PPO (GNN)")
    gnn_cbf = CBFSafetyFilter(GNNPPOPlanner(checkpoint_path, name="PPO (GNN)"), name="PPO (GNN) + CBF")
    planners = [
        PassiveDriftPlanner(),
        GraphGuidedPlanner(),
        gnn_raw,
        gnn_cbf,
    ]
    summaries, raw_results = evaluate_planners(env, planners, scenarios, seeds=EVAL_SEEDS)
    table = format_summary_table(summaries)
    print("\n" + table, flush=True)

    passive_eps = [r for r in raw_results if r.planner_name == "Passive Drift"]
    paired_lines: list[str] = []
    for name in ("Graph-Guided (Streamline Selection)", "PPO (GNN)", "PPO (GNN) + CBF"):
        cand_eps = [r for r in raw_results if r.planner_name == name]
        d_succ, lo_s, hi_s = paired_difference_ci(cand_eps, passive_eps)
        paired_lines.append(
            f"- **{name}** vs Passive Drift: "
            f"`Delta success = {100.0 * d_succ:+.1f} pp [{100.0 * lo_s:+.1f}, {100.0 * hi_s:+.1f}]`"
        )

    meta = gnn_raw.metadata
    curve_lines = [
        "| Steps | Mean Return (last 50) | Train Success % (last 50) |",
        "|---:|---:|---:|",
    ]
    for pt in meta.get("learning_curve", []):
        curve_lines.append(
            f"| {int(pt['step']):,} | {pt['mean_return']:.2f} | {pt['train_success_pct']:.1f}% |"
        )

    md_lines = [
        "# Phase 5 Stage 3C: Topology-Aware GNN + PPO",
        "",
        "## Training Compute & Setup",
        f"- **Checkpoint:** `{checkpoint_path.as_posix()}`",
        f"- **Hardware:** {meta.get('hardware', 'unknown')}",
        "- **Architecture:** 2-layer `GATv2Conv` (64-D, 2 heads, 4-D edge attr) + 16-D sensed obs -> MLP actor-critic",
        "- **Vectorization:** `AsyncVectorEnv(8)` (`OPENBLAS_NUM_THREADS=1`, PyTorch in main process only)",
        f"- **Training seeds:** `TUNING_SEEDS` (`0..9`, {meta.get('num_tuning_seeds', 10)} seeds, strictly disjoint from `EVAL_SEEDS`)",
        f"- **Total environment steps:** {meta.get('total_timesteps', 0):,}",
        f"- **Wall time:** {meta.get('wall_time_s', 0.0):.2f} s ({meta.get('wall_time_s', 0.0) / 60.0:.2f} min)",
        "",
        "## Learning Curve (TUNING_SEEDS)",
        *curve_lines,
        "",
        "## Evaluation on Disjoint EVAL_SEEDS (1000..1019, 100 episodes/planner)",
        "```text",
        table,
        "```",
        "",
        "### Paired Difference vs. Passive Drift (Student-t 95% CI, n_eff = 20 seeds)",
        *paired_lines,
        "",
        "### Outcome Breakdown",
    ]
    for s in summaries:
        oc = s.outcome_counts
        md_lines.append(
            f"- **{s.planner_name}**: success={oc['success']}, wrong_outlet={oc['wrong_outlet']}, "
            f"exited_inlet={oc['exited_inlet']}, timeout={oc['timeout']}, "
            f"contact_frac={100.0 * s.mean_contact_fraction:.2f}%, "
            f"cbf_uncertified={s.cbf_uncertified_steps}"
        )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nWrote {report_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/evaluate GNN-PPO on CardioNav-v0.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/ppo_gnn_balloon.pt"))
    parser.add_argument("--report", type=Path, default=Path("results/phase5_ppo_gnn.md"))
    parser.add_argument("--steps", type=int, default=409_600)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    if not args.eval_only:
        train_gnn_ppo(args.checkpoint, total_timesteps=args.steps, seed=args.seed)
    evaluate_and_write_report(args.checkpoint, args.report)


if __name__ == "__main__":
    main()
