"""
Train and evaluate a BC-warmstarted standalone GATv2Conv GNN+PPO policy (Task B3).

1. Collect GraphGuidedPlanner rollouts on TRAIN_SEEDS (100..999), validate BC MSE on TUNING_SEEDS (0..9).
2. Supervised BC pre-training of the GNN actor.
3. Critic warmup (frozen actor) so early value updates do not destroy the BC policy.
4. PPO fine-tuning on TRAIN_SEEDS with TUNING_SEEDS checkpoint selection.
5. Evaluate raw + CBF on EVAL_SEEDS (1000..1019) and write a unified Phase 5 comparison table.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import functools
import re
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
from cardio_env.graph_rl import VascularGraphObsWrapper, collect_bc_rollouts
from cardio_env.gym_env import CardioNavEnv, DistributionShiftConfig
from cardio_env.planners import (
    CBFSafetyFilter,
    GraphGuidedPlanner,
    PassiveDriftPlanner,
    RiskAwareGraphCBFPlanner,
)


class _TrainSeedGraphWrapper(gym.Wrapper):
    """Samples (seed, target_tip) from TRAIN_SEEDS with optional shift randomization."""

    def __init__(
        self,
        env: VascularGraphObsWrapper,
        seeds: tuple[int, ...],
        targets: tuple[str, ...],
        flow_scale: float,
        randomize_shifts: bool,
        worker_seed: int,
    ) -> None:
        super().__init__(env)
        self._seeds = seeds
        self._targets = targets
        self._flow_scale = flow_scale
        self._randomize_shifts = randomize_shifts
        self._rng = np.random.default_rng(worker_seed)

    def _sample_shift(self) -> DistributionShiftConfig:
        if not self._randomize_shifts or self._rng.random() < 0.5:
            return DistributionShiftConfig(flow_scale=self._flow_scale)
        r = self._rng
        return DistributionShiftConfig(
            flow_scale=float(r.uniform(0.015, 0.030)),
            heart_rate_hz=float(r.uniform(1.0, 2.0)),
            pulsatility=float(r.uniform(0.50, 0.95)),
            viscosity_scale=float(r.uniform(0.90, 1.30)),
            actuation_scale=float(r.uniform(0.65, 1.05)),
            position_noise_std_m=float(r.uniform(0.0, 1.2e-4)),
            flow_sense_noise_frac=float(r.uniform(0.0, 0.12)),
        )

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
            opts["shift_cfg"] = self._sample_shift()
        return self.env.reset(seed=chosen_seed, options=opts)


def _create_bc_ppo_env(worker_idx: int, flow_scale: float, base_seed: int) -> gym.Env:
    base = CardioNavEnv(load_trimesh=False)
    wrapped = VascularGraphObsWrapper(base)
    return _TrainSeedGraphWrapper(
        wrapped,
        seeds=TRAIN_SEEDS,
        targets=CardioNavEnv.DISTAL_TARGETS,
        flow_scale=flow_scale,
        randomize_shifts=True,
        worker_seed=base_seed + 193 * (worker_idx + 1),
    )


def _project_unit_ball_batch(actions: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(actions, axis=-1, keepdims=True)
    return actions / np.maximum(1.0, norms)


def _eval_gnn_on_tuning(model: Any, device: str) -> tuple[float, float]:
    import torch

    from cardio_env.graph_rl import VascularGraphBuilder
    from cardio_env.rl import project_unit_ball

    env = CardioNavEnv(load_trimesh=False)
    shift = DistributionShiftConfig(flow_scale=0.02)
    builder = VascularGraphBuilder(env)
    model.eval()
    succ = safe_succ = total = 0
    with torch.no_grad():
        for tip in CardioNavEnv.DISTAL_TARGETS:
            for seed in TUNING_SEEDS:
                obs, info = env.reset(seed=seed, options={"target_tip": tip, "shift_cfg": shift})
                builder.update_for_episode(env, tip)
                term = trunc = False
                while not (term or trunc):
                    g = builder.build_dict(env, obs, info["sensed"])
                    t_obs = torch.as_tensor(g["obs"], dtype=torch.float32, device=device).unsqueeze(0)
                    t_nx = torch.as_tensor(g["node_x"], dtype=torch.float32, device=device).unsqueeze(0)
                    t_ei = torch.as_tensor(g["edge_index"], dtype=torch.long, device=device).unsqueeze(0)
                    t_ea = torch.as_tensor(g["edge_attr"], dtype=torch.float32, device=device).unsqueeze(0)
                    t_rn = torch.as_tensor(g["robot_node_idx"], dtype=torch.long, device=device).unsqueeze(0)
                    mean = model.act_deterministic(t_obs, t_nx, t_ei, t_ea, t_rn).squeeze(0).cpu().numpy()
                    obs, _, term, trunc, info = env.step(project_unit_ball(mean).astype(np.float32))
                total += 1
                if info["outcome"] == "success":
                    succ += 1
                    if int(info["contact_events"]) == 0:
                        safe_succ += 1
    model.train()
    return 100.0 * succ / total, 100.0 * safe_succ / total


def train_bc_gnn_ppo(
    checkpoint_path: Path,
    total_timesteps: int = 1_024_000,
    bc_episodes: int = 150,
    bc_epochs: int = 20,
    critic_warmup_updates: int = 15,
    flow_scale: float = 0.02,
    seed: int = 20,
    max_wall_s: float = 1140.0,
) -> dict[str, Any]:
    """BC pre-training + critic warmup + PPO fine-tuning on TRAIN_SEEDS."""
    import torch
    import torch.nn as nn

    from cardio_env.graph_rl import GNNPPOConfig, build_gnn_actor_critic, save_gnn_ppo_checkpoint

    t_start = time.perf_counter()
    print(f"[BC-GNN] Collecting {bc_episodes} GraphGuided episodes on TRAIN_SEEDS...", flush=True)
    train_data = collect_bc_rollouts(
        seeds=TRAIN_SEEDS,
        max_episodes=bc_episodes,
        flow_scale=flow_scale,
        randomize_shifts=True,
        rng_seed=seed,
    )
    val_data = collect_bc_rollouts(
        seeds=TUNING_SEEDS,
        max_episodes=25,
        flow_scale=flow_scale,
        randomize_shifts=False,
        rng_seed=seed + 1,
    )
    print(
        f"[BC-GNN] Collected {len(train_data['obs']):,} train steps, {len(val_data['obs']):,} val steps.",
        flush=True,
    )

    cfg = GNNPPOConfig(
        total_timesteps=total_timesteps,
        seed=seed,
        learning_rate=1.5e-4,
        ent_coef=0.002,
        gamma=0.995,
    )
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hw_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    model = build_gnn_actor_critic(cfg, actor_init_std=0.01).to(device)
    with torch.no_grad():
        model.actor_logstd.fill_(-1.2)

    # 1. Supervised BC pre-training on GraphGuidedPlanner actions
    bc_opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    n_train = len(train_data["obs"])
    t_tr_obs = torch.as_tensor(train_data["obs"], dtype=torch.float32, device=device)
    t_tr_nx = torch.as_tensor(train_data["node_x"], dtype=torch.float32, device=device)
    t_tr_ei = torch.as_tensor(train_data["edge_index"], dtype=torch.long, device=device)
    t_tr_ea = torch.as_tensor(train_data["edge_attr"], dtype=torch.float32, device=device)
    t_tr_rn = torch.as_tensor(train_data["robot_node_idx"], dtype=torch.long, device=device)
    t_tr_act = torch.as_tensor(train_data["actions"], dtype=torch.float32, device=device)

    t_va_obs = torch.as_tensor(val_data["obs"], dtype=torch.float32, device=device)
    t_va_nx = torch.as_tensor(val_data["node_x"], dtype=torch.float32, device=device)
    t_va_ei = torch.as_tensor(val_data["edge_index"], dtype=torch.long, device=device)
    t_va_ea = torch.as_tensor(val_data["edge_attr"], dtype=torch.float32, device=device)
    t_va_rn = torch.as_tensor(val_data["robot_node_idx"], dtype=torch.long, device=device)
    t_va_act = torch.as_tensor(val_data["actions"], dtype=torch.float32, device=device)

    best_val_loss = float("inf")
    best_bc_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    bc_bs = 512
    for ep in range(1, bc_epochs + 1):
        perm = torch.randperm(n_train, device=device)
        for s in range(0, n_train, bc_bs):
            mb = perm[s : s + bc_bs]
            pred = model.act_deterministic(t_tr_obs[mb], t_tr_nx[mb], t_tr_ei[mb], t_tr_ea[mb], t_tr_rn[mb])
            loss = ((pred - t_tr_act[mb]) ** 2).mean()
            bc_opt.zero_grad()
            loss.backward()
            bc_opt.step()

        with torch.no_grad():
            val_pred = model.act_deterministic(t_va_obs, t_va_nx, t_va_ei, t_va_ea, t_va_rn)
            val_loss = float(((val_pred - t_va_act) ** 2).mean().item())
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_bc_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 5, 10, bc_epochs):
            print(f"[BC-GNN] BC epoch {ep:2d}/{bc_epochs} | val_mse={val_loss:.5f}", flush=True)

    model.load_state_dict(best_bc_state)
    bc_tune_succ, bc_tune_safe = _eval_gnn_on_tuning(model, str(device))
    print(f"[BC-GNN] Post-BC TUNING_SEEDS: succ={bc_tune_succ:.1f}% (safe={bc_tune_safe:.1f}%)", flush=True)

    # 2. Vectorized critic warmup + PPO fine-tuning
    env_fns = [
        functools.partial(_create_bc_ppo_env, worker_idx=i, flow_scale=flow_scale, base_seed=cfg.seed)
        for i in range(cfg.num_envs)
    ]
    envs = gym.vector.AsyncVectorEnv(env_fns, context="spawn")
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
    learning_curve: list[dict[str, float]] = [
        {
            "step": 0.0,
            "mean_return": 0.0,
            "train_success_pct": 0.0,
            "tune_success_pct": bc_tune_succ,
            "tune_safe_pct": bc_tune_safe,
        }
    ]
    best_tune_score = bc_tune_succ + 0.01 * bc_tune_safe
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    eval_every = max(1, num_updates // 5)
    actual_steps = 0

    try:
        for update in range(1, num_updates + 1):
            if time.perf_counter() - t_start > max_wall_s:
                print(f"[BC-GNN] Reached wall-time cap ({max_wall_s:.0f}s) at update {update - 1}.", flush=True)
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

            is_warmup = update <= critic_warmup_updates
            inds = np.arange(batch_size)
            for _ in range(cfg.update_epochs):
                np.random.shuffle(inds)
                for start in range(0, batch_size, cfg.minibatch_size):
                    mb = inds[start : start + cfg.minibatch_size]
                    _, new_logp, entropy, new_val = model.get_action_and_value(
                        b_obs[mb], b_nx[mb], b_ei[mb], b_ea[mb], b_rn[mb], b_act[mb]
                    )
                    v_clipped = b_val[mb] + torch.clamp(new_val - b_val[mb], -cfg.clip_coef, cfg.clip_coef)
                    v_loss = 0.5 * torch.max((new_val - b_ret[mb]) ** 2, (v_clipped - b_ret[mb]) ** 2).mean()
                    if is_warmup:
                        loss = cfg.vf_coef * v_loss
                    else:
                        ratio = (new_logp - b_logp[mb]).exp()
                        mb_adv = (b_adv[mb] - b_adv[mb].mean()) / (b_adv[mb].std() + 1e-8)
                        pg_loss = torch.max(
                            -mb_adv * ratio,
                            -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef),
                        ).mean()
                        loss = pg_loss - cfg.ent_coef * entropy.mean() + cfg.vf_coef * v_loss

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                    optimizer.step()

            if update == critic_warmup_updates or update % eval_every == 0 or update == num_updates:
                mean_ret = float(np.mean(recent_returns[-100:])) if recent_returns else 0.0
                succ_pct = 100.0 * float(np.mean(recent_successes[-100:])) if recent_successes else 0.0
                tune_succ, tune_safe = _eval_gnn_on_tuning(model, str(device))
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
                    f"[BC-GNN] upd {update:3d}/{num_updates} | steps={actual_steps:7d} | "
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
        "bc_episodes": bc_episodes,
        "bc_val_mse": round(best_val_loss, 6),
        "bc_tune_succ": bc_tune_succ,
        "critic_warmup_updates": critic_warmup_updates,
        "num_train_seeds": len(TRAIN_SEEDS),
        "num_tuning_seeds": len(TUNING_SEEDS),
        "best_tune_score": round(best_tune_score, 2),
        "learning_curve": learning_curve,
    }
    save_gnn_ppo_checkpoint(checkpoint_path, model, cfg, metadata=metadata)
    return metadata


def _parse_balloon_row(report_path: Path, planner_prefix: str) -> str | None:
    if not report_path.exists():
        return None
    for line in report_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("Balloon (2%)") and planner_prefix in line:
            return re.sub(r"\s{2,}", " | ", line.strip())
    return None


def evaluate_and_write_report(checkpoint_path: Path, report_path: Path) -> None:
    """Evaluate BC+PPO GNN (raw + CBF) on EVAL_SEEDS and compile unified Phase 5 comparison."""
    import torch

    from cardio_env.graph_rl import GNNPPOPlanner

    torch.set_num_threads(1)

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
    bc_raw = GNNPPOPlanner(checkpoint_path, name="BC+PPO (GNN)")
    bc_cbf = CBFSafetyFilter(GNNPPOPlanner(checkpoint_path, name="BC+PPO (GNN)"), name="BC+PPO (GNN) + CBF")
    planners = [
        PassiveDriftPlanner(),
        GraphGuidedPlanner(),
        RiskAwareGraphCBFPlanner(),
        bc_raw,
        bc_cbf,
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
        for name in ("BC+PPO (GNN)", "BC+PPO (GNN) + CBF"):
            cand_eps = [r for r in raw_results if r.scenario_name == scen_name and r.planner_name == name]
            dp, lp, hp = paired_difference_ci(cand_eps, passive_eps)
            dg, lg, hg = paired_difference_ci(cand_eps, gg_eps)
            paired_lines.append(
                f"- **{scen_name} | {name}** vs Passive Drift: "
                f"`{100.0 * dp:+.1f} pp [{100.0 * lp:+.1f}, {100.0 * hp:+.1f}]` | "
                f"vs Graph-Guided: `{100.0 * dg:+.1f} pp [{100.0 * lg:+.1f}, {100.0 * hg:+.1f}]`"
            )

    meta = bc_raw.metadata
    curve_lines = [
        "| Steps | Train Return | Train Success % | Tuning Success % | Tuning Safe % |",
        "|---:|---:|---:|---:|---:|",
    ]
    for pt in meta.get("learning_curve", []):
        curve_lines.append(
            f"| {int(pt['step']):,} | {pt['mean_return']:.2f} | {pt['train_success_pct']:.1f}% | "
            f"{pt['tune_success_pct']:.1f}% | {pt['tune_safe_pct']:.1f}% |"
        )

    unified_rows = [
        _parse_balloon_row(Path("results/phase5_ppo_mlp.md"), "Passive Drift"),
        _parse_balloon_row(Path("results/phase5_ppo_mlp.md"), "Graph-Guided"),
        _parse_balloon_row(Path("results/phase5_ppo_mlp.md"), "PPO (MLP)"),
        _parse_balloon_row(Path("results/phase5_ppo_dr_cbf.md"), "PPO (DR+CBF)"),
        _parse_balloon_row(Path("results/phase5_ppo_gnn.md"), "PPO (GNN)"),
        *[
            f"{s.scenario_name} | {s.planner_name} | {s.success_rate_pct:.1f} [{s.success_ci_pct[0]:.1f},{s.success_ci_pct[1]:.1f}] | "
            f"{s.safe_success_rate_pct:.1f} [{s.safe_success_ci_pct[0]:.1f},{s.safe_success_ci_pct[1]:.1f}] | "
            f"{s.outcome_counts['wrong_outlet']} | {s.outcome_counts['timeout']} | {s.mean_time_to_goal_s:.2f} | "
            f"{100.0 * s.mean_contact_fraction:.2f} | {s.mean_min_clearance_um:.1f}"
            for s in summaries
            if s.scenario_name == "Balloon (2%)" and "BC+PPO" in s.planner_name
        ],
        _parse_balloon_row(Path("results/phase5_residual_gnn_ppo.md"), "Residual GNN+PPO"),
    ]

    md_lines = [
        "# Phase 5 Task B3: BC-Warmstarted End-to-End GNN+PPO",
        "",
        "## Training Compute & Seed Split",
        f"- **Checkpoint:** `{checkpoint_path.as_posix()}`",
        f"- **Hardware:** {meta.get('hardware', 'unknown')}",
        f"- **BC pre-training:** {meta.get('bc_episodes', 0)} `GraphGuidedPlanner` episodes on `TRAIN_SEEDS`, val MSE={meta.get('bc_val_mse', 0.0):.6f}, post-BC `TUNING_SEEDS`={meta.get('bc_tune_succ', 0.0):.1f}%",
        f"- **Critic warmup:** {meta.get('critic_warmup_updates', 0)} updates",
        f"- **PPO fine-tuning steps:** {meta.get('total_timesteps', 0):,} on `TRAIN_SEEDS` (`100..999`)",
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
        "### Unified Phase 5 Comparison (`Balloon (2%)`, `EVAL_SEEDS 1000..1019`)",
        "```text",
        *[r for r in unified_rows if r is not None],
        "```",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nWrote {report_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/evaluate BC-warmstarted GNN+PPO.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/ppo_bc_gnn_balloon.pt"))
    parser.add_argument("--report", type=Path, default=Path("results/phase5_bc_gnn_ppo.md"))
    parser.add_argument("--steps", type=int, default=1_024_000)
    parser.add_argument("--seed", type=int, default=20)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    if not args.eval_only:
        train_bc_gnn_ppo(args.checkpoint, total_timesteps=args.steps, seed=args.seed)
    evaluate_and_write_report(args.checkpoint, args.report)


if __name__ == "__main__":
    main()
