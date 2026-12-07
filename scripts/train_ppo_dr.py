"""
Train and evaluate a domain-randomized + CBF-guided MLP-PPO policy (Stage 3B).

Training samples TUNING_SEEDS (0..9) and randomized DistributionShiftConfig parameters,
with CBF-filtered rollouts to prevent no-slip wall pinning. Evaluation runs on disjoint
EVAL_SEEDS (1000..1019) under both "Balloon (2%)" and "Balloon + shifts".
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
from cardio_env.gym_env import CardioNavEnv, DistributionShiftConfig
from cardio_env.planners import (
    BasePlanner,
    CBFSafetyFilter,
    GraphGuidedPlanner,
    PassiveDriftPlanner,
    RiskAwareGraphCBFPlanner,
)


class _PassthroughPlanner(BasePlanner):
    """Minimal BasePlanner holder used to run CBFSafetyFilter inside a Gym wrapper."""

    name = "Passthrough"

    def __init__(self) -> None:
        self.pending_action = np.zeros(3, dtype=np.float32)

    def reset(self, env: CardioNavEnv, target_tip: str) -> None:
        self.pending_action = np.zeros(3, dtype=np.float32)

    def act(self, obs: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        return self.pending_action


class _DomainRandCBFWrapper(gym.Wrapper):
    """Domain-randomized TUNING_SEEDS wrapper with CBF-filtered rollouts."""

    def __init__(
        self,
        env: CardioNavEnv,
        seeds: tuple[int, ...],
        targets: tuple[str, ...],
        worker_seed: int,
    ) -> None:
        super().__init__(env)
        self._seeds = seeds
        self._targets = targets
        self._rng = np.random.default_rng(worker_seed)
        self._holder = _PassthroughPlanner()
        self._cbf = CBFSafetyFilter(self._holder, noise_k_sigma=2.0)
        self._last_obs: np.ndarray | None = None
        self._last_info: dict[str, Any] = {}

    def _sample_shift(self) -> DistributionShiftConfig:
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
    ) -> tuple[np.ndarray, dict[str, Any]]:
        chosen_seed = int(self._seeds[int(self._rng.integers(0, len(self._seeds)))]) if seed is None else seed
        opts = dict(options or {})
        target = str(opts.get("target_tip") or self._targets[int(self._rng.integers(0, len(self._targets)))])
        opts["target_tip"] = target
        opts.setdefault("shift_cfg", self._sample_shift())
        obs, info = self.env.reset(seed=chosen_seed, options=opts)
        self._cbf.reset(self.env, target)
        self._last_obs = obs
        self._last_info = info
        return obs, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert self._last_obs is not None
        self._holder.pending_action = np.asarray(action, dtype=np.float32)
        safe_action = self._cbf.act(self._last_obs, self._last_info)
        obs, reward, terminated, truncated, info = self.env.step(safe_action)
        # Mild clearance shaping to reinforce staying away from the no-slip boundary.
        if info.get("norm_clearance", 0.0) > 0.2:
            reward += 0.02
        self._last_obs = obs
        self._last_info = info
        return obs, float(reward), terminated, truncated, info


def _create_dr_env(worker_idx: int, base_seed: int) -> gym.Env:
    env = CardioNavEnv(load_trimesh=False)
    return _DomainRandCBFWrapper(
        env,
        seeds=TUNING_SEEDS,
        targets=CardioNavEnv.DISTAL_TARGETS,
        worker_seed=base_seed + 131 * (worker_idx + 1),
    )


def _project_unit_ball_batch(actions: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(actions, axis=-1, keepdims=True)
    return actions / np.maximum(1.0, norms)


def train_dr_ppo(checkpoint_path: Path, total_timesteps: int = 409_600, seed: int = 1) -> dict[str, Any]:
    """Train domain-randomized CBF-guided MLP-PPO on TUNING_SEEDS."""
    import torch
    import torch.nn as nn

    from cardio_env.rl import PPOConfig, build_mlp_actor_critic, save_ppo_checkpoint

    cfg = PPOConfig(total_timesteps=total_timesteps, seed=seed, gamma=0.995)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hw_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    env_fns = [functools.partial(_create_dr_env, worker_idx=i, base_seed=cfg.seed) for i in range(cfg.num_envs)]
    envs = gym.vector.AsyncVectorEnv(env_fns, context="spawn")

    model = build_mlp_actor_critic(cfg.obs_dim, cfg.act_dim, cfg.hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-5)

    batch_size = cfg.num_envs * cfg.num_steps
    num_updates = max(1, cfg.total_timesteps // batch_size)
    actual_steps = num_updates * batch_size

    obs_buf = torch.zeros((cfg.num_steps, cfg.num_envs, cfg.obs_dim), dtype=torch.float32, device=device)
    act_buf = torch.zeros((cfg.num_steps, cfg.num_envs, cfg.act_dim), dtype=torch.float32, device=device)
    logp_buf = torch.zeros((cfg.num_steps, cfg.num_envs), dtype=torch.float32, device=device)
    rew_buf = torch.zeros((cfg.num_steps, cfg.num_envs), dtype=torch.float32, device=device)
    done_buf = torch.zeros((cfg.num_steps, cfg.num_envs), dtype=torch.float32, device=device)
    val_buf = torch.zeros((cfg.num_steps, cfg.num_envs), dtype=torch.float32, device=device)

    obs_np, _ = envs.reset(seed=cfg.seed)
    next_obs = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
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
                obs_buf[step] = next_obs
                done_buf[step] = next_done
                with torch.no_grad():
                    raw_act, logp, _, val = model.get_action_and_value(next_obs)
                act_buf[step] = raw_act
                logp_buf[step] = logp
                val_buf[step] = val

                exec_act = _project_unit_ball_batch(raw_act.cpu().numpy()).astype(np.float32)
                next_obs_np, reward_np, term_np, trunc_np, infos = envs.step(exec_act)
                done_np = np.logical_or(term_np, trunc_np)

                rew_buf[step] = torch.as_tensor(reward_np, dtype=torch.float32, device=device)
                next_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=device)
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
                next_value = model.get_value(next_obs)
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
                    _, new_logp, entropy, new_val = model.get_action_and_value(b_obs[mb], b_act[mb])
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
                    f"[PPO-DR] update {update:3d}/{num_updates} | steps={step_count:7d} | "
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
        "domain_randomized": True,
        "cbf_guided_rollouts": True,
        "learning_curve": learning_curve,
    }
    save_ppo_checkpoint(checkpoint_path, model, cfg, metadata=metadata)
    return metadata


def evaluate_and_write_report(checkpoint_path: Path, report_path: Path) -> None:
    """Evaluate DR+CBF PPO on EVAL_SEEDS under Balloon (2%) and Balloon + shifts."""
    from cardio_env.rl import PPOPlanner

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
    ppo_raw = PPOPlanner(checkpoint_path, name="PPO (DR+CBF)")
    ppo_cbf = CBFSafetyFilter(PPOPlanner(checkpoint_path, name="PPO (DR+CBF)"), name="PPO (DR+CBF) + CBF")
    planners = [
        PassiveDriftPlanner(),
        GraphGuidedPlanner(),
        RiskAwareGraphCBFPlanner(),
        ppo_raw,
        ppo_cbf,
    ]
    summaries, raw_results = evaluate_planners(env, planners, scenarios, seeds=EVAL_SEEDS)
    table = format_summary_table(summaries)
    print("\n" + table, flush=True)

    paired_lines: list[str] = []
    for scen_name in scenarios:
        passive_eps = [r for r in raw_results if r.scenario_name == scen_name and r.planner_name == "Passive Drift"]
        for name in (
            "Graph-Guided (Streamline Selection)",
            "Risk-Aware Graph + CBF",
            "PPO (DR+CBF)",
            "PPO (DR+CBF) + CBF",
        ):
            cand_eps = [r for r in raw_results if r.scenario_name == scen_name and r.planner_name == name]
            d_succ, lo_s, hi_s = paired_difference_ci(cand_eps, passive_eps)
            paired_lines.append(
                f"- **{scen_name} | {name}** vs Passive Drift: "
                f"`Delta success = {100.0 * d_succ:+.1f} pp [{100.0 * lo_s:+.1f}, {100.0 * hi_s:+.1f}]`"
            )

    meta = ppo_raw.metadata
    md_lines = [
        "# Phase 5 Stage 3B: Domain-Randomized + CBF-Guided MLP-PPO",
        "",
        "## Training Compute & Setup",
        f"- **Checkpoint:** `{checkpoint_path.as_posix()}`",
        f"- **Hardware:** {meta.get('hardware', 'unknown')}",
        "- **Vectorization:** `AsyncVectorEnv(8)` (`OPENBLAS_NUM_THREADS=1`, PyTorch in main process only)",
        f"- **Training seeds:** `TUNING_SEEDS` (`0..9`, {meta.get('num_tuning_seeds', 10)} seeds, strictly disjoint from `EVAL_SEEDS`)",
        f"- **Total environment steps:** {meta.get('total_timesteps', 0):,}",
        f"- **Wall time:** {meta.get('wall_time_s', 0.0):.2f} s ({meta.get('wall_time_s', 0.0) / 60.0:.2f} min)",
        "- **Training regime:** Domain-randomized `DistributionShiftConfig` + CBF-filtered rollouts + clearance shaping",
        "",
        "## Evaluation on Disjoint EVAL_SEEDS (1000..1019, 100 episodes/planner/scenario)",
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
            f"- **{s.scenario_name} | {s.planner_name}**: success={oc['success']}, "
            f"wrong_outlet={oc['wrong_outlet']}, exited_inlet={oc['exited_inlet']}, "
            f"timeout={oc['timeout']}, contact_frac={100.0 * s.mean_contact_fraction:.2f}%, "
            f"cbf_uncertified={s.cbf_uncertified_steps}"
        )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nWrote {report_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/evaluate DR+CBF MLP-PPO on CardioNav-v0.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/ppo_dr_cbf_balloon.pt"))
    parser.add_argument("--report", type=Path, default=Path("results/phase5_ppo_dr_cbf.md"))
    parser.add_argument("--steps", type=int, default=409_600)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    if not args.eval_only:
        train_dr_ppo(args.checkpoint, total_timesteps=args.steps, seed=args.seed)
    evaluate_and_write_report(args.checkpoint, args.report)


if __name__ == "__main__":
    main()
