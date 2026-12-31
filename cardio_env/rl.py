"""
Reinforcement learning policies and BasePlanner wrappers for Cardio-Env 2.0.

PyTorch is imported lazily inside model/planner helpers so Gymnasium AsyncVectorEnv
worker subprocesses never load OpenBLAS-backed torch threads alongside NumPy.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from cardio_env.planners import BasePlanner

if TYPE_CHECKING:
    from cardio_env.gym_env import CardioNavEnv


def project_unit_ball(action: np.ndarray) -> np.ndarray:
    """Project a 3-D action onto the closed L2 unit ball."""
    arr = np.asarray(action, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(arr))
    if norm > 1.0:
        return arr / norm
    return arr.copy()


@dataclass(frozen=True)
class PPOConfig:
    """Hyperparameters for vectorized MLP-PPO on CardioNav-v0."""

    obs_dim: int = 16
    act_dim: int = 3
    hidden_dim: int = 128
    num_envs: int = 8
    num_steps: int = 256
    total_timesteps: int = 409_600
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.005
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    update_epochs: int = 6
    minibatch_size: int = 256
    seed: int = 0


def build_mlp_actor_critic(obs_dim: int = 16, act_dim: int = 3, hidden_dim: int = 128) -> Any:
    """Construct the PyTorch MLP actor-critic network (main process only)."""
    import torch
    import torch.nn as nn

    def _ortho_init(layer: nn.Linear, std: float = np.sqrt(2.0)) -> nn.Linear:
        nn.init.orthogonal_(layer.weight, std)
        nn.init.constant_(layer.bias, 0.0)
        return layer

    class MLPActorCritic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.critic = nn.Sequential(
                _ortho_init(nn.Linear(obs_dim, hidden_dim)),
                nn.Tanh(),
                _ortho_init(nn.Linear(hidden_dim, hidden_dim)),
                nn.Tanh(),
                _ortho_init(nn.Linear(hidden_dim, 1), std=1.0),
            )
            self.actor_mean = nn.Sequential(
                _ortho_init(nn.Linear(obs_dim, hidden_dim)),
                nn.Tanh(),
                _ortho_init(nn.Linear(hidden_dim, hidden_dim)),
                nn.Tanh(),
                _ortho_init(nn.Linear(hidden_dim, act_dim), std=0.01),
            )
            self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))

        def get_value(self, x: torch.Tensor) -> torch.Tensor:
            return self.critic(x).squeeze(-1)

        def get_action_and_value(
            self, x: torch.Tensor, action: torch.Tensor | None = None
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            mean = self.actor_mean(x)
            std = torch.exp(self.actor_logstd.clamp(-4.0, 1.0)).expand_as(mean)
            dist = torch.distributions.Normal(mean, std)
            if action is None:
                action = dist.sample()
            log_prob = dist.log_prob(action).sum(-1)
            entropy = dist.entropy().sum(-1)
            return action, log_prob, entropy, self.get_value(x)

        def act_deterministic(self, x: torch.Tensor) -> torch.Tensor:
            return self.actor_mean(x)

    return MLPActorCritic()


def save_ppo_checkpoint(
    path: str | Path,
    model: Any,
    cfg: PPOConfig,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save model weights, config, and training metadata."""
    import torch

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "config": asdict(cfg),
        "metadata": metadata or {},
    }
    torch.save(payload, out)
    return out


def load_ppo_checkpoint(path: str | Path, device: str = "cpu") -> tuple[Any, PPOConfig, dict[str, Any]]:
    """Load a saved MLP-PPO checkpoint."""
    import torch

    payload = torch.load(Path(path), map_location=device, weights_only=True)
    cfg = PPOConfig(**payload["config"])
    model = build_mlp_actor_critic(cfg.obs_dim, cfg.act_dim, cfg.hidden_dim).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, cfg, dict(payload.get("metadata", {}))


class PPOPlanner(BasePlanner):
    """BasePlanner wrapper around a trained PyTorch MLP-PPO checkpoint."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        name: str = "PPO (MLP)",
        device: str = "cpu",
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.name = name
        self.device = device
        self._model, self.cfg, self.metadata = load_ppo_checkpoint(self.checkpoint_path, device=device)
        self._max_force = 1.0

    def reset(self, env: CardioNavEnv, target_tip: str) -> None:
        self._max_force = env.simulator.cfg.force_limit_n

    def act(self, obs: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        import torch

        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            mean = self._model.act_deterministic(x).squeeze(0).cpu().numpy()
        return project_unit_ball(mean).astype(np.float32)
