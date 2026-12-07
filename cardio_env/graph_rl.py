"""
Topology-aware GNN + PPO policy and structured graph observation wrapper (Stage 3C).

VascularGraphObsWrapper exposes the 10-node / 9-edge DigitalVascularEnv graph
without altering CardioNav-v0's 16-D observation space. PyTorch and PyTorch Geometric
are imported lazily so AsyncVectorEnv worker subprocesses stay torch-free.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from cardio_env.planners import BasePlanner, GraphGuidedPlanner
from cardio_env.rl import project_unit_ball

if TYPE_CHECKING:
    from cardio_env.gym_env import CardioNavEnv, DistributionShiftConfig, SensedState


class VascularGraphBuilder:
    """Pure-NumPy builder for the directed/bidirectional vascular graph observation."""

    def __init__(self, env: CardioNavEnv) -> None:
        de = env.digital_env
        self.node_ids: list[str] = list(de.graph.nodes())
        self.node_to_idx: dict[str, int] = {nid: i for i, nid in enumerate(self.node_ids)}
        self.num_nodes = len(self.node_ids)
        self.length_scale = float(env.LENGTH_SCALE_M)

        self.node_pos = np.asarray([de.graph.nodes[n]["pos"] for n in self.node_ids], dtype=np.float64)
        node_radii = np.zeros(self.num_nodes, dtype=np.float64)
        for i, nid in enumerate(self.node_ids):
            inc = [d["radius"] for _, _, d in de.graph.in_edges(nid, data=True)] + [
                d["radius"] for _, _, d in de.graph.out_edges(nid, data=True)
            ]
            node_radii[i] = float(np.mean(inc)) if inc else 1e-3
        self.max_radius = max(float(np.max(node_radii)), 1e-9)
        self.norm_radii = (node_radii / self.max_radius).astype(np.float32)

        fwd_src: list[int] = []
        fwd_dst: list[int] = []
        self._edge_pairs: list[tuple[str, str, str]] = []
        for u, v, d in de.graph.edges(data=True):
            fwd_src.append(self.node_to_idx[u])
            fwd_dst.append(self.node_to_idx[v])
            self._edge_pairs.append((u, v, str(d["id"])))

        # Bidirectional edges: forward (blood flow) + reverse (upstream context)
        src = fwd_src + fwd_dst
        dst = fwd_dst + fwd_src
        self.edge_index = np.asarray([src, dst], dtype=np.int64)
        self.num_edges_bidir = len(src)

        self._target_tip = ""
        self._node_on_path = np.zeros(self.num_nodes, dtype=np.float32)
        self._is_target_tip = np.zeros(self.num_nodes, dtype=np.float32)
        self._edge_attr = np.zeros((self.num_edges_bidir, 4), dtype=np.float32)

    def update_for_episode(self, env: CardioNavEnv, target_tip: str) -> None:
        """Recompute target-path flags and hydraulic edge splits for the current episode."""
        de = env.digital_env
        self._target_tip = target_tip
        path_nodes = de.shortest_node_path("root", target_tip)
        path_set = set(path_nodes)
        path_edges = {(u, v) for u, v in zip(path_nodes[:-1], path_nodes[1:], strict=True)}

        self._node_on_path = np.asarray(
            [1.0 if nid in path_set else 0.0 for nid in self.node_ids], dtype=np.float32
        )
        self._is_target_tip = np.asarray(
            [1.0 if nid == target_tip else 0.0 for nid in self.node_ids], dtype=np.float32
        )

        # Parent total outflow per node for flow-split normalization
        outflow: dict[str, float] = {}
        for u in self.node_ids:
            outflow[u] = max(sum(float(d["flow_rate"]) for _, _, d in de.graph.out_edges(u, data=True)), 1e-30)

        n_fwd = len(self._edge_pairs)
        attr = np.zeros((self.num_edges_bidir, 4), dtype=np.float32)
        for idx, (u, v, _eid) in enumerate(self._edge_pairs):
            edata = de.graph.edges[u, v]
            log_res = float(np.clip(math.log10(max(float(edata["resistance"]), 1.0) / 1e7), -5.0, 5.0))
            split = float(np.clip(float(edata["flow_rate"]) / outflow[u], 0.0, 1.0))
            on_path = 1.0 if (u, v) in path_edges else 0.0
            attr[idx] = [log_res, split, on_path, 1.0]
            attr[n_fwd + idx] = [log_res, split, on_path, -1.0]
        self._edge_attr = attr

    def build_dict(self, env: CardioNavEnv, obs_16d: np.ndarray, sensed: SensedState) -> dict[str, np.ndarray]:
        """Build the structured graph observation dictionary."""
        rel_pos = ((self.node_pos - sensed.pos[None, :]) / self.length_scale).astype(np.float32)
        rel_pos = np.clip(rel_pos, -10.0, 10.0)
        node_x = np.column_stack([rel_pos, self.norm_radii, self._node_on_path, self._is_target_tip]).astype(
            np.float32
        )
        seg = env.digital_env.segments[sensed.geom.segment_id]
        robot_node_idx = np.asarray([self.node_to_idx[seg.v]], dtype=np.int64)
        return {
            "obs": np.asarray(obs_16d, dtype=np.float32),
            "node_x": node_x,
            "edge_index": self.edge_index.copy(),
            "edge_attr": self._edge_attr.copy(),
            "robot_node_idx": robot_node_idx,
        }


class VascularGraphObsWrapper(gym.Wrapper):
    """Non-breaking Dict observation wrapper exposing the 10-node/9-edge vascular graph."""

    def __init__(self, env: CardioNavEnv) -> None:
        super().__init__(env)
        self.builder = VascularGraphBuilder(env)
        n_nodes = self.builder.num_nodes
        n_edges = self.builder.num_edges_bidir
        self.observation_space = spaces.Dict(
            {
                "obs": env.observation_space,
                "node_x": spaces.Box(low=-10.0, high=10.0, shape=(n_nodes, 6), dtype=np.float32),
                "edge_index": spaces.Box(low=0, high=n_nodes - 1, shape=(2, n_edges), dtype=np.int64),
                "edge_attr": spaces.Box(low=-10.0, high=10.0, shape=(n_edges, 4), dtype=np.float32),
                "robot_node_idx": spaces.Box(low=0, high=n_nodes - 1, shape=(1,), dtype=np.int64),
            }
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        obs, info = self.env.reset(seed=seed, options=options)
        self.builder.update_for_episode(self.env.unwrapped, str(info["target_tip"]))
        return self.builder.build_dict(self.env.unwrapped, obs, info["sensed"]), info

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self.builder.build_dict(self.env.unwrapped, obs, info["sensed"]), reward, terminated, truncated, info


@dataclass(frozen=True)
class GNNPPOConfig:
    """Hyperparameters for topology-aware GNN + PPO on CardioNav-v0."""

    obs_dim: int = 16
    node_dim: int = 6
    edge_dim: int = 4
    gnn_hidden: int = 64
    mlp_hidden: int = 128
    act_dim: int = 3
    num_envs: int = 8
    num_steps: int = 256
    total_timesteps: int = 409_600
    learning_rate: float = 3e-4
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.005
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    update_epochs: int = 6
    minibatch_size: int = 256
    seed: int = 2


def build_gnn_actor_critic(cfg: GNNPPOConfig, actor_init_std: float = 0.01) -> Any:
    """Construct the PyTorch Geometric GATv2Conv + MLP actor-critic (main process only)."""
    import torch
    import torch.nn as nn
    from torch_geometric.nn import GATv2Conv

    def _ortho_init(layer: nn.Linear, std: float = np.sqrt(2.0)) -> nn.Linear:
        nn.init.orthogonal_(layer.weight, std)
        nn.init.constant_(layer.bias, 0.0)
        return layer

    class GNNActorCritic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.node_enc = nn.Sequential(
                _ortho_init(nn.Linear(cfg.node_dim, cfg.gnn_hidden)),
                nn.Tanh(),
            )
            self.conv1 = GATv2Conv(
                cfg.gnn_hidden, cfg.gnn_hidden, heads=2, concat=False, edge_dim=cfg.edge_dim, add_self_loops=True
            )
            self.conv2 = GATv2Conv(
                cfg.gnn_hidden, cfg.gnn_hidden, heads=2, concat=False, edge_dim=cfg.edge_dim, add_self_loops=True
            )
            feat_dim = cfg.obs_dim + 2 * cfg.gnn_hidden
            self.critic = nn.Sequential(
                _ortho_init(nn.Linear(feat_dim, cfg.mlp_hidden)),
                nn.Tanh(),
                _ortho_init(nn.Linear(cfg.mlp_hidden, cfg.mlp_hidden)),
                nn.Tanh(),
                _ortho_init(nn.Linear(cfg.mlp_hidden, 1), std=1.0),
            )
            self.actor_mean = nn.Sequential(
                _ortho_init(nn.Linear(feat_dim, cfg.mlp_hidden)),
                nn.Tanh(),
                _ortho_init(nn.Linear(cfg.mlp_hidden, cfg.mlp_hidden)),
                nn.Tanh(),
                _ortho_init(nn.Linear(cfg.mlp_hidden, cfg.act_dim), std=actor_init_std),
            )
            self.actor_logstd = nn.Parameter(torch.zeros(1, cfg.act_dim))

        def encode(
            self,
            obs: torch.Tensor,
            node_x: torch.Tensor,
            edge_index: torch.Tensor,
            edge_attr: torch.Tensor,
            robot_node_idx: torch.Tensor,
        ) -> torch.Tensor:
            bsz, n_nodes, _ = node_x.shape
            n_edges = edge_index.shape[-1]
            x_flat = self.node_enc(node_x.reshape(bsz * n_nodes, -1))
            offsets = (torch.arange(bsz, device=node_x.device, dtype=torch.long) * n_nodes).view(bsz, 1, 1)
            ei_batched = (edge_index + offsets).permute(1, 0, 2).reshape(2, bsz * n_edges)
            ea_batched = edge_attr.reshape(bsz * n_edges, -1)

            h = torch.tanh(x_flat + self.conv1(x_flat, ei_batched, ea_batched))
            h = torch.tanh(h + self.conv2(h, ei_batched, ea_batched))
            h = h.reshape(bsz, n_nodes, -1)
            h_robot = h[torch.arange(bsz, device=node_x.device), robot_node_idx.squeeze(-1)]
            h_pool = h.mean(dim=1)
            return torch.cat([obs, h_robot, h_pool], dim=-1)

        def get_value(
            self,
            obs: torch.Tensor,
            node_x: torch.Tensor,
            edge_index: torch.Tensor,
            edge_attr: torch.Tensor,
            robot_node_idx: torch.Tensor,
        ) -> torch.Tensor:
            feat = self.encode(obs, node_x, edge_index, edge_attr, robot_node_idx)
            return self.critic(feat).squeeze(-1)

        def get_action_and_value(
            self,
            obs: torch.Tensor,
            node_x: torch.Tensor,
            edge_index: torch.Tensor,
            edge_attr: torch.Tensor,
            robot_node_idx: torch.Tensor,
            action: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            feat = self.encode(obs, node_x, edge_index, edge_attr, robot_node_idx)
            mean = self.actor_mean(feat)
            std = torch.exp(self.actor_logstd.clamp(-4.0, 1.0)).expand_as(mean)
            dist = torch.distributions.Normal(mean, std)
            if action is None:
                action = dist.sample()
            log_prob = dist.log_prob(action).sum(-1)
            entropy = dist.entropy().sum(-1)
            return action, log_prob, entropy, self.critic(feat).squeeze(-1)

        def act_deterministic(
            self,
            obs: torch.Tensor,
            node_x: torch.Tensor,
            edge_index: torch.Tensor,
            edge_attr: torch.Tensor,
            robot_node_idx: torch.Tensor,
        ) -> torch.Tensor:
            feat = self.encode(obs, node_x, edge_index, edge_attr, robot_node_idx)
            return self.actor_mean(feat)

    return GNNActorCritic()


def save_gnn_ppo_checkpoint(
    path: str | Path,
    model: Any,
    cfg: GNNPPOConfig,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save GNN-PPO weights, config, and metadata."""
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


def load_gnn_ppo_checkpoint(path: str | Path, device: str = "cpu") -> tuple[Any, GNNPPOConfig, dict[str, Any]]:
    """Load a saved GNN-PPO checkpoint."""
    import torch

    payload = torch.load(Path(path), map_location=device, weights_only=True)
    cfg = GNNPPOConfig(**payload["config"])
    model = build_gnn_actor_critic(cfg).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, cfg, dict(payload.get("metadata", {}))


class GNNPPOPlanner(BasePlanner):
    """BasePlanner wrapper around a trained PyTorch Geometric GNN-PPO checkpoint."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        name: str = "PPO (GNN)",
        device: str = "cpu",
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.name = name
        self.device = device
        self._model, self.cfg, self.metadata = load_gnn_ppo_checkpoint(self.checkpoint_path, device=device)
        self._builder: VascularGraphBuilder | None = None
        self._env: CardioNavEnv | None = None

    def reset(self, env: CardioNavEnv, target_tip: str) -> None:
        self._env = env
        self._builder = VascularGraphBuilder(env)
        self._builder.update_for_episode(env, target_tip)

    def act(self, obs: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        import torch

        assert self._builder is not None and self._env is not None, "Call reset() before act()."
        g = self._builder.build_dict(self._env, obs, info["sensed"])
        with torch.no_grad():
            t_obs = torch.as_tensor(g["obs"], dtype=torch.float32, device=self.device).unsqueeze(0)
            t_nx = torch.as_tensor(g["node_x"], dtype=torch.float32, device=self.device).unsqueeze(0)
            t_ei = torch.as_tensor(g["edge_index"], dtype=torch.long, device=self.device).unsqueeze(0)
            t_ea = torch.as_tensor(g["edge_attr"], dtype=torch.float32, device=self.device).unsqueeze(0)
            t_rn = torch.as_tensor(g["robot_node_idx"], dtype=torch.long, device=self.device).unsqueeze(0)
            mean = self._model.act_deterministic(t_obs, t_nx, t_ei, t_ea, t_rn).squeeze(0).cpu().numpy()
        return project_unit_ball(mean).astype(np.float32)


class ResidualGraphEnvWrapper(gym.Wrapper):
    """
    Residual action wrapper around CardioNavEnv + VascularGraphObsWrapper.

    Executes `project_unit_ball(u_graph_guided + alpha * delta_u)` using only sensed
    observations (`info["sensed"]`), and reuses the environment's already-computed sensed
    state to avoid redundant geometry/hemodynamic queries.
    """

    def __init__(
        self,
        env: CardioNavEnv,
        alpha: float = 0.5,
        seeds: tuple[int, ...] | None = None,
        targets: tuple[str, ...] | None = None,
        flow_scale: float = 0.02,
        randomize_shifts: bool = False,
        worker_seed: int = 0,
    ) -> None:
        super().__init__(env)
        self.alpha = float(alpha)
        self.builder = VascularGraphBuilder(env)
        self._base_planner = GraphGuidedPlanner()
        self._seeds = seeds
        self._targets = targets or env.DISTAL_TARGETS
        self._flow_scale = float(flow_scale)
        self._randomize_shifts = randomize_shifts
        self._rng = np.random.default_rng(worker_seed)
        self._last_obs: np.ndarray | None = None
        self._last_info: dict[str, Any] = {}

        n_nodes = self.builder.num_nodes
        n_edges = self.builder.num_edges_bidir
        self.observation_space = spaces.Dict(
            {
                "obs": env.observation_space,
                "node_x": spaces.Box(low=-10.0, high=10.0, shape=(n_nodes, 6), dtype=np.float32),
                "edge_index": spaces.Box(low=0, high=n_nodes - 1, shape=(2, n_edges), dtype=np.int64),
                "edge_attr": spaces.Box(low=-10.0, high=10.0, shape=(n_edges, 4), dtype=np.float32),
                "robot_node_idx": spaces.Box(low=0, high=n_nodes - 1, shape=(1,), dtype=np.int64),
            }
        )

    def _sample_shift(self) -> DistributionShiftConfig:
        from cardio_env.gym_env import DistributionShiftConfig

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
        chosen_seed = (
            int(self._seeds[int(self._rng.integers(0, len(self._seeds)))])
            if (seed is None and self._seeds is not None)
            else seed
        )
        opts = dict(options or {})
        if "target_tip" not in opts:
            opts["target_tip"] = str(self._targets[int(self._rng.integers(0, len(self._targets)))])
        if "shift_cfg" not in opts:
            opts["shift_cfg"] = self._sample_shift()

        obs, info = self.env.reset(seed=chosen_seed, options=opts)
        target_tip = str(info["target_tip"])
        self._base_planner.reset(self.env.unwrapped, target_tip)
        self.builder.update_for_episode(self.env.unwrapped, target_tip)
        self._last_obs = obs
        self._last_info = info
        return self.builder.build_dict(self.env.unwrapped, obs, info["sensed"]), info

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        assert self._last_obs is not None
        u_base = self._base_planner.act(self._last_obs, self._last_info)
        delta_u = np.asarray(action, dtype=np.float64).reshape(3)
        u_exec = project_unit_ball(u_base + self.alpha * delta_u).astype(np.float32)
        obs, reward, terminated, truncated, info = self.env.step(u_exec)
        self._last_obs = obs
        self._last_info = info
        return self.builder.build_dict(self.env.unwrapped, obs, info["sensed"]), reward, terminated, truncated, info


class ResidualGNNPlanner(BasePlanner):
    """BasePlanner wrapper around a residual GNN-PPO policy + GraphGuidedPlanner."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        name: str = "Residual GNN+PPO",
        device: str = "cpu",
        alpha: float | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.name = name
        self.device = device
        self._model, self.cfg, self.metadata = load_gnn_ppo_checkpoint(self.checkpoint_path, device=device)
        self._alpha = float(alpha if alpha is not None else self.metadata.get("alpha", 0.5))
        self._base = GraphGuidedPlanner()
        self._builder: VascularGraphBuilder | None = None
        self._env: CardioNavEnv | None = None

    def reset(self, env: CardioNavEnv, target_tip: str) -> None:
        self._env = env
        self._base.reset(env, target_tip)
        self._builder = VascularGraphBuilder(env)
        self._builder.update_for_episode(env, target_tip)

    def act(self, obs: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        import torch

        assert self._builder is not None and self._env is not None, "Call reset() before act()."
        u_base = self._base.act(obs, info)
        g = self._builder.build_dict(self._env, obs, info["sensed"])
        with torch.no_grad():
            t_obs = torch.as_tensor(g["obs"], dtype=torch.float32, device=self.device).unsqueeze(0)
            t_nx = torch.as_tensor(g["node_x"], dtype=torch.float32, device=self.device).unsqueeze(0)
            t_ei = torch.as_tensor(g["edge_index"], dtype=torch.long, device=self.device).unsqueeze(0)
            t_ea = torch.as_tensor(g["edge_attr"], dtype=torch.float32, device=self.device).unsqueeze(0)
            t_rn = torch.as_tensor(g["robot_node_idx"], dtype=torch.long, device=self.device).unsqueeze(0)
            delta_u = self._model.act_deterministic(t_obs, t_nx, t_ei, t_ea, t_rn).squeeze(0).cpu().numpy()
        return project_unit_ball(u_base + self._alpha * delta_u).astype(np.float32)


def collect_bc_rollouts(
    seeds: tuple[int, ...],
    targets: tuple[str, ...] | None = None,
    flow_scale: float = 0.02,
    max_episodes: int | None = None,
    randomize_shifts: bool = False,
    rng_seed: int = 0,
) -> dict[str, np.ndarray]:
    """
    Collect behavior-cloning (BC) demonstrations from GraphGuidedPlanner using sensed states only.

    Returns a dictionary of stacked NumPy arrays: obs, node_x, edge_index, edge_attr,
    robot_node_idx, actions.
    """
    from cardio_env.gym_env import CardioNavEnv, DistributionShiftConfig

    env = CardioNavEnv(load_trimesh=False)
    wrapped = VascularGraphObsWrapper(env)
    planner = GraphGuidedPlanner()
    target_list = targets or CardioNavEnv.DISTAL_TARGETS
    rng = np.random.default_rng(rng_seed)

    obs_l, nx_l, ei_l, ea_l, rn_l, act_l = [], [], [], [], [], []
    pairs = [(s, t) for s in seeds for t in target_list]
    if max_episodes is not None and max_episodes < len(pairs):
        idx = rng.choice(len(pairs), size=max_episodes, replace=False)
        pairs = [pairs[int(i)] for i in idx]

    for seed, tip in pairs:
        if randomize_shifts and rng.random() >= 0.5:
            shift = DistributionShiftConfig(
                flow_scale=float(rng.uniform(0.015, 0.030)),
                heart_rate_hz=float(rng.uniform(1.0, 2.0)),
                pulsatility=float(rng.uniform(0.50, 0.95)),
                viscosity_scale=float(rng.uniform(0.90, 1.30)),
                actuation_scale=float(rng.uniform(0.65, 1.05)),
                position_noise_std_m=float(rng.uniform(0.0, 1.2e-4)),
                flow_sense_noise_frac=float(rng.uniform(0.0, 0.12)),
            )
        else:
            shift = DistributionShiftConfig(flow_scale=flow_scale)

        g_obs, info = wrapped.reset(seed=seed, options={"target_tip": tip, "shift_cfg": shift})
        planner.reset(env, tip)
        term = trunc = False
        while not (term or trunc):
            act = planner.act(g_obs["obs"], info)
            obs_l.append(g_obs["obs"])
            nx_l.append(g_obs["node_x"])
            ei_l.append(g_obs["edge_index"])
            ea_l.append(g_obs["edge_attr"])
            rn_l.append(g_obs["robot_node_idx"])
            act_l.append(act)
            g_obs, _, term, trunc, info = wrapped.step(act)

    return {
        "obs": np.asarray(obs_l, dtype=np.float32),
        "node_x": np.asarray(nx_l, dtype=np.float32),
        "edge_index": np.asarray(ei_l, dtype=np.int64),
        "edge_attr": np.asarray(ea_l, dtype=np.float32),
        "robot_node_idx": np.asarray(rn_l, dtype=np.int64),
        "actions": np.asarray(act_l, dtype=np.float32),
    }
