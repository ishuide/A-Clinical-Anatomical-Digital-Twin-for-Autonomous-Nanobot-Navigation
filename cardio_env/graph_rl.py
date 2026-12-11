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

from cardio_env.benchmark import PATIENT_TRAIN_MODELS, TRAIN_SEEDS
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


INV_OBS_DIM = 20
INV_NODE_DIM = 8
INV_EDGE_DIM = 8


def _safe_unit(v: np.ndarray, eps: float = 1e-12) -> tuple[np.ndarray, float]:
    n = float(np.linalg.norm(v))
    if n <= eps:
        return np.zeros(3, dtype=np.float64), 0.0
    return (v / n).astype(np.float64), n


def _interp_segment_dean(seg: Any, sub_idx: int) -> tuple[float, np.ndarray]:
    """Read precomputed Dean curvature kappa and outward unit vector at sub-segment index."""
    if seg.dean_kappa is None or seg.dean_e_out is None or len(seg.dean_kappa) == 0:
        return 0.0, np.zeros(3, dtype=np.float64)
    idx = max(0, min(int(sub_idx), len(seg.dean_kappa) - 1))
    kappa = float(seg.dean_kappa[idx])
    e_out = np.asarray(seg.dean_e_out[idx], dtype=np.float64)
    return kappa, e_out


def local_vessel_frame(de: Any, sensed: SensedState) -> np.ndarray:
    """
    Construct an SE(3)-equivariant right-handed orthonormal vessel frame F = [t_hat, n_hat, b_hat].

    Columns transform covariantly as F' = R @ F under any rigid 3D rotation R in SO(3)
    and translation t, provided the vascular tree has non-collinear geometry.
    """
    t_hat, t_norm = _safe_unit(np.asarray(sensed.geom.tangent, dtype=np.float64))
    if t_norm == 0.0:
        t_hat = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    seg = de.segments[sensed.geom.segment_id]
    node_pos = {nid: np.asarray(de.graph.nodes[nid]["pos"], dtype=np.float64) for nid in de.graph.nodes()}
    p_v = node_pos[seg.v]
    p_u = node_pos[seg.u]

    candidates: list[np.ndarray] = []

    # 1. Downstream bifurcation separation (higher-flow child minus second child)
    out_v = sorted(
        de.graph.out_edges(seg.v, data=True),
        key=lambda e: (-float(e[2]["flow_rate"]), str(e[1])),
    )
    if len(out_v) >= 2:
        d0, _ = _safe_unit(node_pos[out_v[0][1]] - p_v)
        d1, _ = _safe_unit(node_pos[out_v[1][1]] - p_v)
        candidates.append(d0 - d1)
        candidates.append(d0)
        candidates.append(d1)
    elif len(out_v) == 1:
        candidates.append(node_pos[out_v[0][1]] - p_v)

    # 2. Parent bifurcation separation (for terminal branches or downstream continuation)
    out_u = sorted(
        de.graph.out_edges(seg.u, data=True),
        key=lambda e: (-float(e[2]["flow_rate"]), str(e[1])),
    )
    for _, sib, _ in out_u:
        if sib != seg.v:
            d_self, _ = _safe_unit(p_v - p_u)
            d_sib, _ = _safe_unit(node_pos[sib] - p_u)
            candidates.append(d_self - d_sib)
            candidates.append(node_pos[sib] - p_u)

    # 3. Current segment curvature arch relative to segment chord
    if len(seg.centerline) >= 3:
        chord = seg.centerline[-1] - seg.centerline[0]
        chord_u, chord_l = _safe_unit(chord)
        best_arch = np.zeros(3, dtype=np.float64)
        best_arch_n = 0.0
        for pt in seg.centerline[1:-1]:
            delta = pt - seg.centerline[0]
            perp_pt = delta - (np.dot(delta, chord_u) * chord_u if chord_l > 0.0 else 0.0)
            pn = float(np.linalg.norm(perp_pt))
            if pn > best_arch_n:
                best_arch_n = pn
                best_arch = perp_pt
        if best_arch_n > 0.0:
            candidates.append(best_arch)

    # 4. Deterministic tree node displacements relative to root
    if "root" in node_pos:
        p_root = node_pos["root"]
        for nid in de.graph.nodes():
            if nid != "root":
                candidates.append(node_pos[nid] - p_root)

    # 5. Last-resort geometric fallbacks (radial vector on strictly straight cylinder, else axes)
    candidates.append(np.asarray(sensed.geom.radial_vector, dtype=np.float64))
    candidates.append(np.array([1.0, 0.0, 0.0], dtype=np.float64))
    candidates.append(np.array([0.0, 1.0, 0.0], dtype=np.float64))
    candidates.append(np.array([0.0, 0.0, 1.0], dtype=np.float64))

    n_hat = np.zeros(3, dtype=np.float64)
    for cand in candidates:
        c_norm = float(np.linalg.norm(cand))
        if c_norm <= 1e-12:
            continue
        perp = cand - float(np.dot(cand, t_hat)) * t_hat
        p_norm = float(np.linalg.norm(perp))
        if p_norm > 1e-6 * c_norm:
            n_hat = perp / p_norm
            break

    if float(np.linalg.norm(n_hat)) <= 1e-9:
        fallback = np.array([1.0, 0.0, 0.0]) if abs(t_hat[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        perp = fallback - float(np.dot(fallback, t_hat)) * t_hat
        n_hat = perp / float(np.linalg.norm(perp))

    b_hat = np.cross(t_hat, n_hat)
    b_norm = float(np.linalg.norm(b_hat))
    if b_norm > 1e-12:
        b_hat = b_hat / b_norm
    return np.column_stack([t_hat, n_hat, b_hat]).astype(np.float64)


class InvariantVascularGraphBuilder:
    """
    SE(3)-invariant pure-NumPy graph observation builder.

    All 3D directional observations (goal delta, blood velocity, radial offset, Dean curvature,
    node relative positions, and child departure tangents) are expressed in the orthonormal local
    vessel frame F = [t_hat, n_hat, b_hat], with optional fixed-size padding for batched training
    across patients with varying node/edge counts.
    """

    def __init__(
        self,
        env: CardioNavEnv,
        max_nodes: int | None = None,
        max_edges: int | None = None,
    ) -> None:
        de = env.digital_env
        self.node_ids: list[str] = list(de.graph.nodes())
        self.node_to_idx: dict[str, int] = {nid: i for i, nid in enumerate(self.node_ids)}
        self.num_nodes = len(self.node_ids)
        self.length_scale = float(env.LENGTH_SCALE_M)

        self.max_nodes = self.num_nodes if max_nodes is None else int(max_nodes)
        fwd_edges = list(de.graph.edges(data=True))
        self.num_edges_bidir = 2 * len(fwd_edges)
        self.max_edges = self.num_edges_bidir if max_edges is None else int(max_edges)

        if self.num_nodes > self.max_nodes:
            raise ValueError(f"Graph has {self.num_nodes} nodes > max_nodes={self.max_nodes}")
        if max_nodes is not None and self.num_nodes == self.max_nodes and self.num_edges_bidir < self.max_edges:
            raise ValueError("Require at least one spare padding node (num_nodes < max_nodes) when padding edges.")
        if self.num_edges_bidir > self.max_edges:
            raise ValueError(f"Graph has {self.num_edges_bidir} bidir edges > max_edges={self.max_edges}")

        self.node_pos = np.asarray([de.graph.nodes[n]["pos"] for n in self.node_ids], dtype=np.float64)
        self.node_radii = np.zeros(self.num_nodes, dtype=np.float64)
        self._node_type = np.zeros(self.num_nodes, dtype=np.float32)
        for i, nid in enumerate(self.node_ids):
            inc = [d["radius"] for _, _, d in de.graph.in_edges(nid, data=True)] + [
                d["radius"] for _, _, d in de.graph.out_edges(nid, data=True)
            ]
            self.node_radii[i] = float(np.mean(inc)) if inc else 1e-3
            out_deg = de.graph.out_degree(nid)
            if out_deg == 0:
                self._node_type[i] = 1.0
            elif out_deg >= 2:
                self._node_type[i] = 0.5

        inlet_seg = de.segments[de.inlet_segment_id()]
        self.root_radius = max(float(inlet_seg.local_radii[0]), 1e-6)

        fwd_src: list[int] = []
        fwd_dst: list[int] = []
        self._edge_pairs: list[tuple[str, str, str]] = []
        depart_fwd: list[np.ndarray] = []
        for u, v, d in fwd_edges:
            fwd_src.append(self.node_to_idx[u])
            fwd_dst.append(self.node_to_idx[v])
            eid = str(d["id"])
            self._edge_pairs.append((u, v, eid))
            seg_d = de.segments[eid]
            depart_fwd.append(np.asarray(seg_d.tangents[0], dtype=np.float64))

        src = fwd_src + fwd_dst
        dst = fwd_dst + fwd_src
        n_pad_edges = self.max_edges - len(src)
        if n_pad_edges > 0:
            pad_node = self.max_nodes - 1
            src = src + [pad_node] * n_pad_edges
            dst = dst + [pad_node] * n_pad_edges
        self.edge_index = np.asarray([src, dst], dtype=np.int64)

        depart_world = np.zeros((self.max_edges, 3), dtype=np.float64)
        n_fwd = len(fwd_edges)
        if n_fwd > 0:
            d_arr = np.asarray(depart_fwd, dtype=np.float64)
            depart_world[:n_fwd] = d_arr
            depart_world[n_fwd : 2 * n_fwd] = -d_arr
        self._edge_depart_world = depart_world

        self._target_tip = ""
        self._node_on_path = np.zeros(self.num_nodes, dtype=np.float32)
        self._is_target_tip = np.zeros(self.num_nodes, dtype=np.float32)
        self._edge_static = np.zeros((self.max_edges, 5), dtype=np.float32)
        self._last_frame = np.eye(3, dtype=np.float64)

    def update_for_episode(self, env: CardioNavEnv, target_tip: str) -> None:
        """Recompute static target-path flags and hydraulic splits for this episode."""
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

        outflow: dict[str, float] = {
            u: max(sum(float(d["flow_rate"]) for _, _, d in de.graph.out_edges(u, data=True)), 1e-30)
            for u in self.node_ids
        }
        n_fwd = len(self._edge_pairs)
        static = np.zeros((self.max_edges, 5), dtype=np.float32)
        for idx, (u, v, eid) in enumerate(self._edge_pairs):
            edata = de.graph.edges[u, v]
            seg = de.segments[eid]
            log_res = float(np.clip(math.log10(max(float(edata["resistance"]), 1.0) / 1e7), -5.0, 5.0))
            split = float(np.clip(float(edata["flow_rate"]) / outflow[u], 0.0, 1.0))
            on_path = 1.0 if (u, v) in path_edges else 0.0
            len_norm = float(np.clip(seg.length / self.length_scale, 0.0, 10.0))
            static[idx] = [log_res, split, on_path, 1.0, len_norm]
            static[n_fwd + idx] = [log_res, split, on_path, -1.0, len_norm]
        self._edge_static = static

    def build_dict(self, env: CardioNavEnv, obs_16d: np.ndarray, sensed: SensedState) -> dict[str, np.ndarray]:
        """Build SE(3)-invariant observation dictionary and cache local frame F = [t_hat, n_hat, b_hat]."""
        del obs_16d  # Never leak world-frame coordinates from raw 16-D obs
        de = env.digital_env
        frame = local_vessel_frame(de, sensed)
        self._last_frame = frame

        sg = sensed.geom
        seg = de.segments[sg.segment_id]
        r_local = max(float(sg.local_radius), 1e-6)
        r_bot = float(env.simulator.cfg.radius_m)

        goal_local = np.clip((frame.T @ sensed.goal_delta) / self.length_scale, -10.0, 10.0)
        v_flow_u, v_flow_mag = _safe_unit(np.asarray(sensed.v_flow, dtype=np.float64))
        v_flow_local = frame.T @ v_flow_u
        flow_ratio = max(v_flow_mag, 1e-9) / max(float(env.simulator.max_self_speed), 1e-12)
        log_flow = float(np.clip(math.log10(flow_ratio), -10.0, 10.0))
        radial_local = np.clip((frame.T @ sg.radial_vector) / r_local, -10.0, 10.0)
        norm_clear = float(np.clip((sg.wall_clearance - r_bot) / r_local, -10.0, 10.0))

        phase = 2.0 * math.pi * float(env.hemo.cfg.heart_rate_hz) * float(env.state.t if env.state is not None else 0.0)
        s_norm = float(np.clip(sg.s_arc / max(seg.length, 1e-9), 0.0, 1.0))
        dist_bif = max(seg.length - sg.s_arc, 0.0)
        dist_bif_10r = float(np.clip(dist_bif / (10.0 * r_local), 0.0, 10.0))
        log_dist_bif = float(np.clip(math.log10(max(dist_bif, 1e-6) / r_local), -5.0, 5.0))

        dean_kappa, dean_e_out = _interp_segment_dean(seg, sg.sub_idx)
        dean_local = np.clip(dean_kappa * r_local * (frame.T @ dean_e_out), -5.0, 5.0)
        rad_root_ratio = float(np.clip(r_local / self.root_radius, 0.0, 5.0))

        obs_inv = np.concatenate(
            [
                goal_local,
                v_flow_local,
                [log_flow],
                radial_local,
                [norm_clear, math.sin(phase), math.cos(phase), s_norm, dist_bif_10r, log_dist_bif],
                dean_local,
                [rad_root_ratio],
            ]
        ).astype(np.float32)

        rel_nodes = np.clip(((self.node_pos - sensed.pos[None, :]) @ frame) / self.length_scale, -10.0, 10.0)
        radii_norm = np.clip(self.node_radii / r_local, 0.0, 10.0)
        seg_flags = np.zeros(self.num_nodes, dtype=np.float32)
        seg_flags[self.node_to_idx[seg.u]] = -1.0
        seg_flags[self.node_to_idx[seg.v]] = 1.0

        node_x = np.zeros((self.max_nodes, INV_NODE_DIM), dtype=np.float32)
        node_x[: self.num_nodes, 0:3] = rel_nodes
        node_x[: self.num_nodes, 3] = radii_norm
        node_x[: self.num_nodes, 4] = self._node_on_path
        node_x[: self.num_nodes, 5] = self._is_target_tip
        node_x[: self.num_nodes, 6] = self._node_type
        node_x[: self.num_nodes, 7] = seg_flags

        depart_local = (self._edge_depart_world @ frame).astype(np.float32)
        edge_attr = np.concatenate([self._edge_static, depart_local], axis=1).astype(np.float32)
        robot_node_idx = np.asarray([self.node_to_idx[seg.v]], dtype=np.int64)

        return {
            "obs": obs_inv,
            "node_x": node_x,
            "edge_index": self.edge_index.copy(),
            "edge_attr": edge_attr,
            "robot_node_idx": robot_node_idx,
        }

    def local_to_world_action(self, action_local: np.ndarray) -> np.ndarray:
        """Transform a 3D action from the cached local vessel frame to world coordinates."""
        return (self._last_frame @ np.asarray(action_local, dtype=np.float64).reshape(3)).astype(np.float32)


class InvariantVascularGraphObsWrapper(gym.Wrapper):
    """SE(3)-equivariant local-frame observation & action wrapper for CardioNavEnv."""

    def __init__(
        self,
        env: CardioNavEnv,
        max_nodes: int | None = None,
        max_edges: int | None = None,
    ) -> None:
        super().__init__(env)
        self.builder = InvariantVascularGraphBuilder(env, max_nodes=max_nodes, max_edges=max_edges)
        n_nodes = self.builder.max_nodes
        n_edges = self.builder.max_edges
        self.observation_space = spaces.Dict(
            {
                "obs": spaces.Box(low=-10.0, high=10.0, shape=(INV_OBS_DIM,), dtype=np.float32),
                "node_x": spaces.Box(low=-10.0, high=10.0, shape=(n_nodes, INV_NODE_DIM), dtype=np.float32),
                "edge_index": spaces.Box(low=0, high=n_nodes - 1, shape=(2, n_edges), dtype=np.int64),
                "edge_attr": spaces.Box(low=-10.0, high=10.0, shape=(n_edges, INV_EDGE_DIM), dtype=np.float32),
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
        u_world = self.builder.local_to_world_action(action)
        obs, reward, terminated, truncated, info = self.env.step(u_world)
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
    frame_invariant: bool = False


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
            if cfg.frame_invariant:
                real_mask = (node_x[:, :, 3:4] > 0.0).to(h.dtype)
                h_pool = (h * real_mask).sum(dim=1) / real_mask.sum(dim=1).clamp(min=1.0)
            else:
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


def _plain_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    """
    Convert metadata to plain Python types. NumPy scalars (e.g. from np.mean) pickle as numpy
    globals, which `torch.load(weights_only=True)` refuses, so the checkpoint could not be reloaded.
    """
    import json

    return json.loads(json.dumps(meta, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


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
        "metadata": _plain_metadata(metadata or {}),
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
        frame_invariant: bool | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.name = name
        self.device = device
        self._model, self.cfg, self.metadata = load_gnn_ppo_checkpoint(self.checkpoint_path, device=device)
        self.frame_invariant = bool(
            self.metadata.get("frame_invariant", self.cfg.frame_invariant)
            if frame_invariant is None
            else frame_invariant
        )
        self._builder: VascularGraphBuilder | InvariantVascularGraphBuilder | None = None
        self._env: CardioNavEnv | None = None
        self._cached_ei: Any = None

    def reset(self, env: CardioNavEnv, target_tip: str) -> None:
        import torch

        self._env = env
        if self.frame_invariant:
            self._builder = InvariantVascularGraphBuilder(env)
        else:
            self._builder = VascularGraphBuilder(env)
        self._builder.update_for_episode(env, target_tip)
        self._cached_ei = torch.as_tensor(self._builder.edge_index, dtype=torch.long, device=self.device).unsqueeze(0)

    def act(self, obs: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        import torch

        assert self._builder is not None and self._env is not None, "Call reset() before act()."
        g = self._builder.build_dict(self._env, obs, info["sensed"])
        with torch.inference_mode():
            t_obs = torch.as_tensor(g["obs"], dtype=torch.float32, device=self.device).unsqueeze(0)
            t_nx = torch.as_tensor(g["node_x"], dtype=torch.float32, device=self.device).unsqueeze(0)
            t_ea = torch.as_tensor(g["edge_attr"], dtype=torch.float32, device=self.device).unsqueeze(0)
            t_rn = torch.as_tensor(g["robot_node_idx"], dtype=torch.long, device=self.device).unsqueeze(0)
            mean = self._model.act_deterministic(t_obs, t_nx, self._cached_ei, t_ea, t_rn).squeeze(0).cpu().numpy()
        if isinstance(self._builder, InvariantVascularGraphBuilder):
            mean = self._builder.local_to_world_action(mean)
        return project_unit_ball(mean).astype(np.float32)


GNNPolicyPlanner = GNNPPOPlanner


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


def _make_base_planner(spec: BasePlanner | str | None) -> BasePlanner:
    if spec is None or spec == "graph_guided":
        return GraphGuidedPlanner()
    if isinstance(spec, BasePlanner):
        return spec
    if spec == "curvature_aware":
        from cardio_env import planners as _planners

        cls = getattr(_planners, "CurvatureAwareGraphPlanner", None)
        if cls is None:
            raise ValueError("CurvatureAwareGraphPlanner is not available.")
        return cls()
    raise ValueError(f"Unknown residual base planner: {spec!r}")


class ResidualGNNPlanner(BasePlanner):
    """BasePlanner wrapper around a residual GNN-PPO policy + streamline base planner."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        name: str = "Residual GNN+PPO",
        device: str = "cpu",
        alpha: float | None = None,
        frame_invariant: bool | None = None,
        base_planner: BasePlanner | str | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.name = name
        self.device = device
        self._model, self.cfg, self.metadata = load_gnn_ppo_checkpoint(self.checkpoint_path, device=device)
        self._alpha = float(alpha if alpha is not None else self.metadata.get("alpha", 0.5))
        self.frame_invariant = bool(
            self.metadata.get("frame_invariant", self.cfg.frame_invariant)
            if frame_invariant is None
            else frame_invariant
        )
        base_spec = base_planner if base_planner is not None else self.metadata.get("base_planner", "graph_guided")
        self._base = _make_base_planner(base_spec)
        self._builder: VascularGraphBuilder | InvariantVascularGraphBuilder | None = None
        self._env: CardioNavEnv | None = None
        self._cached_ei: Any = None

    def reset(self, env: CardioNavEnv, target_tip: str) -> None:
        import torch

        self._env = env
        self._base.reset(env, target_tip)
        if self.frame_invariant:
            self._builder = InvariantVascularGraphBuilder(env)
        else:
            self._builder = VascularGraphBuilder(env)
        self._builder.update_for_episode(env, target_tip)
        self._cached_ei = torch.as_tensor(self._builder.edge_index, dtype=torch.long, device=self.device).unsqueeze(0)

    def act(self, obs: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        import torch

        assert self._builder is not None and self._env is not None, "Call reset() before act()."
        u_base = self._base.act(obs, info)
        g = self._builder.build_dict(self._env, obs, info["sensed"])
        with torch.inference_mode():
            t_obs = torch.as_tensor(g["obs"], dtype=torch.float32, device=self.device).unsqueeze(0)
            t_nx = torch.as_tensor(g["node_x"], dtype=torch.float32, device=self.device).unsqueeze(0)
            t_ea = torch.as_tensor(g["edge_attr"], dtype=torch.float32, device=self.device).unsqueeze(0)
            t_rn = torch.as_tensor(g["robot_node_idx"], dtype=torch.long, device=self.device).unsqueeze(0)
            delta_u = self._model.act_deterministic(t_obs, t_nx, self._cached_ei, t_ea, t_rn).squeeze(0).cpu().numpy()
        if isinstance(self._builder, InvariantVascularGraphBuilder):
            delta_u = self._builder.local_to_world_action(delta_u)
        return project_unit_ball(u_base + self._alpha * delta_u).astype(np.float32)


class MultiAnatomyCardioEnv(gym.Env):
    """
    Multi-patient SE(3)-invariant training environment sampling across training anatomies.

    Defaults to the procedural coronary tree plus all 7 held-in `PATIENT_TRAIN_MODELS`,
    strictly excluding `PATIENT_EVAL_MODELS`. Supports standalone or residual GNN-PPO modes.
    """

    def __init__(
        self,
        anatomies: tuple[str, ...] | None = None,
        seeds: tuple[int, ...] | None = TRAIN_SEEDS,
        flow_scale: float = 0.02,
        randomize_shifts: bool = False,
        frame_invariant: bool = True,
        residual_base: str | None = None,
        alpha: float = 0.5,
        max_nodes: int = 16,
        max_edges: int = 32,
        worker_seed: int = 0,
    ) -> None:
        from cardio_env.gym_env import CardioNavEnv

        super().__init__()
        self.anatomies: tuple[str, ...] = anatomies or (("procedural",) + PATIENT_TRAIN_MODELS)
        self._seeds = seeds
        self._flow_scale = float(flow_scale)
        self._randomize_shifts = bool(randomize_shifts)
        self.frame_invariant = bool(frame_invariant)
        self.residual_base = residual_base
        self.alpha = float(alpha)
        self.max_nodes = int(max_nodes)
        self.max_edges = int(max_edges)
        self._rng = np.random.default_rng(worker_seed)

        self._envs: dict[str, CardioNavEnv] = {}
        self._builders: dict[str, InvariantVascularGraphBuilder | VascularGraphBuilder] = {}
        cohort_dir = Path(__file__).resolve().parent.parent / "exported_assets" / "vmr_cohort"
        for anat in self.anatomies:
            if anat in ("procedural", "patient_vmr"):
                env_i = CardioNavEnv(anatomy=anat, load_trimesh=False)
            else:
                topo = cohort_dir / f"{anat}.json"
                if not topo.exists():
                    raise FileNotFoundError(f"Missing cohort topology for anatomy {anat!r}: {topo}")
                env_i = CardioNavEnv(topology_path=topo, load_trimesh=False)
            self._envs[anat] = env_i
            if self.frame_invariant:
                self._builders[anat] = InvariantVascularGraphBuilder(
                    env_i, max_nodes=self.max_nodes, max_edges=self.max_edges
                )
            else:
                self._builders[anat] = VascularGraphBuilder(env_i)

        obs_dim = INV_OBS_DIM if self.frame_invariant else 16
        node_dim = INV_NODE_DIM if self.frame_invariant else 6
        edge_dim = INV_EDGE_DIM if self.frame_invariant else 4
        n_nodes = self.max_nodes if self.frame_invariant else self._builders[self.anatomies[0]].num_nodes
        n_edges = self.max_edges if self.frame_invariant else self._builders[self.anatomies[0]].num_edges_bidir
        self.observation_space = spaces.Dict(
            {
                "obs": spaces.Box(low=-10.0, high=10.0, shape=(obs_dim,), dtype=np.float32),
                "node_x": spaces.Box(low=-10.0, high=10.0, shape=(n_nodes, node_dim), dtype=np.float32),
                "edge_index": spaces.Box(low=0, high=n_nodes - 1, shape=(2, n_edges), dtype=np.int64),
                "edge_attr": spaces.Box(low=-10.0, high=10.0, shape=(n_edges, edge_dim), dtype=np.float32),
                "robot_node_idx": spaces.Box(low=0, high=n_nodes - 1, shape=(1,), dtype=np.int64),
            }
        )
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

        self._base_planner: BasePlanner | None = _make_base_planner(residual_base) if residual_base is not None else None
        self.active_anatomy: str = self.anatomies[0]
        self.active_env: CardioNavEnv = self._envs[self.active_anatomy]
        self._last_obs: np.ndarray | None = None
        self._last_info: dict[str, Any] = {}

    def anatomy_env(self, anatomy: str) -> CardioNavEnv:
        """The underlying single-anatomy CardioNavEnv for `anatomy`."""
        return self._envs[anatomy]

    def target_pool(self, anatomy: str) -> tuple[str, ...]:
        """
        Outlets a training episode may target on `anatomy`.

        The procedural tree keeps its five named distal targets; patient trees use every distal
        outlet of their own topology (they reuse procedural tip names but may lack some, e.g.
        `om1_tip`, or add others, e.g. `d3_tip`).
        """
        env = self._envs[anatomy]
        if anatomy == "procedural":
            return tuple(env.DISTAL_TARGETS)
        return tuple(sorted(env.digital_env.outlet_nodes))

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
        opts = dict(options or {})
        anat = str(opts.pop("anatomy", self.anatomies[int(self._rng.integers(0, len(self.anatomies)))]))
        if anat not in self._envs:
            raise ValueError(f"Unknown anatomy {anat!r}; configured anatomies: {self.anatomies}")
        self.active_anatomy = anat
        env = self._envs[anat]
        self.active_env = env

        chosen_seed = (
            int(self._seeds[int(self._rng.integers(0, len(self._seeds)))])
            if (seed is None and self._seeds is not None)
            else seed
        )
        if "target_tip" not in opts:
            pool = self.target_pool(anat)
            opts["target_tip"] = str(pool[int(self._rng.integers(0, len(pool)))])
        if "shift_cfg" not in opts:
            opts["shift_cfg"] = self._sample_shift()

        obs, info = env.reset(seed=chosen_seed, options=opts)
        target_tip = str(info["target_tip"])
        builder = self._builders[anat]
        builder.update_for_episode(env, target_tip)
        if self._base_planner is not None:
            self._base_planner.reset(env, target_tip)
        self._last_obs = obs
        self._last_info = dict(info)
        g_obs = builder.build_dict(env, obs, info["sensed"])
        self._last_info["anatomy"] = anat
        return g_obs, self._last_info

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        assert self._last_obs is not None
        builder = self._builders[self.active_anatomy]
        a_in = np.asarray(action, dtype=np.float64).reshape(3)
        if isinstance(builder, InvariantVascularGraphBuilder):
            u_delta = builder.local_to_world_action(a_in)
        else:
            u_delta = a_in.astype(np.float32)

        if self._base_planner is not None:
            u_base = self._base_planner.act(self._last_obs, self._last_info)
            u_exec = project_unit_ball(u_base + self.alpha * np.asarray(u_delta, dtype=np.float64)).astype(np.float32)
        else:
            u_exec = np.asarray(u_delta, dtype=np.float32)

        obs, reward, terminated, truncated, info = self.active_env.step(u_exec)
        self._last_obs = obs
        self._last_info = dict(info)
        self._last_info["anatomy"] = self.active_anatomy
        g_obs = builder.build_dict(self.active_env, obs, info["sensed"])
        return g_obs, reward, terminated, truncated, self._last_info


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
