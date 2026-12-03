"""
planners.py (Phase 4: Classical Navigation Baselines)
====================================================
Implements controlled classical navigation planners for Cardio-Env 2.0:
  1. GradientOnlyPlanner       - Flow-blind straight-line target attraction
  2. FlowAwarePotentialPlanner - Local potential field (goal + flow + wall repulsion)
  3. GraphGuidedPlanner        - Vascular graph shortest-path + flow compensation
  4. RiskAwareGraphCBFPlanner  - Graph-informed nominal + closed-form CBF safety filter
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from cardio_env.gym_env import CardioNavEnv


def _normalize_force(force_n: np.ndarray, max_force_n: float) -> np.ndarray:
    """Scale force vector (N) to normalized action in unit ball [-1, 1]^3."""
    u = force_n / max(max_force_n, 1e-18)
    norm = float(np.linalg.norm(u))
    if norm > 1.0:
        u = u / norm
    return u.astype(np.float32)


class BasePlanner(ABC):
    """Unified interface for classical and learned planners."""

    name: str = "BasePlanner"

    @abstractmethod
    def reset(self, env: CardioNavEnv, target_tip: str) -> None:
        """Prepare planner state at the start of an episode."""

    @abstractmethod
    def act(self, obs: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        """Compute normalized 3D actuation command u in [-1, 1]^3."""


class GradientOnlyPlanner(BasePlanner):
    """Flow-blind chemotaxis/gradient baseline: thrusts directly toward goal_delta."""

    name = "Gradient-Only (Flow-Blind)"

    def reset(self, env: CardioNavEnv, target_tip: str) -> None:
        self._max_force = env.simulator.cfg.max_force_n

    def act(self, obs: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        goal_delta = obs[3:6].astype(np.float64)
        norm = float(np.linalg.norm(goal_delta))
        if norm < 1e-12:
            return np.zeros(3, dtype=np.float32)
        return (goal_delta / norm).astype(np.float32)


class FlowAwarePotentialPlanner(BasePlanner):
    """
    Local potential-field baseline without global vascular graph:
    combines goal attraction, cross-flow drift cancellation, and local wall repulsion.
    """

    name = "Flow-Aware Potential Field"

    def __init__(self, wall_gain: float = 0.85, cross_flow_gain: float = 0.65) -> None:
        self.wall_gain = wall_gain
        self.cross_flow_gain = cross_flow_gain
        self._gamma = 1.0
        self._max_force = 1.0

    def reset(self, env: CardioNavEnv, target_tip: str) -> None:
        self._gamma = env.simulator.stokes_drag_coeff
        self._max_force = env.simulator.cfg.max_force_n

    def act(self, obs: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        goal_delta = obs[3:6].astype(np.float64)
        v_flow = obs[6:9].astype(np.float64)
        radial_norm = obs[12:15].astype(np.float64)
        norm_clearance = float(obs[15])

        dist = float(np.linalg.norm(goal_delta))
        dir_goal = goal_delta / max(dist, 1e-12)

        # Cancel perpendicular blood drift relative to desired goal direction
        v_parallel = np.dot(v_flow, dir_goal) * dir_goal
        v_perp = v_flow - v_parallel
        f_flow_comp = -self.cross_flow_gain * self._gamma * v_perp

        # Local repulsive barrier when approaching vessel wall
        f_wall = np.zeros(3, dtype=np.float64)
        if norm_clearance < 0.35:
            r_norm_mag = float(np.linalg.norm(radial_norm))
            if r_norm_mag > 1e-9:
                strength = (0.35 - max(0.0, norm_clearance)) / 0.35
                f_wall = -self.wall_gain * strength * self._max_force * (radial_norm / r_norm_mag)

        f_total = dir_goal * self._max_force + f_flow_comp + f_wall
        return _normalize_force(f_total, self._max_force)


class GraphGuidedPlanner(BasePlanner):
    """
    Graph-informed classical planner: plans shortest topological path on G=(V, E)
    and tracks centerline waypoints using feedforward hemodynamic flow compensation.
    """

    name = "Graph-Guided (Dijkstra + FlowComp)"

    def __init__(
        self,
        lookahead_m: float = 0.0032,
        cruise_speed_m_s: float = 0.24,
        centering_gain: float = 0.25,
    ) -> None:
        self.lookahead_m = lookahead_m
        self.cruise_speed_m_s = cruise_speed_m_s
        self.centering_gain = centering_gain
        self._waypoints: np.ndarray = np.empty((0, 3))
        self._wp_idx: int = 0
        self._gamma: float = 1.0
        self._max_force: float = 1.0

    def reset(self, env: CardioNavEnv, target_tip: str) -> None:
        self._waypoints = env.digital_env.path_waypoints("root", target_tip, stride=1)
        if env.state is not None:
            dists = np.linalg.norm(self._waypoints - env.state.pos, axis=1)
            self._wp_idx = min(int(np.argmin(dists)) + 1, len(self._waypoints) - 1)
        else:
            self._wp_idx = 0
        self._gamma = env.simulator.stokes_drag_coeff
        self._max_force = env.simulator.cfg.max_force_n

    def _compute_nominal_force(self, obs: np.ndarray) -> np.ndarray:
        pos = obs[0:3].astype(np.float64)
        v_flow = obs[6:9].astype(np.float64)
        radial_norm = obs[12:15].astype(np.float64)

        # Anchor to closest remaining waypoint so flow never traps bot behind a passed point
        rem_dists = np.linalg.norm(self._waypoints[self._wp_idx:] - pos, axis=1)
        self._wp_idx += int(np.argmin(rem_dists))

        while (
            self._wp_idx < len(self._waypoints) - 1
            and float(np.linalg.norm(self._waypoints[self._wp_idx] - pos)) < self.lookahead_m
        ):
            self._wp_idx += 1

        target_pt = self._waypoints[self._wp_idx]
        to_wp = target_pt - pos
        dist = float(np.linalg.norm(to_wp))
        dir_wp = to_wp / max(dist, 1e-12)

        v_des = dir_wp * self.cruise_speed_m_s
        f_nom = self._gamma * (v_des - v_flow) - self.centering_gain * self._max_force * radial_norm
        return f_nom

    def act(self, obs: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        f_nom = self._compute_nominal_force(obs)
        return _normalize_force(f_nom, self._max_force)


class RiskAwareGraphCBFPlanner(GraphGuidedPlanner):
    """
    Risk-aware graph-informed planner: pairs Dijkstra centerline guidance and flow
    compensation with a closed-form Control Barrier Function (CBF) safety filter:
        h(x) = R_safe(s)^2 - ||r_perp||^2 >= 0
        a^T F <= b  =>  minimum-norm projection onto safe half-space
    """

    name = "Risk-Aware Graph + CBF"

    def __init__(
        self,
        lookahead_m: float = 0.0032,
        cruise_speed_m_s: float = 0.22,
        centering_gain: float = 0.35,
        cbf_margin_frac: float = 0.22,
        cbf_alpha: float = 12.0,
    ) -> None:
        super().__init__(
            lookahead_m=lookahead_m,
            cruise_speed_m_s=cruise_speed_m_s,
            centering_gain=centering_gain,
        )
        self.cbf_margin_frac = cbf_margin_frac
        self.cbf_alpha = cbf_alpha
        self._bot_radius = 5.0e-6

    def reset(self, env: CardioNavEnv, target_tip: str) -> None:
        super().reset(env, target_tip)
        self._bot_radius = env.simulator.cfg.radius_m

    def act(self, obs: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        f_nom = self._compute_nominal_force(obs)

        # Exact CBF constraint using local radius & sensed/local radial offset
        v_flow = obs[6:9].astype(np.float64)
        r_loc = float(info["local_radius"])
        r_perp = info["radial_vector"].astype(np.float64)

        r_safe = max(1e-6, r_loc * (1.0 - self.cbf_margin_frac) - self._bot_radius)
        h_val = (r_safe ** 2) - float(np.dot(r_perp, r_perp))

        # Half-space: r_perp^T F <= (gamma * alpha / 2) * h(x) - gamma * (r_perp^T v_flow)
        a_norm_sq = float(np.dot(r_perp, r_perp))
        if a_norm_sq > 1e-18:
            b = 0.5 * self._gamma * self.cbf_alpha * h_val - self._gamma * float(np.dot(r_perp, v_flow))
            violation = float(np.dot(r_perp, f_nom)) - b
            if violation > 0.0:
                f_nom = f_nom - (violation / a_norm_sq) * r_perp

        return _normalize_force(f_nom, self._max_force)
