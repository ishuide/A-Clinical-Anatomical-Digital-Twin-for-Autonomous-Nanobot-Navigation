"""
gym_env.py (Phase 4: Gymnasium Environment for Cardio-Env 2.0)
==============================================================
Standard Gymnasium (>=0.29) wrapper around Phase 2 DigitalVascularEnv and
Phase 3 HemodynamicField + MicrorobotSimulator.

Supports:
  - Deterministic seeding and randomized or targeted distal coronary goals
  - Controlled physiological & sensing distribution shifts (viscosity, heart rate,
    pulsatility, Brownian scale, observation gradient noise)
  - Risk-aware reward shaping and rich telemetry in `info`
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from cardio_env.digital_env import DigitalVascularEnv
from cardio_env.physics import (
    HemodynamicConfig,
    HemodynamicField,
    MicrorobotConfig,
    MicrorobotSimulator,
    MicrorobotState,
)


@dataclass
class DistributionShiftConfig:
    """Physiological & environmental uncertainty parameters for robustness benchmarking."""

    viscosity_scale: float = 1.0        # multiplier on nominal 3.5 mPa*s
    heart_rate_hz: float = 1.2          # cardiac frequency (0.8 - 2.2 Hz)
    pulsatility: float = 0.65           # Gamma amplitude
    brownian_scale: float = 1.0         # multiplier on thermal noise std
    flow_sense_noise_std: float = 0.0   # m/s additive noise on sensed flow velocity
    goal_noise_std: float = 0.0         # m additive noise on sensed goal delta


class CardioNavEnv(gym.Env):
    """
    Continuous-action 3D microrobot navigation environment inside the epicardial
    coronary arterial tree.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    DISTAL_TARGETS = ("lad_dist_tip", "d1_tip", "d2_tip", "lcx_dist_tip", "om1_tip")

    def __init__(
        self,
        assets_dir: str | Path | None = None,
        target_tip: str | None = "lad_dist_tip",
        dt: float = 2.0e-3,
        max_steps: int = 500,
        goal_tol_m: float = 1.5e-3,
        safety_margin_frac: float = 0.20,
        robot_cfg: MicrorobotConfig | None = None,
        shift_cfg: DistributionShiftConfig | None = None,
        load_trimesh: bool = False,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Unsupported render_mode '{render_mode}'. Supported: {self.metadata['render_modes']}"
            )
        self.render_mode = render_mode
        self.assets_dir = (
            Path(assets_dir)
            if assets_dir is not None
            else Path(__file__).resolve().parent.parent / "exported_assets"
        )
        self.default_target_tip = target_tip
        self.dt = float(dt)
        self.max_steps = int(max_steps)
        self.goal_tol_m = float(goal_tol_m)
        self.safety_margin_frac = float(safety_margin_frac)
        self.load_trimesh = load_trimesh

        self.base_viscosity = 0.0035
        self.robot_cfg = robot_cfg or MicrorobotConfig()
        self.default_shift_cfg = shift_cfg or DistributionShiftConfig()
        self.shift_cfg = self.default_shift_cfg

        # Build digital env once; shift overrides update parameters in-place
        self.digital_env = DigitalVascularEnv(
            assets_dir=self.assets_dir,
            blood_viscosity=self.base_viscosity * self.shift_cfg.viscosity_scale,
            load_trimesh=self.load_trimesh,
        )
        self._apply_shift(self.shift_cfg)

        # Normalized 3D actuation force u in [-1, 1]^3 -> clipped to ||F|| <= F_max
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

        # 18-D observation vector:
        # [pos(3), goal_delta(3), v_flow(3), tangent(3), radial_norm(3), norm_clearance(1), sin_phi(1), cos_phi(1)]
        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(18,), dtype=np.float32
        )

        self.target_tip: str = target_tip or self.DISTAL_TARGETS[0]
        self.goal_pos: np.ndarray = np.zeros(3, dtype=np.float64)
        self.state: MicrorobotState | None = None
        self.step_count: int = 0
        self.prev_dist: float = 0.0
        self.total_path_length: float = 0.0
        self.start_pos: np.ndarray = np.zeros(3, dtype=np.float64)
        self.collision_count: int = 0
        self.min_clearance_m: float = float("inf")
        self._trace_pts: list[np.ndarray] = []

    def _apply_shift(self, shift: DistributionShiftConfig) -> None:
        """Apply physiological & sensing shift config without reloading STL/JSON from disk."""
        self.shift_cfg = shift
        self.digital_env.set_blood_viscosity(self.base_viscosity * shift.viscosity_scale)
        hemo_cfg = HemodynamicConfig(
            heart_rate_hz=shift.heart_rate_hz,
            pulsatility=shift.pulsatility,
            waveform="coronary_diastolic",
        )
        self.hemo = HemodynamicField(self.digital_env, hemo_cfg)

        # Preserve configured robot geometry/force while allowing Brownian scaling
        eff_cfg = MicrorobotConfig(
            radius_m=self.robot_cfg.radius_m,
            density_kg_m3=self.robot_cfg.density_kg_m3,
            temperature_k=self.robot_cfg.temperature_k * (shift.brownian_scale ** 2),
            max_force_n=self.robot_cfg.max_force_n,
            enable_brownian=self.robot_cfg.enable_brownian and shift.brownian_scale > 0.0,
            wall_margin_m=self.robot_cfg.wall_margin_m,
            seed=self.robot_cfg.seed,
        )
        self.simulator = MicrorobotSimulator(self.digital_env, self.hemo, eff_cfg)

    def _get_obs_and_info(
        self,
        geom=None,
        v_flow: np.ndarray | None = None,
        action_norm: float = 0.0,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        assert self.state is not None
        g = geom or self.digital_env.query_geometry(self.state.pos)
        if v_flow is None:
            v_flow, _, _ = self.hemo.evaluate(self.state.pos, self.state.t, geom=g)

        goal_delta = self.goal_pos - self.state.pos
        v_flow_sensed = v_flow.copy()
        if self.shift_cfg.flow_sense_noise_std > 0.0:
            v_flow_sensed += self.np_random.normal(0.0, self.shift_cfg.flow_sense_noise_std, size=3)
        if self.shift_cfg.goal_noise_std > 0.0:
            goal_delta = goal_delta + self.np_random.normal(0.0, self.shift_cfg.goal_noise_std, size=3)

        radial_norm = g.radial_vector / max(g.local_radius, 1e-9)
        norm_clearance = (g.wall_clearance - self.simulator.cfg.radius_m) / max(g.local_radius, 1e-9)
        phase = 2.0 * math.pi * self.hemo.cfg.heart_rate_hz * self.state.t

        obs = np.concatenate([
            self.state.pos,
            goal_delta,
            v_flow_sensed,
            g.tangent,
            radial_norm,
            np.array([norm_clearance, math.sin(phase), math.cos(phase)], dtype=np.float64),
        ]).astype(np.float32)

        dist_to_goal = float(np.linalg.norm(self.goal_pos - self.state.pos))
        info = {
            "t": self.state.t,
            "step": self.step_count,
            "target_tip": self.target_tip,
            "segment_id": g.segment_id,
            "pos": self.state.pos.copy(),
            "goal_pos": self.goal_pos.copy(),
            "dist_to_goal": dist_to_goal,
            "v_flow": v_flow.copy(),
            "local_radius": g.local_radius,
            "centerline_point": g.centerline_point.copy(),
            "radial_vector": g.radial_vector.copy(),
            "radial_distance": g.radial_distance,
            "wall_clearance_m": self.state.wall_clearance_m,
            "norm_clearance": float(norm_clearance),
            "pressure_mmhg": self.state.pressure_mmhg,
            "reynolds_number": self.state.reynolds_number,
            "collided": self.state.collided,
            "collision_count": self.collision_count,
            "min_clearance_m": self.min_clearance_m,
            "total_path_length": self.total_path_length,
            "action_effort": action_norm,
        }
        return obs, info

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        opts = options or {}

        # Apply per-episode distribution shift override without mutating default_shift_cfg
        req_shift = opts.get("shift_cfg")
        active_shift = (
            req_shift if isinstance(req_shift, DistributionShiftConfig) else self.default_shift_cfg
        )
        self._apply_shift(active_shift)

        # Synchronize simulator RNG with Gymnasium's seeded np_random
        sim_seed = int(self.np_random.integers(0, 2**31 - 1))
        self.simulator.rng = np.random.default_rng(sim_seed)

        # Choose target distal tip
        requested_tip = opts.get("target_tip", self.default_target_tip)
        if requested_tip is None:
            idx = int(self.np_random.integers(0, len(self.DISTAL_TARGETS)))
            self.target_tip = self.DISTAL_TARGETS[idx]
        else:
            self.target_tip = str(requested_tip)
        self.goal_pos = self.digital_env.graph.nodes[self.target_tip]["pos"].copy()

        # Start inside LMCA slightly downstream from ostium
        lmca_cl = self.digital_env.segments["LMCA"].centerline
        base_start = lmca_cl[4].copy()
        jitter_scale = float(opts.get("start_jitter_m", 0.0))
        if jitter_scale > 0.0:
            base_start += self.np_random.normal(0.0, jitter_scale, size=3)

        self.state = self.simulator.create_state(base_start, t=0.0)
        self.start_pos = self.state.pos.copy()
        self.step_count = 0
        self.prev_dist = float(np.linalg.norm(self.goal_pos - self.state.pos))
        self.total_path_length = 0.0
        self.collision_count = int(self.state.collided)
        self.min_clearance_m = self.state.wall_clearance_m
        self._trace_pts = [self.state.pos.copy()] if self.render_mode == "rgb_array" else []

        return self._get_obs_and_info(geom=self.state.last_geom)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert self.state is not None, "Call reset() before step()."
        act = np.asarray(action, dtype=np.float64).reshape(3)
        act_norm = float(np.linalg.norm(act))
        if act_norm > 1.0:
            act = act / act_norm
            act_norm = 1.0

        f_cmd = act * self.simulator.cfg.max_force_n
        prev_pos = self.state.pos.copy()

        next_state, f_applied, v_flow, _ = self.simulator.step(self.state, f_cmd, self.dt)
        self.state = next_state
        self.step_count += 1
        if self.render_mode == "rgb_array":
            self._trace_pts.append(next_state.pos.copy())

        step_dist = float(np.linalg.norm(next_state.pos - prev_pos))
        self.total_path_length += step_dist
        if next_state.collided:
            self.collision_count += 1
        self.min_clearance_m = min(self.min_clearance_m, next_state.wall_clearance_m)

        geom = next_state.last_geom or self.digital_env.query_geometry(next_state.pos)
        dist_to_goal = float(np.linalg.norm(self.goal_pos - next_state.pos))
        progress = self.prev_dist - dist_to_goal
        self.prev_dist = dist_to_goal

        # Risk-aware reward: progress + efficiency - wall proximity risk - collision penalty
        norm_clear = (geom.wall_clearance - self.simulator.cfg.radius_m) / max(geom.local_radius, 1e-9)
        risk_penalty = 0.0
        if norm_clear < self.safety_margin_frac:
            deficit = (self.safety_margin_frac - max(0.0, norm_clear)) / max(self.safety_margin_frac, 1e-6)
            risk_penalty = 0.15 * (deficit ** 2)

        collision_penalty = 1.0 if next_state.collided else 0.0
        effort_penalty = 0.01 * (float(np.linalg.norm(f_applied)) / max(self.simulator.cfg.max_force_n, 1e-18)) ** 2
        reward = (progress * 1000.0) - effort_penalty - risk_penalty - collision_penalty

        reached = dist_to_goal <= self.goal_tol_m
        if reached:
            reward += 50.0

        terminated = bool(reached)
        truncated = bool((not reached) and (self.step_count >= self.max_steps))

        obs, info = self._get_obs_and_info(geom=geom, v_flow=v_flow, action_norm=act_norm)
        info["reached_goal"] = reached
        info["risk_penalty"] = risk_penalty
        return obs, float(reward), terminated, truncated, info

    def render(self) -> np.ndarray | None:
        """Render an off-screen RGB array when render_mode == 'rgb_array'."""
        if self.render_mode is None:
            return None
        if self.render_mode != "rgb_array":
            raise ValueError(f"Unsupported render_mode '{self.render_mode}'")

        from cardio_env.viz import render_coronary_snapshot

        traj = np.asarray(self._trace_pts) if len(self._trace_pts) >= 2 else None
        return render_coronary_snapshot(
            self.digital_env,
            bot_pos=self.state.pos if self.state is not None else None,
            goal_pos=self.goal_pos if self.state is not None else None,
            trajectory=traj,
        )

    def close(self) -> None:
        """Release trace state on environment close."""
        self._trace_pts.clear()
