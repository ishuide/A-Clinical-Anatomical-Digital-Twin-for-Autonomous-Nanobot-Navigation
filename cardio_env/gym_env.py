"""
gym_env.py (Phase 4: Gymnasium Environment for Cardio-Env 2.0)
==============================================================
Gymnasium wrapper around DigitalVascularEnv + HemodynamicField + MicrorobotSimulator.

Task: a catheter releases a magnetically steered microrobot in the left main coronary
artery; the controller must make it exit through the requested distal outlet. Episodes end
with one of four outcomes: "success", "wrong_outlet", "exited_inlet" or "timeout".

Features:
  - Control at imaging rate (default 50 Hz) with adaptive physics sub-stepping
  - Per-episode randomness that actually matters: catheter release position across the
    lumen and cardiac phase at release (Brownian motion alone is negligible at mm scale)
  - Controlled distribution shifts: viscosity, heart rate, pulsatility, flow level
    (rest ... balloon occlusion), actuation strength, localisation and flow-sensing noise
  - Normalised 16-D observation; ground truth and sensed quantities both in `info`
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from cardio_env.digital_env import DigitalVascularEnv, GeometryQuery
from cardio_env.physics import (
    HemodynamicConfig,
    HemodynamicField,
    MicrorobotConfig,
    MicrorobotSimulator,
    MicrorobotState,
)

OUTCOMES = ("running", "success", "wrong_outlet", "exited_inlet", "timeout")


@dataclass(frozen=True)
class DistributionShiftConfig:
    """Physiological, actuation and sensing conditions for one episode."""

    viscosity_scale: float = 1.0        # multiplier on nominal 3.5 mPa*s
    heart_rate_hz: float = 1.2          # cardiac frequency (0.8 - 2.2 Hz)
    pulsatility: float = 0.65           # Gamma amplitude of the coronary waveform
    flow_scale: float = 1.0             # 1 = resting flow; ~0.02 = proximal balloon occlusion
    actuation_scale: float = 1.0        # multiplier on F_max (field gradient reaching the robot)
    position_noise_std_m: float = 0.0   # per-axis localisation noise (imaging), metres
    flow_sense_noise_frac: float = 0.0  # per-axis flow-sensing noise as fraction of |v_flow|

    def __post_init__(self) -> None:
        for f in dataclasses.fields(self):
            if not math.isfinite(getattr(self, f.name)):
                raise ValueError(f"{f.name} must be finite, got {getattr(self, f.name)}")
        for name in ("viscosity_scale", "heart_rate_hz", "flow_scale"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        for name in ("pulsatility", "actuation_scale", "position_noise_std_m", "flow_sense_noise_frac"):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be non-negative, got {getattr(self, name)}")


@dataclass(frozen=True, eq=False)
class SensedState:
    """What a controller can observe: localisation and flow sensing include noise."""

    pos: np.ndarray
    goal_delta: np.ndarray
    v_flow: np.ndarray
    geom: GeometryQuery

    def __eq__(self, other: object) -> bool:
        """Value equality that compares array fields element-wise (needed for env determinism checks)."""
        if not isinstance(other, SensedState):
            return NotImplemented
        if not all(np.array_equal(a, b) for a, b in ((self.pos, other.pos), (self.goal_delta, other.goal_delta), (self.v_flow, other.v_flow))):
            return False
        for f in dataclasses.fields(GeometryQuery):
            a, b = getattr(self.geom, f.name), getattr(other.geom, f.name)
            if not (np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b):
                return False
        return True

    __hash__ = None  # type: ignore[assignment]

    @property
    def radial_vector(self) -> np.ndarray:
        return self.geom.radial_vector

    @property
    def local_radius(self) -> float:
        return self.geom.local_radius


class CardioNavEnv(gym.Env):
    """Continuous-action 3D microrobot navigation inside the epicardial coronary tree."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    DISTAL_TARGETS = ("lad_dist_tip", "d1_tip", "d2_tip", "lcx_dist_tip", "om1_tip")
    LENGTH_SCALE_M = 0.05     # observation length unit (tree spans ~7 cm)
    OBS_DIM = 16

    def __init__(
        self,
        assets_dir: str | Path | None = None,
        target_tip: str | None = "lad_dist_tip",
        dt: float = 2.0e-2,
        max_time_s: float = 30.0,
        max_steps: int | None = None,
        goal_tol_m: float = 1.5e-3,
        safety_margin_frac: float = 0.20,
        release_radial_jitter: float = 0.5,
        randomize_cardiac_phase: bool = True,
        robot_cfg: MicrorobotConfig | None = None,
        shift_cfg: DistributionShiftConfig | None = None,
        load_trimesh: bool = False,
        render_mode: str | None = None,
        anatomy: str = "procedural",
        topology_path: str | Path | None = None,
        clinical_realism: bool = False,
    ) -> None:
        super().__init__()
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Unsupported render_mode '{render_mode}'. Supported: {self.metadata['render_modes']}"
            )
        if not (math.isfinite(dt) and dt > 0.0):
            raise ValueError(f"dt must be positive and finite, got {dt}")
        if not (math.isfinite(max_time_s) and max_time_s > 0.0):
            raise ValueError(f"max_time_s must be positive and finite, got {max_time_s}")
        if max_steps is not None and int(max_steps) <= 0:
            raise ValueError(f"max_steps must be a positive integer, got {max_steps}")
        if not (math.isfinite(goal_tol_m) and goal_tol_m > 0.0):
            raise ValueError(f"goal_tol_m must be positive and finite, got {goal_tol_m}")
        if not 0.0 <= release_radial_jitter < 1.0:
            raise ValueError(f"release_radial_jitter must be in [0, 1), got {release_radial_jitter}")
        self.render_mode = render_mode
        self.assets_dir = (
            Path(assets_dir)
            if assets_dir is not None
            else Path(__file__).resolve().parent.parent / "exported_assets"
        )
        self.default_target_tip = target_tip
        self.dt = float(dt)
        self.max_steps = int(max_steps) if max_steps is not None else int(math.ceil(max_time_s / self.dt))
        self.goal_tol_m = float(goal_tol_m)
        self.safety_margin_frac = float(safety_margin_frac)
        self.release_radial_jitter = float(release_radial_jitter)
        self.randomize_cardiac_phase = bool(randomize_cardiac_phase)
        self.clinical_realism = bool(clinical_realism)
        self.load_trimesh = bool(load_trimesh or self.clinical_realism)

        self.base_viscosity = 0.0040 if self.clinical_realism else 0.0035
        base_robot_cfg = robot_cfg or MicrorobotConfig()
        if self.clinical_realism and robot_cfg is None:
            base_robot_cfg = dataclasses.replace(base_robot_cfg, enforce_mesh_containment=True)
        self.robot_cfg = base_robot_cfg
        self.default_shift_cfg = shift_cfg or DistributionShiftConfig()
        self.shift_cfg = self.default_shift_cfg

        self.digital_env = DigitalVascularEnv(
            assets_dir=self.assets_dir,
            blood_viscosity=self.base_viscosity * self.shift_cfg.viscosity_scale,
            load_trimesh=self.load_trimesh,
            anatomy=anatomy,
            topology_path=topology_path,
            inflow_mode="clinical_realistic" if self.clinical_realism else "legacy",
        )
        self.base_inlet_speed = self.digital_env.inlet_mean_speed
        node_pos = np.asarray([d["pos"] for _, d in self.digital_env.graph.nodes(data=True)])
        self._obs_center = 0.5 * (node_pos.min(axis=0) + node_pos.max(axis=0))
        self._apply_shift(self.shift_cfg)

        # Normalised 3D actuation command u in the unit ball -> F = u * F_max
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        # [pos(3), goal_delta(3), tangent(3), log10(|v_flow|/v_self)(1), radial/R(3),
        #  clearance/R(1), sin_phi(1), cos_phi(1)] -- all computed from *sensed* state
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(self.OBS_DIM,), dtype=np.float32)

        self.target_tip: str = target_tip or self.DISTAL_TARGETS[0]
        self.goal_pos: np.ndarray = np.zeros(3, dtype=np.float64)
        self.state: MicrorobotState | None = None
        self.step_count: int = 0
        self.t0: float = 0.0
        self.prev_geodesic: float = 0.0
        self.total_path_length: float = 0.0
        self.start_pos: np.ndarray = np.zeros(3, dtype=np.float64)
        self.contact_steps: int = 0
        self.contact_events: int = 0
        self.min_clearance_m: float = float("inf")
        self._goal_wp: np.ndarray = np.empty((0, 3))
        self._goal_cum_s: np.ndarray = np.empty(0)
        self._trace_pts: list[np.ndarray] = []
        self._last_sensed: SensedState | None = None

    # ------------------------------------------------------------------ configuration
    def _apply_shift(self, shift: DistributionShiftConfig) -> None:
        """Apply physiological/actuation/sensing shift without reloading STL/JSON from disk."""
        self.shift_cfg = shift
        self.digital_env.set_hydraulics(
            blood_viscosity=self.base_viscosity * shift.viscosity_scale,
            inlet_mean_speed=self.base_inlet_speed * shift.flow_scale,
        )
        hemo_cfg = HemodynamicConfig(
            heart_rate_hz=shift.heart_rate_hz,
            pulsatility=shift.pulsatility,
            waveform="coronary_diastolic",
        )
        self.hemo = HemodynamicField(self.digital_env, hemo_cfg)
        if self.clinical_realism:
            from .clinical_bc import (
                HUMAN_CORONARY_COMPLIANCE_CAD_PER_PA,
                HUMAN_CORONARY_COMPLIANCE_HEALTHY_PER_PA,
                ClinicalCoronaryLPN,
            )

            mid = self.digital_env._model_id_from_topology() or ""
            comp = (
                HUMAN_CORONARY_COMPLIANCE_CAD_PER_PA
                if ("_CAD" in mid or "_SVGD" in mid)
                else HUMAN_CORONARY_COMPLIANCE_HEALTHY_PER_PA
            )
            self.hemo.network = ClinicalCoronaryLPN(
                self.hemo, compliance=comp, flow_scale=shift.flow_scale
            )
            self.hemo.network.sync_env_mean_flows(self.digital_env)
            self.hemo.moving_walls = True
        elif getattr(self, "network_enabled", False):
            from .network import PulseNetwork
            self.hemo.network = PulseNetwork(self.hemo)
            self.hemo.moving_walls = getattr(self, "moving_walls", False)
        eff_cfg = dataclasses.replace(
            self.robot_cfg, max_force_n=self.robot_cfg.force_limit_n * shift.actuation_scale
        )
        self.simulator = MicrorobotSimulator(self.digital_env, self.hemo, eff_cfg)

    @property
    def sensor_spec(self) -> dict[str, float]:
        """Noise levels a controller designer is assumed to know (sensor datasheet)."""
        return {
            "position_noise_std_m": self.shift_cfg.position_noise_std_m,
            "flow_sense_noise_frac": self.shift_cfg.flow_sense_noise_frac,
        }

    # ------------------------------------------------------------------ helpers
    def _remaining_geodesic(self, pos: np.ndarray) -> float:
        """Remaining centreline arc length to the goal along the target path."""
        p0, p1 = self._goal_wp[:-1], self._goal_wp[1:]
        vec = p1 - p0
        len_sq = np.maximum(np.sum(vec**2, axis=1), 1e-18)
        t = np.clip(np.sum((pos[None, :] - p0) * vec, axis=1) / len_sq, 0.0, 1.0)
        proj = p0 + t[:, None] * vec
        best = int(np.argmin(np.sum((pos[None, :] - proj) ** 2, axis=1)))
        seg_len = math.sqrt(float(len_sq[best]))
        s = float(self._goal_cum_s[best] + t[best] * seg_len)
        return max(0.0, float(self._goal_cum_s[-1]) - s)

    def _sense(self) -> SensedState:
        """Noisy measurement of the robot state. Never aliases simulator-owned arrays."""
        assert self.state is not None
        pos = self.state.pos.copy()
        if self.shift_cfg.position_noise_std_m > 0.0:
            pos = pos + self.np_random.normal(0.0, self.shift_cfg.position_noise_std_m, size=3)
        geom = self.hemo.geometry_at(pos, self.state.t)
        v_flow, _, _ = self.hemo.evaluate(pos, self.state.t, geom=geom)
        if self.shift_cfg.flow_sense_noise_frac > 0.0:
            sigma = self.shift_cfg.flow_sense_noise_frac * float(np.linalg.norm(v_flow))
            v_flow = v_flow + self.np_random.normal(0.0, sigma, size=3)
        return SensedState(pos=pos, goal_delta=self.goal_pos - pos, v_flow=v_flow, geom=geom)

    def _classify(self, geom: GeometryQuery) -> str:
        """Classify the current position into an episode outcome (or 'running')."""
        assert self.state is not None
        seg = self.digital_env.segments[geom.segment_id]
        outlet = self.digital_env.terminal_outlet_of(geom.segment_id)
        # Branch identity first: a robot near the goal tip but inside a neighbouring vessel
        # (possible where two tips lie within goal_tol_m of each other) has not succeeded.
        if outlet is not None:
            if outlet == self.target_tip and float(np.linalg.norm(self.goal_pos - self.state.pos)) <= self.goal_tol_m:
                return "success"
            if geom.s_arc >= seg.length - self.goal_tol_m:
                return "success" if outlet == self.target_tip else "wrong_outlet"
        if geom.segment_id == self.digital_env.inlet_segment_id():
            # Signed crossing of the ostium plane: upstream of it means the robot left the tree
            inlet = self.digital_env.segments[geom.segment_id]
            if float(np.dot(self.state.pos - inlet.centerline[0], inlet.tangents[0])) < 0.0:
                return "exited_inlet"
        return "running"

    def _get_obs_and_info(self, action_norm: float = 0.0) -> tuple[np.ndarray, dict[str, Any]]:
        assert self.state is not None
        g = self.state.last_geom or self.digital_env.query_geometry(self.state.pos)
        v_flow_true, _, _ = self.hemo.evaluate(self.state.pos, self.state.t, geom=g)
        sensed = self._sense()
        self._last_sensed = sensed
        sg = sensed.geom

        r_bot = self.simulator.cfg.radius_m
        flow_ratio = max(float(np.linalg.norm(sensed.v_flow)), 1e-9) / max(self.simulator.max_self_speed, 1e-12)
        phase = 2.0 * math.pi * self.hemo.cfg.heart_rate_hz * self.state.t
        obs = np.concatenate([
            (sensed.pos - self._obs_center) / self.LENGTH_SCALE_M,
            sensed.goal_delta / self.LENGTH_SCALE_M,
            sg.tangent,
            [math.log10(flow_ratio)],
            sg.radial_vector / max(sg.local_radius, 1e-9),
            [(sg.wall_clearance - r_bot) / max(sg.local_radius, 1e-9), math.sin(phase), math.cos(phase)],
        ])
        obs = np.clip(obs, -10.0, 10.0).astype(np.float32)

        info = {
            "t": self.state.t - self.t0,
            "step": self.step_count,
            "target_tip": self.target_tip,
            "segment_id": g.segment_id,
            "pos": self.state.pos.copy(),
            "goal_pos": self.goal_pos.copy(),
            "dist_to_goal": float(np.linalg.norm(self.goal_pos - self.state.pos)),
            "geodesic_to_goal": self._remaining_geodesic(self.state.pos),
            "v_flow": v_flow_true.copy(),
            "local_radius": g.local_radius,
            "radial_vector": g.radial_vector.copy(),
            "wall_clearance_m": self.state.wall_clearance_m,
            "norm_clearance": float((g.wall_clearance - r_bot) / max(g.local_radius, 1e-9)),
            "pressure_mmhg": self.state.pressure_mmhg,
            "reynolds_number": self.state.reynolds_number,
            "collided": self.state.collided,
            "contact_steps": self.contact_steps,
            "contact_events": self.contact_events,
            "min_clearance_m": self.min_clearance_m,
            "total_path_length": self.total_path_length,
            "action_effort": action_norm,
            "sensed": sensed,
            "sensor_spec": self.sensor_spec,
        }
        return obs, info

    # ------------------------------------------------------------------ gym API
    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        opts = options or {}

        req_shift = opts.get("shift_cfg")
        active_shift = req_shift if isinstance(req_shift, DistributionShiftConfig) else self.default_shift_cfg
        self._apply_shift(active_shift)
        self.simulator.rng = np.random.default_rng(int(self.np_random.integers(0, 2**31 - 1)))

        requested_tip = opts.get("target_tip", self.default_target_tip)
        if requested_tip is None:
            outlets = set(self.digital_env.outlet_nodes)
            pool = [t for t in self.DISTAL_TARGETS if t in outlets] or sorted(outlets)
            self.target_tip = pool[int(self.np_random.integers(0, len(pool)))]
        else:
            self.target_tip = str(requested_tip)
        if self.target_tip not in self.digital_env.outlet_nodes:
            raise ValueError(f"target_tip '{self.target_tip}' is not an outlet node")
        self.goal_pos = self.digital_env.graph.nodes[self.target_tip]["pos"].copy()
        self._goal_wp = self.digital_env.path_waypoints("root", self.target_tip, stride=1)
        self._goal_cum_s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(self._goal_wp, axis=0), axis=1))])

        # Catheter release: uniform over a disk of radius jitter * R in the release cross-section
        seg_id = str(opts.get("release_segment", self.digital_env.inlet_segment_id()))
        if seg_id not in self.digital_env.segments:
            raise ValueError(f"release_segment '{seg_id}' is not a vessel segment")
        seg = self.digital_env.segments[seg_id]
        # Default: a few vertices downstream of the ostium, clamped for short centrelines.
        # An explicitly requested index is validated, never clamped.
        idx = int(opts["release_index"]) if "release_index" in opts else min(4, (len(seg.centerline) - 1) // 2)
        if not 0 <= idx < len(seg.centerline):
            raise ValueError(f"release_index must be in [0, {len(seg.centerline) - 1}], got {idx}")
        jitter = float(opts.get("release_radial_jitter", self.release_radial_jitter))
        if not 0.0 <= jitter < 1.0:
            raise ValueError(f"release_radial_jitter must be in [0, 1), got {jitter}")
        base = seg.centerline[idx].copy()
        if jitter > 0.0:
            tan = seg.vertex_tangents[idx] if seg.vertex_tangents is not None else seg.tangents[min(idx, len(seg.tangents) - 1)]
            helper = np.array([1.0, 0.0, 0.0]) if abs(tan[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            e1 = np.cross(tan, helper)
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(tan, e1)
            ang = float(self.np_random.uniform(0.0, 2.0 * math.pi))
            rho = jitter * math.sqrt(float(self.np_random.uniform(0.0, 1.0)))
            base = base + rho * seg.local_radii[idx] * (math.cos(ang) * e1 + math.sin(ang) * e2)

        self.t0 = (
            float(self.np_random.uniform(0.0, 1.0 / self.hemo.cfg.heart_rate_hz))
            if self.randomize_cardiac_phase
            else 0.0
        )
        self.state = self.simulator.create_state(base, t=self.t0)
        self.start_pos = self.state.pos.copy()
        self.step_count = 0
        self.prev_geodesic = self._remaining_geodesic(self.state.pos)
        self.total_path_length = 0.0
        self.contact_steps = 0  # counts control steps only, so contact_steps <= step_count
        self.contact_events = int(self.state.collided)  # a release onto the wall still counts
        self.min_clearance_m = self.state.wall_clearance_m
        self._trace_pts = [self.state.pos.copy()] if self.render_mode == "rgb_array" else []

        obs, info = self._get_obs_and_info()
        info["outcome"] = "running"
        return obs, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert self.state is not None, "Call reset() before step()."
        act = np.asarray(action, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(act)):
            raise ValueError(f"action must be finite, got {act}")
        act_norm = float(np.linalg.norm(act))
        if act_norm > 1.0:
            act = act / act_norm
            act_norm = 1.0

        prev_pos = self.state.pos.copy()
        next_state, f_applied, _, _ = self.simulator.advance(self.state, act * self.simulator.cfg.force_limit_n, self.dt)
        self.state = next_state
        self.step_count += 1
        if self.render_mode == "rgb_array":
            self._trace_pts.append(next_state.pos.copy())

        self.total_path_length += float(np.linalg.norm(next_state.pos - prev_pos))
        if next_state.collided:
            self.contact_steps += 1
        self.contact_events += next_state.contact_onsets
        self.min_clearance_m = min(self.min_clearance_m, next_state.min_clearance_m)

        geom = next_state.last_geom or self.digital_env.query_geometry(next_state.pos)
        geodesic = self._remaining_geodesic(next_state.pos)
        progress = self.prev_geodesic - geodesic
        self.prev_geodesic = geodesic

        # Reward: geodesic progress (1 per mm) - effort - wall proximity risk - contact
        norm_clear = (geom.wall_clearance - self.simulator.cfg.radius_m) / max(geom.local_radius, 1e-9)
        risk_penalty = 0.0
        if norm_clear < self.safety_margin_frac:
            deficit = (self.safety_margin_frac - max(0.0, norm_clear)) / max(self.safety_margin_frac, 1e-6)
            risk_penalty = 0.15 * deficit**2
        contact_penalty = 1.0 if next_state.collided else 0.0
        effort_penalty = 0.01 * (float(np.linalg.norm(f_applied)) / max(self.simulator.cfg.force_limit_n, 1e-30)) ** 2
        reward = progress * 1000.0 - effort_penalty - risk_penalty - contact_penalty

        outcome = self._classify(geom)
        if outcome == "success":
            reward += 50.0
        elif outcome in ("wrong_outlet", "exited_inlet"):
            reward -= 20.0
        terminated = outcome != "running"
        truncated = (not terminated) and self.step_count >= self.max_steps
        if truncated:
            outcome = "timeout"

        obs, info = self._get_obs_and_info(action_norm=act_norm)
        info["outcome"] = outcome
        info["reached_goal"] = outcome == "success"
        info["risk_penalty"] = risk_penalty
        return obs, float(reward), bool(terminated), bool(truncated), info

    def render(self) -> np.ndarray | None:
        """Render an off-screen RGB array when render_mode == 'rgb_array'."""
        if self.render_mode is None:
            return None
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


gym.register(id="CardioNav-v0", entry_point="cardio_env.gym_env:CardioNavEnv")
