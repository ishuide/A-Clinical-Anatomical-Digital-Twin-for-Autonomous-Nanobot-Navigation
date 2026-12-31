"""Prospective release designs and reduced-order receding-horizon control."""

import math

import numpy as np

from .gym_env import CardioNavEnv
from .planners import GraphGuidedPlanner, _unit

DESIGNS = ("centre", "position", "phase", "joint", "multi", "mpc")


def choose_offset(branches, tangent):
    """Search a disk for the smallest weighted streamline shortfall plus centring cost."""
    directions = []
    bounds = []
    for plan in branches:
        d = plan.lateral_dir
        directions.append(_unit(d - (d @ tangent) * tangent))
        bounds.append(plan.dividing_offset + 0.15)
    if not directions or not np.any(directions):
        return np.zeros(3)
    u = next(d for d in directions if np.linalg.norm(d) > 0.5)
    v = np.cross(tangent, u)
    angles = np.arange(32) * math.tau / 32
    circle = np.outer(np.cos(angles), u) + np.outer(np.sin(angles), v)
    grid = np.vstack([r * circle for r in np.linspace(0, 0.45, 10)])
    deficit = np.maximum(0, np.array(bounds) - grid @ np.array(directions).T)
    cost = (deficit**2) @ (0.5 ** np.arange(len(bounds))) + 0.02 * (grid**2).sum(axis=1)
    return grid[cost.argmin()]


def slow_window(field, duration):
    """Lowest integrated axial waveform over the predicted approach."""
    hz = field.cfg.heart_rate_hz
    phases = np.arange(32) / 32
    times = (np.arange(16) + 0.5) * min(duration, 1 / hz) / 16
    return min(phases, key=lambda p: sum(field.waveform_factor(p / hz + t) for t in times))


class ReleaseEnv(CardioNavEnv):
    design = "joint"
    jitter_scale = 0.1
    phase_span = 0.05
    offset_scale = 1.0

    def reset(self, *, seed=None, options=None):
        if self.design not in DESIGNS:
            raise ValueError(self.design)
        obs, info = super().reset(seed=seed, options=options)
        if not (
            0 <= self.jitter_scale <= 1
            and 0 <= self.phase_span <= 1
            and 0 <= self.offset_scale <= 1
        ):
            raise ValueError("Release uncertainty must be in [0, 1]")
        plan = GraphGuidedPlanner()
        plan.reset(self, self.target_tip)
        de = self.digital_env
        seg = de.segments[de.inlet_segment_id()]
        idx = min(4, (len(seg.centerline) - 1) // 2)
        origin = seg.centerline[idx]
        tangent = seg.vertex_tangents[idx] if seg.vertex_tangents is not None else seg.tangents[idx]
        pos = self.start_pos.copy()
        if self.design != "phase":
            count = 3 if self.design in ("multi", "mpc") else 1
            offset = (
                np.zeros(3)
                if self.design == "centre"
                else choose_offset(list(plan._plans.values())[:count], tangent)
            )
            # Preserve direction of the matched random perturbation; disk shrinks from .5R to .05R.
            pos = (
                origin
                + seg.local_radii[idx] * (self.offset_scale * offset)
                + self.jitter_scale * (pos - origin)
            )
        hz = self.hemo.cfg.heart_rate_hz
        if self.design in ("phase", "joint", "multi", "mpc"):
            mean = seg.flow_rate / (math.pi * seg.local_radii[idx] ** 2)
            duration = (seg.length - seg.arc_s[idx]) / max(mean, 1e-9)
            phase = slow_window(self.hemo, duration)
            self.t0 = ((phase + self.phase_span * (self.t0 * hz - 0.5)) % 1) / hz
        self.state = self.simulator.create_state(pos, t=self.t0)
        self.start_pos = self.state.pos.copy()
        self.prev_geodesic = self._remaining_geodesic(self.start_pos)
        self.contact_events = int(self.state.collided)
        self.min_clearance_m = self.state.wall_clearance_m
        if self.render_mode == "rgb_array":
            self._trace_pts = [self.start_pos.copy()]
        obs, info = self._get_obs_and_info()
        info["outcome"] = "running"
        return obs, info


class LocalMPC(GraphGuidedPlanner):
    """Finite control set MPC with a frozen local tangent, flow and drag over three steps."""

    name = "Local MPC"

    def reset(self, env, target_tip):
        super().reset(env, target_tip)
        self.dt = env.dt
        self.lengths = {k: s.length for k, s in env.digital_env.segments.items()}

    def act(self, obs, info):
        state = info["sensed"]
        desired, active = self._desired_lateral(state)
        nominal = super().act(obs, info)
        if not active or self._max_force <= 0:
            return nominal
        g = state.geom
        t = g.tangent
        speed = max(1e-9, float(t @ state.v_flow))
        h = min(self.dt, max(0, self.lengths[g.segment_id] - g.s_arc) / (3 * speed))
        if h < 1e-8:
            return nominal
        lateral = _unit(desired - g.radial_vector)
        options = np.array(
            [nominal, lateral, _unit(-g.radial_vector), _unit(lateral + t), _unit(lateral - t), t]
        )
        velocity = state.v_flow + options * (self._max_force / self._gamma)
        axial = velocity @ t
        displacement = velocity - np.outer(axial, t)
        pred = g.radial_vector + np.arange(1, 4)[:, None, None] * h * displacement
        excess = np.maximum(
            0, np.linalg.norm(pred, axis=2) - 0.9 * g.local_radius + self._bot_radius
        )
        cost = (((pred - desired) ** 2).sum(axis=2) + 8 * excess**2).sum(
            axis=0
        ) - 0.02 * h * axial * g.local_radius
        return options[cost.argmin()].astype(np.float32)
