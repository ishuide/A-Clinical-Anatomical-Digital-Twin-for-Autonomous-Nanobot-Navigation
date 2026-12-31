"""
planners.py (Phase 4: Classical Navigation Baselines)
====================================================
Classical controllers for Cardio-Env 2.0. All of them act only on *sensed* quantities
(`info["sensed"]`), never on ground truth:
  0. PassiveDriftPlanner        - zero actuation; the robot goes wherever the blood takes it
  1. GradientOnlyPlanner        - flow-blind straight-line goal attraction
  2. FlowAwarePotentialPlanner  - local potential field (goal + cross-flow cancel + wall repulsion)
  3. GraphGuidedPlanner         - streamline selection: at every bifurcation on the shortest
                                  graph path, steer laterally into the flux region that feeds
                                  the target child (dividing streamline from the flow split)
  4. RiskAwareGraphCBFPlanner   - GraphGuided nominal + robust control-barrier-function filter
                                  sized from the sensor noise specification

Small robots cannot out-swim coronary blood (mm/s actuation vs 0.1-0.5 m/s flow), so the
only lever is lateral: which streamlines the robot rides into each bifurcation.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from cardio_env.digital_env import DigitalVascularEnv
from cardio_env.gym_env import CardioNavEnv, SensedState
from cardio_env.physics import wall_mobility_factors


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-15 else np.zeros_like(v)


def _normalize_force(force_n: np.ndarray, max_force_n: float) -> np.ndarray:
    """Scale force vector (N) to a normalised action in the unit ball."""
    u = np.asarray(force_n, dtype=np.float64) / max(max_force_n, 1e-30)
    norm = float(np.linalg.norm(u))
    if norm > 1.0:
        u = u / norm
    return u.astype(np.float32)


@lru_cache(maxsize=512)
def dividing_offset(flux_fraction: float, profile_exponent: float, grid: int = 241) -> float:
    """
    Normalised lateral offset x0 in [-1, 1] such that the half-disk region {x > x0} of a tube
    with axial profile u ~ 1 - rho^n carries `flux_fraction` of the total flow.

    x0 = 0 for a 50/50 split; x0 -> 1 as the fraction -> 0. Computed by midpoint quadrature
    on `grid` x `grid` cells over the unit disk: the flux right of each cell *edge* is tabulated
    and x0 is linearly interpolated between edges. The edge grid is symmetric about 0, so a
    50/50 split returns exactly 0.
    """
    f = float(np.clip(flux_fraction, 0.0, 1.0))
    if f <= 0.0:
        return 1.0
    if f >= 1.0:
        return -1.0
    edges = np.linspace(-1.0, 1.0, grid + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    xx, yy = np.meshgrid(centres, centres, indexing="ij")
    rho = np.sqrt(xx**2 + yy**2)
    w = np.where(rho < 1.0, 1.0 - rho**profile_exponent, 0.0)
    col_flux = w.sum(axis=1)                      # flux per x-column (cell centres)
    right_of_edge = np.concatenate([np.cumsum(col_flux[::-1])[::-1], [0.0]]) / col_flux.sum()
    # right_of_edge[i] = fraction of flux with x >= edges[i]: 1 at x = -1, 0 at x = +1
    return float(np.interp(f, right_of_edge[::-1], edges[::-1]))


class BasePlanner(ABC):
    """Unified interface for classical and learned planners."""

    name: str = "BasePlanner"

    @abstractmethod
    def reset(self, env: CardioNavEnv, target_tip: str) -> None:
        """Prepare planner state at the start of an episode."""

    @abstractmethod
    def act(self, obs: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        """Compute normalised 3D actuation command u in the unit ball."""


class PassiveDriftPlanner(BasePlanner):
    """Zero actuation: the reference every active controller must beat."""

    name = "Passive Drift"

    def reset(self, env: CardioNavEnv, target_tip: str) -> None:
        return None

    def act(self, obs: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        return np.zeros(3, dtype=np.float32)


class GradientOnlyPlanner(BasePlanner):
    """Flow-blind chemotaxis baseline: full thrust straight toward the sensed goal."""

    name = "Gradient-Only (Flow-Blind)"

    def reset(self, env: CardioNavEnv, target_tip: str) -> None:
        return None

    def act(self, obs: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        sensed: SensedState = info["sensed"]
        return _unit(sensed.goal_delta).astype(np.float32)


class FlowAwarePotentialPlanner(BasePlanner):
    """
    Local potential-field baseline without the vascular graph:
    goal attraction + cancellation of cross-goal drift + wall repulsion.
    """

    name = "Flow-Aware Potential Field"

    def __init__(self, wall_gain: float = 0.85, cross_flow_gain: float = 0.65, wall_zone: float = 0.35) -> None:
        self.wall_gain = wall_gain
        self.cross_flow_gain = cross_flow_gain
        self.wall_zone = wall_zone
        self._gamma = 1.0
        self._max_force = 1.0
        self._bot_radius = 0.0

    def reset(self, env: CardioNavEnv, target_tip: str) -> None:
        self._gamma = env.simulator.stokes_drag_coeff
        self._max_force = env.simulator.cfg.force_limit_n
        self._bot_radius = env.simulator.cfg.radius_m

    def act(self, obs: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        sensed: SensedState = info["sensed"]
        dir_goal = _unit(sensed.goal_delta)
        v_perp = sensed.v_flow - float(np.dot(sensed.v_flow, dir_goal)) * dir_goal
        f_flow_comp = -self.cross_flow_gain * self._gamma * v_perp

        r = sensed.radial_vector
        r_norm = float(np.linalg.norm(r))
        clearance = (sensed.local_radius - r_norm - self._bot_radius) / max(sensed.local_radius, 1e-9)
        f_wall = np.zeros(3)
        if clearance < self.wall_zone and r_norm > 1e-12:
            strength = (self.wall_zone - max(0.0, clearance)) / self.wall_zone
            f_wall = -self.wall_gain * strength * self._max_force * (r / r_norm)

        return _normalize_force(dir_goal * self._max_force + f_flow_comp + f_wall, self._max_force)


@dataclass(frozen=True)
class _BranchPlan:
    """Lateral steering target for one on-path parent vessel."""

    lateral_dir: np.ndarray    # unit vector (parent end cross-section) toward the target child
    dividing_offset: float     # normalised dividing-streamline offset along lateral_dir
    flux_fraction: float       # share of parent flow entering the target child


class GraphGuidedPlanner(BasePlanner):
    """
    Graph-informed streamline-selection planner.

    For the vessel the robot is in, look up the next bifurcation on the shortest path to the
    target. The target child receives a fraction f of the parent flow; with straight
    Poiseuille streamlines, it is fed by the cross-section region beyond the dividing offset
    x0(f) on the target side. The planner servos the robot's lateral position to the middle
    of that region (bounded by a wall margin) and spends the remaining actuation budget
    against the flow while still off target (buying time) or along it once on target.
    """

    name = "Graph-Guided (Streamline Selection)"

    def __init__(self, lateral_gain: float = 6.0, wall_margin_frac: float = 0.05, on_target_tol: float = 0.08) -> None:
        self.lateral_gain = lateral_gain
        self.wall_margin_frac = wall_margin_frac
        self.on_target_tol = on_target_tol
        self._plans: dict[str, _BranchPlan] = {}
        self._target_edges: set[str] = set()
        self._terminal_edge: str = ""
        self._max_force = 1.0
        self._gamma = 1.0
        self._bot_radius = 0.0

    def reset(self, env: CardioNavEnv, target_tip: str) -> None:
        de = env.digital_env
        node_path = de.shortest_node_path("root", target_tip)
        edge_path = [de.graph.edges[u, v]["id"] for u, v in zip(node_path[:-1], node_path[1:], strict=True)]
        self._target_edges = set(edge_path)
        self._terminal_edge = edge_path[-1]
        self._max_force = env.simulator.cfg.force_limit_n
        self._gamma = env.simulator.stokes_drag_coeff
        self._bot_radius = env.simulator.cfg.radius_m
        n_exp = env.hemo.cfg.profile_exponent

        self._plans = {}
        for parent_id, child_id in zip(edge_path[:-1], edge_path[1:], strict=True):
            parent = de.segments[parent_id]
            junction = parent.centerline[-1]
            t_end = parent.vertex_tangents[-1] if parent.vertex_tangents is not None else parent.tangents[-1]

            def _departure(edge_id: str, junction: np.ndarray = junction) -> np.ndarray:
                cl = de.segments[edge_id].centerline
                return _unit(cl[min(3, len(cl) - 1)] - junction)

            d_child = _departure(child_id)
            siblings = [d["id"] for _, _, d in de.graph.out_edges(parent.v, data=True) if d["id"] != child_id]
            d_sib = _unit(np.sum([_departure(s) for s in siblings], axis=0)) if siblings else np.zeros(3)
            lateral = d_child - d_sib
            lateral = _unit(lateral - float(np.dot(lateral, t_end)) * t_end)
            if float(np.linalg.norm(lateral)) < 0.5:
                lateral = _unit(d_child - float(np.dot(d_child, t_end)) * t_end)
            out_total = sum(
                max(0.0, de.segments[d["id"]].flow_rate)
                for _, _, d in de.graph.out_edges(parent.v, data=True)
            )
            denom = max(parent.flow_rate, out_total, 1e-30)
            frac = float(np.clip(de.segments[child_id].flow_rate / denom, 0.0, 1.0))
            self._plans[parent_id] = _BranchPlan(
                lateral_dir=lateral,
                dividing_offset=dividing_offset(round(frac, 4), n_exp),
                flux_fraction=frac,
            )

    def _desired_lateral(self, sensed: SensedState) -> tuple[np.ndarray, bool]:
        """Return (desired radial vector in the cross-section, steering_active)."""
        seg_id = sensed.geom.segment_id
        plan = self._plans.get(seg_id)
        if plan is None:
            return np.zeros(3), False      # terminal target vessel or off-path: stay central
        t = sensed.geom.tangent
        e = _unit(plan.lateral_dir - float(np.dot(plan.lateral_dir, t)) * t)
        radius = sensed.local_radius
        x_safe = max(0.0, 1.0 - self.wall_margin_frac - self._bot_radius / max(radius, 1e-9))
        # Aim for the middle of the feeding region [x0, x_safe]; if the region is thinner than
        # the wall margin, ride as close to the wall as the margin allows.
        x0 = plan.dividing_offset
        x_star = x_safe if x0 >= x_safe else 0.5 * (x0 + x_safe)
        return x_star * radius * e, True

    def _compute_nominal_force(self, sensed: SensedState) -> np.ndarray:
        t = sensed.geom.tangent
        r = sensed.radial_vector
        r_lat = r - float(np.dot(r, t)) * t
        r_des, steering = self._desired_lateral(sensed)
        err = r_des - r_lat
        err_rel = float(np.linalg.norm(err)) / max(sensed.local_radius, 1e-9)

        f_lat = self._max_force * min(1.0, self.lateral_gain * err_rel) * _unit(err)
        budget = math.sqrt(max(0.0, self._max_force**2 - float(np.dot(f_lat, f_lat))))
        off_path = sensed.geom.segment_id not in self._target_edges
        upstream = off_path or (steering and err_rel > self.on_target_tol)
        f_axial = (-budget if upstream else budget) * t
        return f_lat + f_axial

    def act(self, obs: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        return _normalize_force(self._compute_nominal_force(info["sensed"]), self._max_force)


class CBFSafetyFilter(BasePlanner):
    """
    Robust control-barrier-function (CBF) safety filter wrapped around any nominal planner.

    Barrier: h(x) = R_safe(s)^2 - ||r||^2, R_safe = (1 - margin) R(s) - a - k sigma_pos.
    Robot kinematics: dx/dt = v + M F / gamma, with M = m_par I + (m_perp - m_par) n n^T the
    simulator's near-wall mobility (n = r / ||r||) and ds/dt = t . dx/dt along the vessel.
    Then dh/dt = g . dx/dt with g = 2 R_safe R_safe'(s) t - 2 r, and dh/dt >= -alpha h becomes
        a^T F <= b,   a = -M g,   b = gamma (alpha h + g . v - ||g|| k sigma_v).
    The R_safe' term matters in tapering vessels (the safe set shrinks under the robot); the
    mobility M matters near the wall (inward recovery is slower than in free space).
    alpha = cbf_rate / dt bounds the barrier decay per control period; sigma_pos and sigma_v
    come from the environment's sensor specification.

    Robustness terms:
      * Flow-sensing noise: the sensor adds N(0, (f |v|)^2 I) to the true flow v. With k-sigma
        confidence ||v|| <= ||v_m|| / (1 - k sqrt(3) f) =: v_bound, and the error along g is
        at most ||g|| k f v_bound, which is subtracted from b. If k sqrt(3) f >= 0.9 the bound
        is meaningless: a sensed speed then gives no finite upper bound on the true speed. The
        filter falls back to a best-effort v_bound = 10 ||v_m|| and counts the call in
        `uncertified`.
      * Sampled data: the force is held for a whole period dt, during which the robot moves
        perpendicular to the axis by at most delta = (||v_perp|| + v_self) dt. h is quadratic
        in r, so the second-order loss |Delta r|^2 <= delta^2 is budgeted by subtracting
        gamma delta^2 / dt from b.
      * Uncertified fallback: if noise and margins leave R_safe < 0.1 R, R_safe is floored at
        0.1 R (with slope 0.1) to keep the safe set non-empty. The guarantee then no longer
        covers the stated noise level; such calls are counted in `uncertified`.
    """

    def __init__(
        self,
        nominal: BasePlanner,
        cbf_margin_frac: float = 0.05,
        cbf_rate: float = 0.5,
        noise_k_sigma: float = 2.0,
        name: str | None = None,
    ) -> None:
        self.nominal = nominal
        self.name = name or f"{nominal.name} + CBF"
        self.cbf_margin_frac = cbf_margin_frac
        self.cbf_rate = cbf_rate
        self.noise_k_sigma = noise_k_sigma
        self._alpha = 25.0
        self._gamma = 1.0
        self._max_force = 1.0
        self._bot_radius = 0.0
        self._sigma_pos = 0.0
        self._sigma_v_frac = 0.0
        self._hindrance = True
        self._v_self = 0.0
        self._dt = 0.02
        self._geom_env: DigitalVascularEnv | None = None
        self.interventions = 0
        self.uncertified = 0

    def reset(self, env: CardioNavEnv, target_tip: str) -> None:
        self.nominal.reset(env, target_tip)
        self._alpha = self.cbf_rate / env.dt
        self._gamma = env.simulator.stokes_drag_coeff
        self._max_force = env.simulator.cfg.force_limit_n
        self._bot_radius = env.simulator.cfg.radius_m
        spec = env.sensor_spec
        self._sigma_pos = float(spec["position_noise_std_m"])
        self._sigma_v_frac = float(spec["flow_sense_noise_frac"])
        self._hindrance = env.simulator.cfg.enable_wall_hindrance
        self._v_self = env.simulator.max_self_speed
        self._dt = env.dt
        self._geom_env = env.digital_env
        self.interventions = 0
        self.uncertified = 0

    def barrier_halfspace(self, sensed: SensedState) -> tuple[np.ndarray, float]:
        """Return (a, b) of the CBF constraint a^T F <= b for the sensed state."""
        assert self._geom_env is not None, "Call reset(env, target_tip) before act()."
        r = sensed.radial_vector
        radius = sensed.local_radius
        r_norm = float(np.linalg.norm(r))
        r_safe = (1.0 - self.cbf_margin_frac) * radius - self._bot_radius - self.noise_k_sigma * self._sigma_pos
        slope = 1.0 - self.cbf_margin_frac
        if r_safe < 0.1 * radius:  # floor keeps a non-empty safe set under heavy noise
            r_safe, slope = 0.1 * radius, 0.1
            self.uncertified += 1
        h = r_safe**2 - r_norm**2
        dr_ds = self._geom_env.radius_gradient(sensed.geom)
        g = 2.0 * r_safe * slope * dr_ds * sensed.geom.tangent - 2.0 * r

        if self._hindrance and r_norm > 1e-12:
            n = r / r_norm
            m_par, m_perp = wall_mobility_factors(self._bot_radius, radius - r_norm)
            mob_g = m_par * g + (m_perp - m_par) * float(np.dot(n, g)) * n
        else:
            mob_g = g
        v_m = sensed.v_flow
        v_m_norm = float(np.linalg.norm(v_m))
        denom = 1.0 - self.noise_k_sigma * math.sqrt(3.0) * self._sigma_v_frac
        if denom > 0.1:
            v_bound = v_m_norm / denom
        else:  # no finite k-sigma bound exists; best-effort, not certified
            v_bound = 10.0 * v_m_norm
            self.uncertified += 1
        v_unc = self.noise_k_sigma * self._sigma_v_frac * v_bound
        t_hat = sensed.geom.tangent
        v_perp = float(np.linalg.norm(v_m - float(np.dot(v_m, t_hat)) * t_hat))
        delta = (v_perp + v_unc + self._v_self) * self._dt
        b = self._gamma * (
            self._alpha * h
            + float(np.dot(g, v_m))
            - float(np.linalg.norm(g)) * v_unc
            - delta**2 / self._dt
        )
        return -mob_g, b

    def project_cbf_ball(self, f_nom: np.ndarray, r_perp: np.ndarray, b: float) -> np.ndarray:
        """
        Project f_nom onto {F : r_perp^T F <= b} intersected with {||F|| <= F_max}, where
        r_perp is the constraint normal, giving the safety component along it priority over
        the orthogonal (progress) component. Returns physical force (N). If the half-space
        misses the ball entirely, returns the force of norm F_max most opposed to r_perp.
        """
        f_nom = np.asarray(f_nom, dtype=np.float64)
        r_norm = float(np.linalg.norm(r_perp))
        if r_norm <= 1e-12:
            n = float(np.linalg.norm(f_nom))
            return f_nom if n <= self._max_force else f_nom * (self._max_force / n)

        r_hat = r_perp / r_norm
        f_r = float(np.dot(f_nom, r_hat))
        f_tan = f_nom - f_r * r_hat
        f_r_bound = b / r_norm

        if f_r <= f_r_bound and float(np.linalg.norm(f_nom)) <= self._max_force:
            return f_nom

        f_r_safe = float(np.clip(min(f_r, f_r_bound), -self._max_force, self._max_force))
        tan_budget = math.sqrt(max(0.0, self._max_force**2 - f_r_safe**2))
        tan_norm = float(np.linalg.norm(f_tan))
        if tan_norm > tan_budget and tan_norm > 1e-30:
            f_tan = f_tan * (tan_budget / tan_norm)
        return f_r_safe * r_hat + f_tan

    def act(self, obs: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        sensed: SensedState = info["sensed"]
        u_nom = np.asarray(self.nominal.act(obs, info), dtype=np.float64)
        f_nom = u_nom * self._max_force
        r, b = self.barrier_halfspace(sensed)
        f_safe = self.project_cbf_ball(f_nom, r, b)
        if not np.allclose(f_safe, f_nom, rtol=0.0, atol=1e-6 * self._max_force):
            self.interventions += 1
        return _normalize_force(f_safe, self._max_force)


class RiskAwareGraphCBFPlanner(CBFSafetyFilter):
    """Streamline-selection GraphGuidedPlanner wrapped in the robust CBF safety filter."""

    def __init__(
        self,
        lateral_gain: float = 6.0,
        wall_margin_frac: float = 0.05,
        on_target_tol: float = 0.08,
        cbf_margin_frac: float = 0.05,
        cbf_rate: float = 0.5,
        noise_k_sigma: float = 2.0,
    ) -> None:
        super().__init__(
            GraphGuidedPlanner(lateral_gain=lateral_gain, wall_margin_frac=wall_margin_frac, on_target_tol=on_target_tol),
            cbf_margin_frac=cbf_margin_frac,
            cbf_rate=cbf_rate,
            noise_k_sigma=noise_k_sigma,
            name="Risk-Aware Graph + CBF",
        )
