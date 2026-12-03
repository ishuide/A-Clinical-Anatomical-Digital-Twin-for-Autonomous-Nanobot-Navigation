"""
physics.py (Phase 3: Blood Flow, Microrobot Movement & Vessel Constraints)
========================================================================
Implements the coupled hemodynamic + microscale robot dynamics for Cardio-Env 2.0:
  - Time-dependent pulsatile blood velocity field V_flow(x, t) with:
      * Sinusoidal or physiological coronary diastolic-dominant waveforms
      * Continuity-preserving acceleration across stenoses (v ~ Q / pi*r(s)^2)
      * Blunted Poiseuille/Womersley radial velocity profiles (no-slip at wall)
  - Overdamped Langevin SDE microrobot kinematics (Stokes drag + bounded
    actuation force + thermal Brownian diffusion)
  - Vessel wall containment & clearance constraints (radial projection + collision tracking)
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from cardio_env.digital_env import DigitalVascularEnv, GeometryQuery

BOLTZMANN_K = 1.380649e-23  # J / K


@dataclass
class HemodynamicConfig:
    """Configuration for time-dependent coronary hemodynamics."""

    heart_rate_hz: float = 1.2            # 72 bpm
    pulsatility: float = 0.65             # Gamma modulation depth
    waveform: str = "coronary_diastolic"  # "coronary_diastolic" or "sinusoidal"
    phase_offset_rad: float = 0.0         # theta regional phase shift
    profile_exponent: float = 2.5         # n=2 parabolic Poiseuille; >2 Womersley blunting
    blood_density: float = 1060.0         # kg / m^3
    pulse_pressure_mmhg: float = 40.0     # aortic systolic-diastolic swing (120/80 mmHg)

    def __post_init__(self) -> None:
        if self.heart_rate_hz <= 0.0:
            raise ValueError(f"heart_rate_hz must be positive, got {self.heart_rate_hz}")
        if self.pulsatility < 0.0:
            raise ValueError(f"pulsatility must be non-negative, got {self.pulsatility}")
        if self.profile_exponent <= 0.0:
            raise ValueError(f"profile_exponent must be positive, got {self.profile_exponent}")
        if self.blood_density <= 0.0:
            raise ValueError(f"blood_density must be positive, got {self.blood_density}")


class HemodynamicField:
    """Evaluates time-varying velocity V_flow(x, t) and pressure P(x, t) over DigitalVascularEnv."""

    # Analytical cycle-mean of raw coronary_diastolic waveform over phi in [0, 1):
    # 0.35 * (0.35 - 0.25 * 2/pi) + 0.65 * (0.35 + 1.15 * 2/pi) = 0.7707827...
    _CORONARY_RAW_MEAN = 0.35 * (0.35 - 0.25 * (2.0 / math.pi)) + 0.65 * (
        0.35 + 1.15 * (2.0 / math.pi)
    )

    def __init__(self, env: DigitalVascularEnv, config: HemodynamicConfig | None = None) -> None:
        self.env = env
        self.cfg = config or HemodynamicConfig()

    def waveform_factor(self, t: float) -> float:
        """
        Return dimensionless cardiac flow modulation w(t) with unit cycle-average.
        In 'coronary_diastolic' mode, flow is throttled during systole (phi < 0.35)
        and surges during diastole (phi >= 0.35).
        """
        if self.cfg.waveform == "sinusoidal":
            return 1.0 + self.cfg.pulsatility * math.sin(
                2.0 * math.pi * self.cfg.heart_rate_hz * t + self.cfg.phase_offset_rad
            )

        if self.cfg.waveform == "coronary_diastolic":
            phi = (self.cfg.heart_rate_hz * t + self.cfg.phase_offset_rad / (2.0 * math.pi)) % 1.0
            if phi < 0.35:
                raw = 0.35 - 0.25 * math.sin(math.pi * phi / 0.35)
            else:
                raw = 0.35 + 1.15 * math.sin(math.pi * (phi - 0.35) / 0.65)
            w_norm = raw / self._CORONARY_RAW_MEAN
            return 1.0 + self.cfg.pulsatility * (w_norm - 1.0)

        raise ValueError(f"Unsupported waveform '{self.cfg.waveform}'")

    def evaluate(self, pos: np.ndarray, t: float, geom: GeometryQuery | None = None) -> tuple[np.ndarray, float, GeometryQuery]:
        """Evaluate (v_flow, pressure_pa, geometry_query) at 3D coordinate pos and time t."""
        q_geom = geom or self.env.query_geometry(pos)
        seg = self.env.segments[q_geom.segment_id]
        mod = self.waveform_factor(t)

        # Cross-sectional mean speed from continuity Q / (pi * r^2)
        area = math.pi * (q_geom.local_radius ** 2)
        v_mean = (seg.flow_rate * mod) / max(area, 1e-18)

        # Radial Poiseuille/Womersley profile with no-slip boundary condition at wall
        rho = q_geom.normalized_radius
        if rho >= 1.0:
            v_mag = 0.0
        else:
            n = self.cfg.profile_exponent
            v_mag = v_mean * ((n + 2.0) / n) * (1.0 - (rho ** n))

        v_flow = q_geom.tangent * v_mag

        # Dynamic pressure combines spatial drop with cardiac pulse wave
        pulse_pa = (
            0.5
            * self.cfg.pulse_pressure_mmhg
            * self.env.MMHG_TO_PA
            * math.sin(2.0 * math.pi * self.cfg.heart_rate_hz * t + self.cfg.phase_offset_rad)
        )
        pressure_pa = q_geom.pressure_pa + pulse_pa
        return v_flow, float(pressure_pa), q_geom


@dataclass
class MicrorobotConfig:
    """Physical parameters for a low-Reynolds spherical/composite microrobot."""

    radius_m: float = 5.0e-6         # 5 um radius
    density_kg_m3: float = 2500.0    # magnetic composite density
    temperature_k: float = 310.15    # 37 C physiological temperature
    max_force_n: float = 6.0e-8      # 60 nN bounded external magnetic/propulsion thrust
    enable_brownian: bool = True
    wall_margin_m: float = 0.0       # optional safety margin inside lumen wall
    seed: int = 42

    def __post_init__(self) -> None:
        if self.radius_m <= 0.0:
            raise ValueError(f"radius_m must be positive, got {self.radius_m}")
        if self.max_force_n < 0.0:
            raise ValueError(f"max_force_n must be non-negative, got {self.max_force_n}")
        if self.temperature_k < 0.0:
            raise ValueError(f"temperature_k must be non-negative, got {self.temperature_k}")


@dataclass
class MicrorobotState:
    """Instantaneous state of a microrobot inside the vascular twin."""

    pos: np.ndarray
    t: float = 0.0
    segment_id: str = ""
    wall_clearance_m: float = 0.0
    pressure_mmhg: float = 0.0
    reynolds_number: float = 0.0
    collided: bool = False
    last_geom: GeometryQuery | None = field(default=None, repr=False, compare=False)


@dataclass
class SimulationTrace:
    """Recorded physics & constraint telemetry over an episode."""

    times: np.ndarray
    positions: np.ndarray
    bot_velocities: np.ndarray
    flow_velocities: np.ndarray
    applied_forces: np.ndarray
    pressures_mmhg: np.ndarray
    wall_clearances_m: np.ndarray
    reynolds_numbers: np.ndarray
    collision_flags: np.ndarray
    segments: list[str] = field(default_factory=list)

    @property
    def total_collisions(self) -> int:
        return int(np.sum(self.collision_flags))

    @property
    def min_wall_clearance_um(self) -> float:
        return float(np.min(self.wall_clearances_m) * 1e6)


class MicrorobotSimulator:
    """
    Phase 3 overdamped Langevin SDE integrator enforcing vascular wall constraints:
        dx = [V_flow(x, t) + clip(F_act, F_max) / gamma] dt + sqrt(2 D dt) eta
    """

    def __init__(
        self,
        env: DigitalVascularEnv,
        hemo: HemodynamicField | None = None,
        config: MicrorobotConfig | None = None,
    ) -> None:
        self.env = env
        self.hemo = hemo or HemodynamicField(env)
        self.cfg = config or MicrorobotConfig()
        self.rng = np.random.default_rng(self.cfg.seed)

    @property
    def stokes_drag_coeff(self) -> float:
        """Stokes drag coefficient gamma = 6 * pi * mu * R_bot (N * s / m)."""
        return 6.0 * math.pi * self.env.blood_viscosity * self.cfg.radius_m

    @property
    def diffusivity(self) -> float:
        """Stokes-Einstein Brownian diffusion coefficient D = k_B * T / gamma (m^2 / s)."""
        return (BOLTZMANN_K * self.cfg.temperature_k) / self.stokes_drag_coeff

    @property
    def momentum_relaxation_time(self) -> float:
        """Inertial relaxation timescale tau = m / gamma (seconds); tau << dt justifies overdamped SDE."""
        mass = (4.0 / 3.0) * math.pi * (self.cfg.radius_m ** 3) * self.cfg.density_kg_m3
        return mass / self.stokes_drag_coeff

    def create_state(self, pos: np.ndarray, t: float = 0.0) -> MicrorobotState:
        """Initialize a valid MicrorobotState inside the vessel lumen at passive equilibrium."""
        pos_arr = np.asarray(pos, dtype=np.float64).reshape(3)
        pos_clamped, geom, collided = self._enforce_wall_constraint(pos_arr)
        _, p_pa, _ = self.hemo.evaluate(pos_clamped, t, geom=geom)
        return MicrorobotState(
            pos=pos_clamped,
            t=t,
            segment_id=geom.segment_id,
            wall_clearance_m=geom.wall_clearance - self.cfg.radius_m,
            pressure_mmhg=p_pa / self.env.MMHG_TO_PA,
            reynolds_number=0.0,
            collided=collided,
            last_geom=geom,
        )

    def _compute_reynolds(self, rel_speed: float) -> float:
        """Particle Reynolds number Re = rho * |v_rel| * (2 * R_bot) / mu."""
        return float(
            (self.hemo.cfg.blood_density * rel_speed * (2.0 * self.cfg.radius_m))
            / max(self.env.blood_viscosity, 1e-12)
        )

    def _enforce_wall_constraint(self, pos: np.ndarray) -> tuple[np.ndarray, GeometryQuery, bool]:
        """
        Enforce lumen containment constraint: d_perp <= R(s) - R_bot - wall_margin_m.
        Runs up to two radial projections to handle curved sub-segment transitions.
        Returns (constrained_pos, updated_query, collided).
        """
        cur_pos = pos
        collided = False
        geom = self.env.query_geometry(cur_pos)
        for _ in range(2):
            r_allowed = max(1e-7, geom.local_radius - self.cfg.radius_m - self.cfg.wall_margin_m)
            if geom.radial_distance <= r_allowed + 1e-12:
                return cur_pos, geom, collided
            collided = True
            radial_dir = geom.radial_vector / max(geom.radial_distance, 1e-15)
            cur_pos = geom.centerline_point + radial_dir * r_allowed
            geom = self.env.query_geometry(cur_pos)
        return cur_pos, geom, collided

    def step(
        self,
        state: MicrorobotState,
        actuation_force_n: np.ndarray,
        dt: float,
    ) -> tuple[MicrorobotState, np.ndarray, np.ndarray, np.ndarray]:
        """
        Advance microrobot by dt under flow advection, bounded actuation, Brownian noise,
        and vessel wall constraints.

        Returns:
            (next_state, clipped_force_n, v_flow, v_bot_effective)
        """
        force = np.asarray(actuation_force_n, dtype=np.float64).reshape(3)
        f_mag = float(np.linalg.norm(force))
        if f_mag > self.cfg.max_force_n and f_mag > 0.0:
            force = force * (self.cfg.max_force_n / f_mag)

        geom_cur = state.last_geom or self.env.query_geometry(state.pos)
        v_flow, _, _ = self.hemo.evaluate(state.pos, state.t, geom=geom_cur)

        gamma = self.stokes_drag_coeff
        v_drift = v_flow + force / gamma

        noise = np.zeros(3, dtype=np.float64)
        if self.cfg.enable_brownian and dt > 0.0:
            sigma = math.sqrt(2.0 * self.diffusivity * dt)
            noise = self.rng.normal(0.0, sigma, size=3)

        pos_cand = state.pos + v_drift * dt + noise
        pos_next, geom_next, collided = self._enforce_wall_constraint(pos_cand)

        t_next = state.t + dt
        _, p_pa_next, _ = self.hemo.evaluate(pos_next, t_next, geom=geom_next)
        v_bot_eff = (pos_next - state.pos) / max(dt, 1e-12)
        v_rel = float(np.linalg.norm(v_bot_eff - v_flow))
        re_bot = self._compute_reynolds(v_rel)

        next_state = MicrorobotState(
            pos=pos_next,
            t=t_next,
            segment_id=geom_next.segment_id,
            wall_clearance_m=geom_next.wall_clearance - self.cfg.radius_m,
            pressure_mmhg=p_pa_next / self.env.MMHG_TO_PA,
            reynolds_number=re_bot,
            collided=collided,
            last_geom=geom_next,
        )
        return next_state, force, v_flow, v_bot_eff

    def simulate(
        self,
        start_pos: np.ndarray,
        controller_fn: Callable[[MicrorobotState, DigitalVascularEnv], np.ndarray],
        dt: float = 2.0e-3,
        max_steps: int = 450,
        stop_at_distal_tip: str | None = None,
        goal_tol_m: float = 1.5e-3,
    ) -> SimulationTrace:
        """Roll out a closed-loop microrobot trajectory with full physics telemetry."""
        state = self.create_state(start_pos, t=0.0)
        goal_pos = (
            self.env.graph.nodes[stop_at_distal_tip]["pos"]
            if stop_at_distal_tip is not None
            else None
        )

        times = [state.t]
        positions = [state.pos.copy()]
        bot_vels = [np.zeros(3)]
        flow_vels = [self.hemo.evaluate(state.pos, state.t)[0]]
        forces = [np.zeros(3)]
        pressures = [state.pressure_mmhg]
        clearances = [state.wall_clearance_m]
        reynolds = [state.reynolds_number]
        collisions = [state.collided]
        segments = [state.segment_id]

        for _ in range(max_steps):
            f_cmd = controller_fn(state, self.env)
            state, f_applied, v_flow, v_bot = self.step(state, f_cmd, dt)

            times.append(state.t)
            positions.append(state.pos.copy())
            bot_vels.append(v_bot)
            flow_vels.append(v_flow)
            forces.append(f_applied)
            pressures.append(state.pressure_mmhg)
            clearances.append(state.wall_clearance_m)
            reynolds.append(state.reynolds_number)
            collisions.append(state.collided)
            segments.append(state.segment_id)

            if goal_pos is not None and np.linalg.norm(state.pos - goal_pos) <= goal_tol_m:
                break

        return SimulationTrace(
            times=np.asarray(times),
            positions=np.asarray(positions),
            bot_velocities=np.asarray(bot_vels),
            flow_velocities=np.asarray(flow_vels),
            applied_forces=np.asarray(forces),
            pressures_mmhg=np.asarray(pressures),
            wall_clearances_m=np.asarray(clearances),
            reynolds_numbers=np.asarray(reynolds),
            collision_flags=np.asarray(collisions, dtype=bool),
            segments=segments,
        )
