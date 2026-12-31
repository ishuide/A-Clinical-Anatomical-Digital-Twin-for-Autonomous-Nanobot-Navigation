"""
physics.py (Phase 3: Blood Flow, Microrobot Movement & Vessel Constraints)
========================================================================
Coupled hemodynamics + microscale robot dynamics for Cardio-Env 2.0:
  - Time-dependent pulsatile blood velocity field V_flow(x, t):
      * coronary diastolic-dominant (or sinusoidal) cardiac waveforms
      * continuity-preserving acceleration across stenoses (v ~ Q / pi r(s)^2)
      * blunted Poiseuille/Womersley radial profiles (no-slip at wall)
  - Overdamped Langevin microrobot kinematics:
      * magnetic-gradient actuation F = phi * V * M * grad(B), calibrated to clinically
        reachable field gradients (sub-nN for a 5 um robot, i.e. ~mm/s self-propulsion)
      * Stokes drag with near-wall hindered mobility (Faxen parallel / Brenner normal)
      * thermal Brownian diffusion (physically negligible at mm vessel scale, kept exact)
  - Vessel wall containment (radial projection onto the tube-union lumen + contact tracking)
  - Adaptive sub-stepping so one control period never advects the robot further than a
    fraction of the local lumen radius, at any flow regime (rest flow ... balloon occlusion)

Regime note: at physiological coronary flow (0.1-0.5 m/s) a 5 um robot cannot out-swim the
blood. Active steering only acts laterally, choosing which streamlines (and therefore which
branch) the robot rides. Meaningful steering needs reduced flow (e.g. balloon occlusion).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from cardio_env.digital_env import DigitalVascularEnv, GeometryQuery

BOLTZMANN_K = 1.380649e-23  # J / K
MAGNETITE_SATURATION_A_PER_M = 4.8e5  # bulk Fe3O4 saturation magnetisation (A / m)

# Faxen/Brenner series lose validity as the gap closes; cap a/h so mobility stays finite.
_WALL_LAMBDA_MAX = 0.95
# A robot whose clearance is within this distance of the wall counts as touching it.
CONTACT_TOL_M = 1.0e-9


def magnetic_gradient_force(
    radius_m: float,
    magnetization_a_per_m: float,
    magnetic_volume_fraction: float,
    field_gradient_t_per_m: float,
) -> float:
    """
    Saturated magnetic pulling force on a composite sphere: F = phi * (4/3 pi a^3) * M * grad(B).

    Units: m^3 * (A/m) * (T/m) = A * T * m = N   (since 1 T = 1 N / (A * m)).
    """
    volume = (4.0 / 3.0) * math.pi * radius_m**3
    return float(magnetic_volume_fraction * volume * magnetization_a_per_m * field_gradient_t_per_m)


def wall_mobility_factors(radius_m: float, gap_center_to_wall_m: float) -> tuple[float, float]:
    """
    Near-wall mobility reduction (parallel, normal) for a sphere of radius a whose centre is a
    distance h from a plane wall, with lambda = a / h (capped at 0.95):
      parallel (Faxen):  1 - 9/16 l + 1/8 l^3 - 45/256 l^4 - 1/16 l^5
      normal (Brenner):  1 - 9/8 l + 1/2 l^3 - 57/100 l^4 + 1/5 l^5 + 7/200 l^11 - 1/25 l^12
    Both are 1 far from the wall and decrease monotonically toward contact.
    """
    if gap_center_to_wall_m <= 0.0:
        lam = _WALL_LAMBDA_MAX
    else:
        lam = min(radius_m / gap_center_to_wall_m, _WALL_LAMBDA_MAX)
    m_par = 1.0 - (9.0 / 16.0) * lam + (1.0 / 8.0) * lam**3 - (45.0 / 256.0) * lam**4 - (1.0 / 16.0) * lam**5
    m_perp = (
        1.0
        - (9.0 / 8.0) * lam
        + 0.5 * lam**3
        - 0.57 * lam**4
        + 0.2 * lam**5
        + 0.035 * lam**11
        - 0.04 * lam**12
    )
    return float(m_par), float(m_perp)


def advection_lag_factor(radius_m: float, gap_center_to_wall_m: float) -> float:
    """
    Goldman-Cox-Brenner (1967) sphere-in-shear near-wall advection lag factor u_sphere / u_fluid
    for a freely-suspended torque-free sphere of radius `a` at center-to-wall distance `h`,
    with lambda = min(a / h, 0.95):
        g_adv(lambda) = 1 - (5/16) * lambda^3
    Equals 1 far from the wall and decreases monotonically toward contact.
    """
    if gap_center_to_wall_m <= 0.0:
        lam = _WALL_LAMBDA_MAX
    else:
        lam = min(radius_m / gap_center_to_wall_m, _WALL_LAMBDA_MAX)
    return float(1.0 - (5.0 / 16.0) * lam**3)


def _dean_velocity_from_frame(
    v_mean: float,
    local_radius: float,
    radial_vector: np.ndarray,
    tangent: np.ndarray,
    kappa: float,
    k_out: np.ndarray,
    kinematic_viscosity: float,
) -> np.ndarray:
    """Fast scalar-arithmetic Dean secondary velocity from precomputed (kappa, -kappa_vec/kappa)."""
    if kappa <= 1e-12 or local_radius <= 1e-12 or abs(v_mean) <= 1e-15:
        return np.zeros(3, dtype=np.float64)

    inv_r = 1.0 / local_radius
    rx = float(radial_vector[0]) * inv_r
    ry = float(radial_vector[1]) * inv_r
    rz = float(radial_vector[2]) * inv_r
    rho_sq = rx * rx + ry * ry + rz * rz
    if rho_sq >= 1.0:
        return np.zeros(3, dtype=np.float64)

    tx, ty, tz = float(tangent[0]), float(tangent[1]), float(tangent[2])
    ox, oy, oz = float(k_out[0]), float(k_out[1]), float(k_out[2])
    dot_ot = ox * tx + oy * ty + oz * tz
    ox -= dot_ot * tx
    oy -= dot_ot * ty
    oz -= dot_ot * tz
    o_norm = math.sqrt(ox * ox + oy * oy + oz * oz)
    if o_norm <= 1e-12:
        return np.zeros(3, dtype=np.float64)
    inv_on = 1.0 / o_norm
    ox *= inv_on
    oy *= inv_on
    oz *= inv_on

    epx = ty * oz - tz * oy
    epy = tz * ox - tx * oz
    epz = tx * oy - ty * ox

    abs_v = abs(v_mean)
    re = (2.0 * local_radius * abs_v) / max(kinematic_viscosity, 1e-12)
    de = re * math.sqrt(local_radius * kappa)
    de2 = de * de
    u_scale = abs_v * 0.25 * de2 / (1152.0 + de2)

    x = rx * ox + ry * oy + rz * oz
    y = rx * epx + ry * epy + rz * epz
    one_m_r2 = 1.0 - rho_sq
    u_x = one_m_r2 * one_m_r2 - 4.0 * one_m_r2 * (y * y)
    u_y = 4.0 * one_m_r2 * (x * y)
    return np.array(
        [
            u_scale * (u_x * ox + u_y * epx),
            u_scale * (u_x * oy + u_y * epy),
            u_scale * (u_x * oz + u_y * epz),
        ],
        dtype=np.float64,
    )


def dean_secondary_velocity(
    v_mean: float,
    local_radius: float,
    radial_vector: np.ndarray,
    tangent: np.ndarray,
    curvature_vector: np.ndarray,
    kinematic_viscosity: float,
) -> np.ndarray:
    """
    Leading-order Dean (1927) secondary cross-sectional vortex velocity at a vessel bend.

    Uses the incompressible, no-slip streamfunction psi = (1 - rho^2)^2 * rho * sin(theta)
    where theta = 0 points outward from the bend center (-curvature_vector). Magnitude scales
    with Dean number De = Re * sqrt(R * kappa) as 0.25 * |v_mean| * De^2 / (1152 + De^2).
    """
    kx, ky, kz = float(curvature_vector[0]), float(curvature_vector[1]), float(curvature_vector[2])
    kappa = math.sqrt(kx * kx + ky * ky + kz * kz)
    if kappa <= 1e-12 or local_radius <= 1e-12 or abs(v_mean) <= 1e-15:
        return np.zeros(3, dtype=np.float64)

    tx, ty, tz = float(tangent[0]), float(tangent[1]), float(tangent[2])
    inv_k = 1.0 / kappa
    ox, oy, oz = -kx * inv_k, -ky * inv_k, -kz * inv_k
    dot_ot = ox * tx + oy * ty + oz * tz
    ox -= dot_ot * tx
    oy -= dot_ot * ty
    oz -= dot_ot * tz
    o_norm = math.sqrt(ox * ox + oy * oy + oz * oz)
    if o_norm <= 1e-12:
        return np.zeros(3, dtype=np.float64)
    inv_on = 1.0 / o_norm
    ox *= inv_on
    oy *= inv_on
    oz *= inv_on

    epx = ty * oz - tz * oy
    epy = tz * ox - tx * oz
    epz = tx * oy - ty * ox

    inv_r = 1.0 / local_radius
    rx = float(radial_vector[0]) * inv_r
    ry = float(radial_vector[1]) * inv_r
    rz = float(radial_vector[2]) * inv_r
    rho_sq = rx * rx + ry * ry + rz * rz
    if rho_sq >= 1.0:
        return np.zeros(3, dtype=np.float64)

    abs_v = abs(v_mean)
    re = (2.0 * local_radius * abs_v) / max(kinematic_viscosity, 1e-12)
    de = re * math.sqrt(local_radius * kappa)
    de2 = de * de
    u_scale = abs_v * 0.25 * de2 / (1152.0 + de2)

    x = rx * ox + ry * oy + rz * oz
    y = rx * epx + ry * epy + rz * epz
    one_m_r2 = 1.0 - rho_sq
    u_x = one_m_r2 * one_m_r2 - 4.0 * one_m_r2 * (y * y)
    u_y = 4.0 * one_m_r2 * (x * y)
    return np.array(
        [
            u_scale * (u_x * ox + u_y * epx),
            u_scale * (u_x * oy + u_y * epy),
            u_scale * (u_x * oz + u_y * epz),
        ],
        dtype=np.float64,
    )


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
        and surges during diastole (phi >= 0.35). Aortic pressure (sin pulse below) peaks
        in systole, so pressure and coronary flow are deliberately out of phase.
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

    def geometry_at(self, pos, t):
        g = self.env.query_geometry(pos)
        if not getattr(self, "moving_walls", False):
            return g
        _, _, pressure, area = self.network.sample(g.segment_id, t)
        radius = g.local_radius * math.sqrt(area)
        return replace(g, local_radius=radius, normalized_radius=g.radial_distance / radius,
                       wall_clearance=radius-g.radial_distance, pressure_pa=pressure)

    def evaluate(
        self, pos: np.ndarray, t: float, geom: GeometryQuery | None = None
    ) -> tuple[np.ndarray, float, GeometryQuery]:
        """Evaluate (v_flow, pressure_pa, geometry_query) at 3D coordinate pos and time t."""
        q_geom = geom or self.geometry_at(pos, t)
        seg = self.env.segments[q_geom.segment_id]
        pulse = getattr(self, "network", None)
        if pulse is None:
            flow = seg.flow_rate * self.waveform_factor(t)
            dilation = 1.0
        else:
            qin, qout, reservoir_pa, dilation = pulse.sample(seg.edge_id, t)
            flow = qin + (qout - qin) * (q_geom.s_arc / seg.length)

        # Cross-sectional mean speed from continuity Q / (pi * r^2)
        area = math.pi * (q_geom.local_radius ** 2)
        moving = getattr(self, "moving_walls", False)
        v_mean = flow / max(area if moving else area * dilation, 1e-18)

        # Radial Poiseuille/Womersley profile with no-slip boundary condition at wall;
        # (n + 2) / n normalises the disk-average of (1 - rho^n) back to v_mean.
        rho = q_geom.normalized_radius
        if rho >= 1.0:
            v_mag = 0.0
        else:
            n = self.cfg.profile_exponent
            v_mag = v_mean * ((n + 2.0) / n) * (1.0 - (rho ** n))

        # Continuity in a tapering tube: with a self-similar profile, streamlines keep their
        # normalised radius rho, so r = rho R(s) and dr/dt = rho R'(s) ds/dt. Without this
        # radial term, near-wall tracers would be driven into converging (stenotic) walls.
        v_flow = q_geom.tangent * v_mag
        if q_geom.radial_distance > 1e-12 and v_mag != 0.0:
            dr_ds = self.env.radius_gradient(q_geom)
            if moving:
                dr_ds *= math.sqrt(dilation)
            r_hat = q_geom.radial_vector / q_geom.radial_distance
            v_flow = v_flow + (rho * dr_ds * v_mag) * r_hat

        if seg.dean_kappa is not None and seg.dean_e_out is not None:
            k = float(seg.dean_kappa[q_geom.sub_idx])
            if k > 1e-12:
                nu = self.env.blood_viscosity / self.cfg.blood_density
                v_flow = v_flow + _dean_velocity_from_frame(
                    v_mean,
                    q_geom.local_radius,
                    q_geom.radial_vector,
                    q_geom.tangent,
                    k,
                    seg.dean_e_out[q_geom.sub_idx],
                    nu,
                )
        elif seg.vertex_tangents is not None and len(seg.vertex_tangents) > q_geom.sub_idx + 1:
            ds_sub = max(float(seg.sub_lengths[q_geom.sub_idx]), 1e-12)
            kappa_vec = (seg.vertex_tangents[q_geom.sub_idx + 1] - seg.vertex_tangents[q_geom.sub_idx]) / ds_sub
            nu = self.env.blood_viscosity / self.cfg.blood_density
            v_flow = v_flow + dean_secondary_velocity(
                v_mean, q_geom.local_radius, q_geom.radial_vector, q_geom.tangent, kappa_vec, nu
            )

        if moving:
            # Homologous radial expansion makes fluid and boundary speeds match at R.
            rate = pulse.area_rate(seg.edge_id, t)
            v_flow = v_flow + (0.5 * rate / dilation) * q_geom.radial_vector
        pulse_pa = (
            0.5
            * self.cfg.pulse_pressure_mmhg
            * self.env.MMHG_TO_PA
            * math.sin(2.0 * math.pi * self.cfg.heart_rate_hz * t + self.cfg.phase_offset_rad)
        )
        pressure_pa = q_geom.pressure_pa + pulse_pa if pulse is None else reservoir_pa
        return v_flow, float(pressure_pa), q_geom


@dataclass
class MicrorobotConfig:
    """
    Physical parameters for a magnetically actuated spherical microrobot.

    Default actuation: 5 um radius sphere, 50 vol% magnetite (M_s = 4.8e5 A/m) pulled by a
    2 T/m field gradient -> F = 0.5 * 5.236e-16 m^3 * 4.8e5 A/m * 2 T/m = 2.51e-10 N.
    With blood viscosity 3.5 mPa s the Stokes drag is 3.30e-7 N s/m, so the free-space
    self-propulsion speed is ~0.76 mm/s, consistent with published gradient-pulled
    microrobots (um/s .. mm/s). Set `max_force_n` explicitly to override the derivation.
    """

    radius_m: float = 5.0e-6
    density_kg_m3: float = 2500.0
    temperature_k: float = 310.15                # 37 C physiological temperature
    magnetization_a_per_m: float = MAGNETITE_SATURATION_A_PER_M
    magnetic_volume_fraction: float = 0.5
    field_gradient_t_per_m: float = 2.0
    max_force_n: float | None = None             # None -> derived from the magnetic parameters
    enable_brownian: bool = True
    enable_wall_hindrance: bool = True
    enforce_mesh_containment: bool = False
    wall_margin_m: float = 0.0
    seed: int = 42

    def __post_init__(self) -> None:
        for name in (
            "radius_m", "density_kg_m3", "temperature_k", "magnetization_a_per_m",
            "magnetic_volume_fraction", "field_gradient_t_per_m", "wall_margin_m",
        ):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite, got {getattr(self, name)}")
        if self.max_force_n is not None and not math.isfinite(self.max_force_n):
            raise ValueError(f"max_force_n must be finite, got {self.max_force_n}")
        if self.radius_m <= 0.0:
            raise ValueError(f"radius_m must be positive, got {self.radius_m}")
        if self.temperature_k < 0.0:
            raise ValueError(f"temperature_k must be non-negative, got {self.temperature_k}")
        if not 0.0 < self.magnetic_volume_fraction <= 1.0:
            raise ValueError(
                f"magnetic_volume_fraction must be in (0, 1], got {self.magnetic_volume_fraction}"
            )
        if self.magnetization_a_per_m < 0.0:
            raise ValueError(f"magnetization_a_per_m must be non-negative, got {self.magnetization_a_per_m}")
        if self.field_gradient_t_per_m < 0.0:
            raise ValueError(f"field_gradient_t_per_m must be non-negative, got {self.field_gradient_t_per_m}")
        if self.max_force_n is None:
            self.max_force_n = magnetic_gradient_force(
                self.radius_m,
                self.magnetization_a_per_m,
                self.magnetic_volume_fraction,
                self.field_gradient_t_per_m,
            )
        if self.max_force_n < 0.0:
            raise ValueError(f"max_force_n must be non-negative, got {self.max_force_n}")

    @property
    def force_limit_n(self) -> float:
        """Resolved actuation bound (N); always set after __post_init__."""
        assert self.max_force_n is not None
        return float(self.max_force_n)


@dataclass
class MicrorobotState:
    """Instantaneous state of a microrobot inside the vascular twin."""

    pos: np.ndarray
    t: float = 0.0
    segment_id: str = ""
    wall_clearance_m: float = 0.0
    pressure_mmhg: float = 0.0
    reynolds_number: float = 0.0
    collided: bool = False          # touched the wall at any point during the last step / period
    in_contact: bool = False        # touching the wall at the end of the last physics sub-step
    contact_onsets: int = 0         # free -> contact transitions during the last step / control period
    min_clearance_m: float = math.inf  # minimum clearance over the sub-steps of the last period
    last_geom: GeometryQuery | None = field(default=None, repr=False, compare=False)
    last_v_flow: np.ndarray | None = field(default=None, repr=False, compare=False)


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
    Overdamped Langevin integrator (Euler-Maruyama) enforcing vascular wall constraints:
        dx = [V_flow(x, t) + M(h) F_act / gamma] dt + sqrt(2 D dt) M(h)^(1/2) eta
    where M(h) is the anisotropic near-wall mobility (parallel / normal to the wall).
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
    def max_self_speed(self) -> float:
        """Free-space actuation speed F_max / gamma (m / s)."""
        return self.cfg.force_limit_n / self.stokes_drag_coeff

    @property
    def momentum_relaxation_time(self) -> float:
        """Inertial relaxation timescale tau = m / gamma (seconds); tau << dt justifies overdamped SDE."""
        mass = (4.0 / 3.0) * math.pi * (self.cfg.radius_m ** 3) * self.cfg.density_kg_m3
        return mass / self.stokes_drag_coeff

    def create_state(self, pos: np.ndarray, t: float = 0.0) -> MicrorobotState:
        """Initialize a valid MicrorobotState inside the vessel lumen at passive equilibrium."""
        pos_arr = np.asarray(pos, dtype=np.float64).reshape(3)
        pos_clamped, geom, projected = self._enforce_wall_constraint(pos_arr, t)
        v_flow, p_pa, _ = self.hemo.evaluate(pos_clamped, t, geom=geom)
        clearance = geom.wall_clearance - self.cfg.radius_m
        touching = projected or clearance <= self.cfg.wall_margin_m + CONTACT_TOL_M
        return MicrorobotState(
            pos=pos_clamped,
            t=t,
            segment_id=geom.segment_id,
            wall_clearance_m=clearance,
            pressure_mmhg=p_pa / self.env.MMHG_TO_PA,
            reynolds_number=0.0,
            collided=touching,
            in_contact=touching,
            contact_onsets=int(touching),
            min_clearance_m=clearance,
            last_geom=geom,
            last_v_flow=v_flow,
        )

    def _compute_reynolds(self, rel_speed: float) -> float:
        """Particle Reynolds number Re = rho * |v_rel| * (2 * R_bot) / mu."""
        return float(
            (self.hemo.cfg.blood_density * rel_speed * (2.0 * self.cfg.radius_m))
            / max(self.env.blood_viscosity, 1e-12)
        )

    def _enforce_wall_constraint(self, pos: np.ndarray, t: float = 0.0) -> tuple[np.ndarray, GeometryQuery, bool]:
        """
        Enforce lumen containment: d_perp <= R(s) - R_bot - wall_margin_m in the governing tube,
        plus optional exact watertight CT surface-mesh containment when `enforce_mesh_containment`
        is active and `env.has_surface_sdf` is available.
        Returns (constrained_pos, updated_query, collided).
        """
        cur_pos = pos
        collided = False
        use_mesh = self.cfg.enforce_mesh_containment and getattr(self.env, "has_surface_sdf", False)
        n_iters = 8 if use_mesh else 2
        margin = self.cfg.radius_m + self.cfg.wall_margin_m
        geom = self.hemo.geometry_at(cur_pos, t)
        for _ in range(n_iters):
            r_allowed = max(1e-7, geom.local_radius - margin)
            tube_ok = geom.radial_distance <= r_allowed + 1e-12
            if not tube_ok:
                collided = True
                radial_dir = geom.radial_vector / max(geom.radial_distance, 1e-15)
                cur_pos = geom.centerline_point + radial_dir * r_allowed
                geom = self.hemo.geometry_at(cur_pos, t)
            if not use_mesh:
                if tube_ok:
                    return cur_pos, geom, collided
                continue
            sdf_m, normal = self.env.surface_signed_distance(cur_pos)
            gap = sdf_m + margin
            if gap <= 1e-9 and tube_ok:
                return cur_pos, geom, collided
            if gap > 1e-9:
                collided = True
                cur_pos = cur_pos - (gap + 1e-7) * normal
                geom = self.hemo.geometry_at(cur_pos, t)
        return cur_pos, geom, collided

    def _mobility_split(self, geom: GeometryQuery) -> tuple[np.ndarray | None, float, float]:
        """Return (outward wall normal or None, parallel mobility, normal mobility) at `geom`."""
        if not self.cfg.enable_wall_hindrance or geom.radial_distance <= 1e-12:
            return None, 1.0, 1.0
        normal = geom.radial_vector / geom.radial_distance
        gap = geom.local_radius - geom.radial_distance
        m_par, m_perp = wall_mobility_factors(self.cfg.radius_m, gap)
        return normal, m_par, m_perp

    def clip_force(self, actuation_force_n: np.ndarray) -> np.ndarray:
        """Clip a commanded force vector to the actuation ball ||F|| <= F_max."""
        force = np.asarray(actuation_force_n, dtype=np.float64).reshape(3)
        f_mag = float(np.linalg.norm(force))
        f_max = self.cfg.force_limit_n
        if f_mag > f_max and f_mag > 0.0:
            force = force * (f_max / f_mag)
        return force

    def step(
        self,
        state: MicrorobotState,
        actuation_force_n: np.ndarray,
        dt: float,
    ) -> tuple[MicrorobotState, np.ndarray, np.ndarray, np.ndarray]:
        """
        Advance the microrobot by one Euler-Maruyama step of length dt under flow advection,
        bounded actuation, wall-hindered mobility, Brownian noise and wall constraints.

        The flow is always re-evaluated from the current field, so a state created before a
        hydraulic change (e.g. balloon inflation) is advected by the new flow.

        Returns:
            (next_state, clipped_force_n, v_flow, v_bot_effective)
        """
        geom_cur = state.last_geom or self.env.query_geometry(state.pos)
        v_flow, _, _ = self.hemo.evaluate(state.pos, state.t, geom=geom_cur)
        return self._step(state, self.clip_force(actuation_force_n), dt, v_flow)

    def _step(
        self,
        state: MicrorobotState,
        force: np.ndarray,
        dt: float,
        v_flow: np.ndarray,
    ) -> tuple[MicrorobotState, np.ndarray, np.ndarray, np.ndarray]:
        """One Euler-Maruyama step given an already clipped force and the flow at state.pos."""
        geom_cur = state.last_geom or self.env.query_geometry(state.pos)
        gamma = self.stokes_drag_coeff
        normal, m_par, m_perp = self._mobility_split(geom_cur)
        if normal is None:
            v_act = force / gamma
        else:
            f_n = float(np.dot(force, normal)) * normal
            v_act = (m_par * (force - f_n) + m_perp * f_n) / gamma

        noise = np.zeros(3, dtype=np.float64)
        if self.cfg.enable_brownian and dt > 0.0 and self.cfg.temperature_k > 0.0:
            sigma = math.sqrt(2.0 * self.diffusivity * dt)
            xi = self.rng.normal(0.0, sigma, size=3)
            if normal is None:
                noise = xi
            else:
                xi_n = float(np.dot(xi, normal)) * normal
                noise = math.sqrt(m_par) * (xi - xi_n) + math.sqrt(m_perp) * xi_n

        def _advect_vel(vf: np.ndarray, geom_q: GeometryQuery, n_vec: np.ndarray | None) -> np.ndarray:
            if not self.cfg.enable_wall_hindrance or n_vec is None:
                return vf
            lag = advection_lag_factor(self.cfg.radius_m, geom_q.wall_clearance)
            vf_n = float(np.dot(vf, n_vec)) * n_vec
            return lag * (vf - vf_n) + vf_n

        v_adv = _advect_vel(v_flow, geom_cur, normal)
        pos_cand = state.pos + (v_adv + v_act) * dt + noise
        if state.wall_clearance_m < 100.0e-6 and dt > 0.0:
            # Heun predictor-corrector on the flow drift near the wall where radial
            # velocity gradients and vessel curvature are steepest.
            pos_pred, geom_pred, _ = self._enforce_wall_constraint(state.pos + (v_adv + v_act) * dt, state.t + dt)
            v_flow_pred, _, _ = self.hemo.evaluate(pos_pred, state.t + dt, geom=geom_pred)
            n_pred, _, _ = self._mobility_split(geom_pred)
            v_adv_pred = _advect_vel(v_flow_pred, geom_pred, n_pred)
            pos_cand = state.pos + (0.5 * (v_adv + v_adv_pred) + v_act) * dt + noise
        pos_next, geom_next, projected = self._enforce_wall_constraint(pos_cand, state.t + dt)

        t_next = state.t + dt
        v_flow_next, p_pa_next, _ = self.hemo.evaluate(pos_next, t_next, geom=geom_next)
        v_bot_eff = (pos_next - state.pos) / max(dt, 1e-12)
        v_rel = float(np.linalg.norm(v_bot_eff - v_flow))
        re_bot = self._compute_reynolds(v_rel)

        clearance = geom_next.wall_clearance - self.cfg.radius_m
        # Contact is a geometric state (resting on the wall counts), not only a projection event
        touching = projected or clearance <= self.cfg.wall_margin_m + CONTACT_TOL_M
        next_state = MicrorobotState(
            pos=pos_next,
            t=t_next,
            segment_id=geom_next.segment_id,
            wall_clearance_m=clearance,
            pressure_mmhg=p_pa_next / self.env.MMHG_TO_PA,
            reynolds_number=re_bot,
            collided=touching,
            in_contact=touching,
            contact_onsets=int(touching and not state.in_contact),
            min_clearance_m=clearance,
            last_geom=geom_next,
            last_v_flow=v_flow_next,
        )
        return next_state, force, v_flow, v_bot_eff

    def advance(
        self,
        state: MicrorobotState,
        actuation_force_n: np.ndarray,
        dt: float,
        max_disp_m: float = 2.0e-4,
        max_substeps: int = 400,
    ) -> tuple[MicrorobotState, np.ndarray, np.ndarray, np.ndarray]:
        """
        Hold `actuation_force_n` for one control period `dt`, integrating with adaptive
        Euler-Maruyama sub-steps. Before every sub-step the step length is re-chosen from the
        *current* local flow and radius so the deterministic drift (flow + actuation, with a
        1.5x allowance for flow changes within the sub-step) moves at most
        min(max_disp_m, R/4). Brownian increments are not part of this bound; they are
        ~sqrt(2 D h), i.e. nanometres for micron-scale robots.

        Returns (next_state, clipped_force_n, v_flow_at_start, mean_bot_velocity). The returned
        state aggregates the period: `collided` is True if any sub-step touched the wall,
        `contact_onsets` counts free -> contact transitions, `min_clearance_m` is the minimum
        clearance over all sub-steps, and `in_contact` reflects the final sub-step only.

        Raises ValueError if dt is not positive and finite, or if honouring the displacement
        bound needs more than `max_substeps` sub-steps (only reachable with a very long dt).
        """
        if not (math.isfinite(dt) and dt > 0.0):
            raise ValueError(f"dt must be positive and finite, got {dt}")
        if not (math.isfinite(max_disp_m) and max_disp_m > 0.0):
            raise ValueError(f"max_disp_m must be positive and finite, got {max_disp_m}")
        force = self.clip_force(actuation_force_n)
        # Refresh the flow at the entry point: the field may have changed since `state` was
        # made (hydraulics, waveform). Within this call the field is fixed, so each sub-step
        # reuses the flow its predecessor evaluated at its end point.
        geom0 = state.last_geom or self.env.query_geometry(state.pos)
        v_flow0, _, _ = self.hemo.evaluate(state.pos, state.t, geom=geom0)
        cur = replace(state, last_geom=geom0, last_v_flow=v_flow0)
        v_self = self.max_self_speed

        start_pos = state.pos.copy()
        any_collision = False
        onsets = 0
        min_clear = math.inf
        t_rem = dt
        n_sub = 0
        while t_rem > 0.0:
            assert cur.last_geom is not None and cur.last_v_flow is not None
            disp_cap = min(max_disp_m, 0.25 * cur.last_geom.local_radius)
            if cur.wall_clearance_m < 100.0e-6:
                disp_cap = min(disp_cap, 5.0e-5)
            drift = 1.5 * float(np.linalg.norm(cur.last_v_flow)) + v_self
            h = t_rem if drift <= 0.0 else min(t_rem, disp_cap / drift)
            if t_rem - h <= 1e-9 * dt:
                h = t_rem
            n_sub += 1
            if n_sub > max_substeps:
                raise ValueError(
                    f"dt={dt} s needs more than max_substeps={max_substeps} sub-steps to keep each "
                    f"below {disp_cap:.2e} m; use a shorter control period"
                )
            cur, _, _, _ = self._step(cur, force, h, cur.last_v_flow)
            any_collision = any_collision or cur.collided
            onsets += cur.contact_onsets
            min_clear = min(min_clear, cur.wall_clearance_m)
            t_rem -= h
        cur.collided = any_collision
        cur.contact_onsets = onsets
        cur.min_clearance_m = min_clear
        v_mean = (cur.pos - start_pos) / dt
        return cur, force, v_flow0, v_mean

    def simulate(
        self,
        start_pos: np.ndarray,
        controller_fn: Callable[[MicrorobotState, DigitalVascularEnv], np.ndarray],
        dt: float = 2.0e-2,
        max_steps: int = 1500,
        stop_at_distal_tip: str | None = None,
        goal_tol_m: float = 1.5e-3,
        stop_at_any_outlet: bool = False,
    ) -> SimulationTrace:
        """
        Roll out a closed-loop microrobot trajectory (control period dt) with full telemetry.
        Stops early at `stop_at_distal_tip`, or at any outlet if `stop_at_any_outlet` is set;
        otherwise runs exactly `max_steps` control periods. `wall_clearances_m` records the
        minimum clearance within each period.
        """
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
            state, f_applied, v_flow, v_bot = self.advance(state, f_cmd, dt)

            times.append(state.t)
            positions.append(state.pos.copy())
            bot_vels.append(v_bot)
            flow_vels.append(v_flow)
            forces.append(f_applied)
            pressures.append(state.pressure_mmhg)
            clearances.append(state.min_clearance_m)
            reynolds.append(state.reynolds_number)
            collisions.append(state.collided)
            segments.append(state.segment_id)

            if goal_pos is not None and np.linalg.norm(state.pos - goal_pos) <= goal_tol_m:
                break
            if stop_at_any_outlet and self.env.terminal_outlet_of(state.segment_id) is not None:
                seg = self.env.segments[state.segment_id]
                geom = state.last_geom
                if geom is not None and geom.s_arc >= seg.length - goal_tol_m:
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
