"""
clinical_bc.py — Patient-Specific SimVascular Coronary Lumped-Parameter Hemodynamics
====================================================================================
Solves the NIH SimVascular clinical boundary-condition circuit (Kim et al., Ann. Biomed. Eng.
38(10):3195-3209, 2010) extracted from `0066_H_CORO_H` (`exported_assets/vmr_0066_clinical_bc.json`):

  1. Systemic Aortic 3-Element Windkessel (`rcrt.dat`: R_p, C_ao, R_d) driven by the patient's
     prescribed ascending-aortic cardiac-output waveform (`inflow.flow`: 5.00 L/min, T = 1.0 s).
  2. 24 Coupled 5-Element Intramyocardial Coronary Windkessels (`cort.dat`: R_a, C_a, R_am, C_im,
     R_v driven by ventricular intramyocardial compression P_im(t)):
         (p0 + p1 d/dt + p2 d^2/dt^2) P(t)
             = (q0 + q1 d/dt + q2 d^2/dt^2) Q(t) + (b0 + b1 d/dt + b2 d^2/dt^2) P_im(t)
  3. Coupled 1D Epicardial Tree + Elastic Arterial Storage (`ClinicalCoronaryLPN`), drop-in
     compatible with `PulseNetwork` (`sample(edge_id, t)` and `area_rate(edge_id, t)`), replacing:
       - the synthetic piecewise-sine coronary waveform,
       - the overestimated 238.6 mL/min (3.98 mL/s) uniform left-coronary inflow, and
       - the purely geometric r^3 outlet conductance heuristic
     with the solved clinical diastolic-dominant coronary flow (~134.1 mL/min LCA, ~91.7 mL/min
     RCA, 4.52% of cardiac output; aortic pressure 128.1 / 86.7 mmHg) and IVUS-calibrated human
     epicardial arterial area distensibility.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Human epicardial coronary cross-sectional area distensibility D = (1/A) dA/dP:
# Healthy proximal/mid LAD & LCx exhibit ~6-8% lumen area pulsatility across a ~40 mmHg pulse
# pressure in intracoronary ultrasound (IVUS) studies (Alfonso et al., Am. Heart J. 1994;
# Jeremias et al., Am. Heart J. 2000): 0.08 / (40 * 133.322 Pa) = 1.50e-5 Pa^-1.
# Atherosclerotic / calcified CAD segments exhibit ~3x stiffer walls (~0.50e-5 Pa^-1).
HUMAN_CORONARY_COMPLIANCE_HEALTHY_PER_PA = 1.5e-5
HUMAN_CORONARY_COMPLIANCE_CAD_PER_PA = 0.5e-5

# Clinical left-coronary resting mean inflow solved from SimVascular 0066_H_CORO_H (2.234 mL/s = 134.1 mL/min).
CLINICAL_RESTING_LCA_INFLOW_M3S = 2.2343e-6

# Physiological epicardial coronary wall shear stress reference (~1.5 Pa; Malek et al., JAMA 1999):
# Q_murray(r) = tau_w * pi * r^3 / (4 * mu). Used to prevent unphysical m/s inlet jets when a
# patient segmentation starts distally past an unsegmented ostium (e.g. 0076_H_CORO_CAD, r = 1.13 mm).
PHYSIOLOGICAL_ROOT_WSS_PA = 1.5


@dataclass(frozen=True)
class SystemicCoronarySummary:
    """Cycle summary of the solved SimVascular aortic + 24-outlet coronary LPN."""

    period_s: float
    cardiac_output_l_min: float
    aortic_mean_mmhg: float
    aortic_systolic_mmhg: float
    aortic_diastolic_mmhg: float
    lca_mean_ml_s: float
    lca_mean_ml_min: float
    lca_min_ml_s: float
    lca_max_ml_s: float
    rca_mean_ml_s: float
    rca_mean_ml_min: float
    coronary_fraction_of_co: float
    territory_mean_ml_min: dict[str, float]


def load_clinical_bc_data(bc_path: str | Path | None = None) -> dict:
    """Load `exported_assets/vmr_0066_clinical_bc.json`."""
    if bc_path is None:
        bc_path = Path(__file__).resolve().parent.parent / "exported_assets" / "vmr_0066_clinical_bc.json"
    path = Path(bc_path)
    if not path.exists():
        raise FileNotFoundError(f"Missing clinical boundary-condition asset: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def solve_systemic_coronary_lpn(
    bc_data: dict, steps: int = 256
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray], SystemicCoronarySummary]:
    """
    Solve the coupled periodic Aortic RCR + 24-outlet Kim et al. (2010) coronary Windkessel system
    in exact Fourier space on `steps` uniform phase samples over `[0, T)`.

    Returns:
        t_grid: (steps,) time points in `[0, T)` (s)
        p_ao_pa: (steps,) ascending aortic root pressure (Pa)
        q_lca_m3s: (steps,) total left-coronary inflow waveform (m^3/s)
        territory_flows_m3s: dict mapping each territory (`lad_dist_tip`, ..., `RCA`) to (steps,) flow (m^3/s)
        summary: SystemicCoronarySummary with physiological metrics
    """
    if steps < 16:
        raise ValueError(f"steps must be >= 16, got {steps}")

    period_s = float(bc_data["period_s"])
    t_src = np.asarray(bc_data["t_s"], dtype=np.float64)
    q_ao_src = np.asarray(bc_data["aortic_inflow_m3s"], dtype=np.float64)

    t_grid = np.linspace(0.0, period_s, steps, endpoint=False)
    # Periodic linear interpolation from t_src onto t_grid
    t_ext = np.append(t_src, period_s)
    q_ao = np.interp(t_grid, t_ext, np.append(q_ao_src, q_ao_src[0]))

    dt = period_s / steps
    freqs = np.fft.rfftfreq(steps, d=dt)
    s = 2j * math.pi * freqs

    rcr = bc_data["aortic_rcr_si"]
    rp = float(rcr["rp_pa_s_m3"])
    c_ao = float(rcr["c_m3_per_pa"])
    rd = float(rcr["rd_pa_s_m3"])

    z_ao = rp + rd / (1.0 + s * c_ao * rd)
    y_tot = 1.0 / z_ao
    i_pim_tot = np.zeros_like(s, dtype=np.complex128)
    q_ao_hat = np.fft.rfft(q_ao)

    outlet_freq_terms: list[tuple[str, np.ndarray, np.ndarray]] = []
    for out in bc_data["coronary_outlets"]:
        pim_src = np.asarray(out["pim_pa"], dtype=np.float64)
        pim = np.interp(t_grid, t_ext, np.append(pim_src, pim_src[0]))
        pim_hat = np.fft.rfft(pim)

        qp = float(out["p0"]) + float(out["p1"]) * s + float(out["p2"]) * (s**2)
        qq = float(out["q0"]) + float(out["q1"]) * s + float(out["q2"]) * (s**2)
        qb = float(out["b0"]) + float(out["b1"]) * s + float(out["b2"]) * (s**2)

        y_k = qp / qq
        i_k = (qb / qq) * pim_hat
        y_tot = y_tot + y_k
        i_pim_tot = i_pim_tot + i_k
        outlet_freq_terms.append((str(out["territory_tip"]), y_k, i_k))

    p_ao_hat = (q_ao_hat + i_pim_tot) / y_tot
    p_ao_pa = np.fft.irfft(p_ao_hat, n=steps)

    territory_flows: dict[str, np.ndarray] = {}
    for tip, y_k, i_k in outlet_freq_terms:
        q_k = np.fft.irfft(y_k * p_ao_hat - i_k, n=steps)
        territory_flows[tip] = territory_flows.get(tip, np.zeros(steps, dtype=np.float64)) + q_k

    q_rca = territory_flows.get("RCA", np.zeros(steps, dtype=np.float64))
    q_lca = np.zeros(steps, dtype=np.float64)
    for tip, q_arr in territory_flows.items():
        if tip != "RCA":
            q_lca = q_lca + q_arr

    mmhg = 133.322368
    p_ao_mmhg = p_ao_pa / mmhg
    co_m3s = float(np.mean(q_ao))
    lca_mean_ml_s = float(np.mean(q_lca) * 1e6)
    rca_mean_ml_s = float(np.mean(q_rca) * 1e6)

    summary = SystemicCoronarySummary(
        period_s=period_s,
        cardiac_output_l_min=co_m3s * 60.0 * 1e3,
        aortic_mean_mmhg=float(np.mean(p_ao_mmhg)),
        aortic_systolic_mmhg=float(np.max(p_ao_mmhg)),
        aortic_diastolic_mmhg=float(np.min(p_ao_mmhg)),
        lca_mean_ml_s=lca_mean_ml_s,
        lca_mean_ml_min=lca_mean_ml_s * 60.0,
        lca_min_ml_s=float(np.min(q_lca) * 1e6),
        lca_max_ml_s=float(np.max(q_lca) * 1e6),
        rca_mean_ml_s=rca_mean_ml_s,
        rca_mean_ml_min=rca_mean_ml_s * 60.0,
        coronary_fraction_of_co=float((np.mean(q_lca) + np.mean(q_rca)) / max(co_m3s, 1e-18)),
        territory_mean_ml_min={
            tip: float(np.mean(arr) * 1e6 * 60.0) for tip, arr in sorted(territory_flows.items())
        },
    )
    return t_grid, p_ao_pa, q_lca, territory_flows, summary


class ClinicalCoronaryLPN:
    """
    Coupled 1D epicardial arterial network + elastic wall compliance + SimVascular Kim et al. (2010)
    intramyocardial coronary outlet boundary conditions.

    Exposes the exact same `sample(edge_id, t)` -> `(q_in, q_out, p_mid_pa, area_ratio)` and
    `area_rate(edge_id, t)` interface as `PulseNetwork` so `HemodynamicField` and `moving_walls`
    work seamlessly.
    """

    def __init__(
        self,
        field,
        bc_data: dict | None = None,
        compliance: float = HUMAN_CORONARY_COMPLIANCE_HEALTHY_PER_PA,
        steps: int = 256,
        flow_scale: float = 1.0,
    ) -> None:
        if not math.isfinite(compliance) or compliance < 0.0 or steps < 16:
            raise ValueError("Invalid arterial compliance or phase resolution")
        if not math.isfinite(flow_scale) or flow_scale < 0.0:
            raise ValueError(f"flow_scale must be finite and non-negative, got {flow_scale}")

        self.bc_data = bc_data if bc_data is not None else load_clinical_bc_data()
        env = field.env
        self.hz = float(field.cfg.heart_rate_hz)
        self.steps = int(steps)
        self.dt = 1.0 / (self.hz * self.steps)
        self.compliance = float(compliance)
        self.flow_scale = float(flow_scale)

        # Solve systemic aortic pressure and unoccluded coronary boundary spectra on `steps` phase bins
        _, p_ao_pa, _, _, self.systemic_summary = solve_systemic_coronary_lpn(
            self.bc_data, steps=self.steps
        )

        # Time-scale frequencies to match `field.cfg.heart_rate_hz` (allows tachycardia/shift tests)
        base_period = float(self.bc_data["period_s"])
        t_phase = np.linspace(0.0, base_period, self.steps, endpoint=False)
        t_ext = np.append(np.asarray(self.bc_data["t_s"], dtype=np.float64), base_period)

        freqs = np.fft.rfftfreq(self.steps, d=self.dt)
        s = 2j * math.pi * freqs
        n_freq = len(freqs)

        # Group SimVascular LCA outlet admittances Y_tip(w) and intramyocardial sources I_tip(w)
        lca_outlets = [o for o in self.bc_data["coronary_outlets"] if o["territory_tip"] != "RCA"]
        tip_y: dict[str, np.ndarray] = {}
        tip_i: dict[str, np.ndarray] = {}
        for out in lca_outlets:
            tip = str(out["territory_tip"])
            pim_src = np.asarray(out["pim_pa"], dtype=np.float64)
            pim = np.interp(t_phase, t_ext, np.append(pim_src, pim_src[0]))
            pim_hat = np.fft.rfft(pim)
            qp = float(out["p0"]) + float(out["p1"]) * s + float(out["p2"]) * (s**2)
            qq = float(out["q0"]) + float(out["q1"]) * s + float(out["q2"]) * (s**2)
            qb = float(out["b0"]) + float(out["b1"]) * s + float(out["b2"]) * (s**2)
            tip_y[tip] = tip_y.get(tip, np.zeros(n_freq, dtype=np.complex128)) + (qp / qq)
            tip_i[tip] = tip_i.get(tip, np.zeros(n_freq, dtype=np.complex128)) + ((qb / qq) * pim_hat)

        # Fallback for non-0066 trees whose outlet names differ from 0066's 6 tips:
        # distribute the pooled clinical LCA microvascular admittance across outlets in proportion
        # to each outlet's distal Murray r^3 conductance, preserving clinical diastolic P_im(t) dynamics!
        y_lca_pool = sum(tip_y.values(), np.zeros(n_freq, dtype=np.complex128))
        i_lca_pool = sum(tip_i.values(), np.zeros(n_freq, dtype=np.complex128))

        nodes = list(env.graph.nodes)
        edges = list(env.segments.values())
        n_nodes = len(nodes)
        size = n_nodes + len(edges)

        g_base = np.zeros((size, size), dtype=np.float64)
        cap = np.zeros(size, dtype=np.float64)
        self.index: dict[str, tuple[int, int, int]] = {}

        outlet_r3: dict[str, float] = {}
        for i, e in enumerate(edges, n_nodes):
            a, b = nodes.index(e.u), nodes.index(e.v)
            self.index[e.edge_id] = (a, i, b)
            k_half = 2.0 / e.hydraulic_resistance
            for j in (a, b):
                g_base[i, i] += k_half
                g_base[j, j] += k_half
                g_base[i, j] -= k_half
                g_base[j, i] -= k_half
            r = e.local_radii
            vol = (math.pi / 3.0) * float((r[:-1] ** 2 + r[:-1] * r[1:] + r[1:] ** 2) @ e.sub_lengths)
            cap[i] = self.compliance * vol
            if e.v in env.outlet_nodes:
                outlet_r3[e.v] = float(r[-1] ** 3)

        all_tips_match = set(env.outlet_nodes).issubset(set(tip_y.keys()))
        total_r3 = max(sum(outlet_r3.values()), 1e-30)

        outlet_y_node: dict[int, np.ndarray] = {}
        outlet_i_node: dict[int, np.ndarray] = {}
        for out_node in env.outlet_nodes:
            b_idx = nodes.index(out_node)
            if all_tips_match:
                outlet_y_node[b_idx] = tip_y[out_node]
                outlet_i_node[b_idx] = tip_i[out_node]
            else:
                w_share = outlet_r3[out_node] / total_r3
                outlet_y_node[b_idx] = w_share * y_lca_pool
                outlet_i_node[b_idx] = w_share * i_lca_pool

        # Solve unoccluded coupled 1D-tree + 0D-coronary system with Dirichlet root P_root = P_ao(t)
        root_idx = nodes.index("root")
        p_ao_hat = np.fft.rfft(p_ao_pa)
        p_hat_rest = np.zeros((n_freq, size), dtype=np.complex128)

        for kf in range(n_freq):
            sys_mat = g_base.astype(np.complex128) + np.diag(s[kf] * cap)
            rhs = np.zeros(size, dtype=np.complex128)
            for b_idx, y_arr in outlet_y_node.items():
                sys_mat[b_idx, b_idx] += y_arr[kf]
                rhs[b_idx] += outlet_i_node[b_idx][kf]

            # Add any steady/pulsatile bypass-graft collateral inflow sources registered on env
            for g_node, q_graft_mean in getattr(env, "nodal_graft_inflows_m3s", {}).items():
                if g_node in nodes and g_node != "root":
                    g_idx = nodes.index(g_node)
                    if kf == 0:
                        rhs[g_idx] += q_graft_mean * self.steps

            # Enforce root pressure P_root(w) = P_ao(w) (scaled if native ostium is truncated)
            inflow_scale = getattr(env, "clinical_root_flow_fraction", 1.0)
            if abs(inflow_scale - 1.0) < 1e-9 and abs(self.flow_scale - 1.0) < 1e-9:
                sys_mat[root_idx, :] = 0.0
                sys_mat[root_idx, root_idx] = 1.0
                rhs[root_idx] = p_ao_hat[kf]
                p_hat_rest[kf] = np.linalg.solve(sys_mat, rhs)
            else:
                # First solve full-ostium reference to get the physiological ostial flow waveform,
                # then prescribe scaled ostial flow (proximal balloon occlusion or truncated ostium).
                sys_ref = sys_mat.copy()
                rhs_ref = rhs.copy()
                sys_ref[root_idx, :] = 0.0
                sys_ref[root_idx, root_idx] = 1.0
                rhs_ref[root_idx] = p_ao_hat[kf]
                p_ref = np.linalg.solve(sys_ref, rhs_ref)
                # Net root outflow in reference state:
                q_root_ref = np.dot(g_base[root_idx], p_ref)
                eff_scale = self.flow_scale * inflow_scale
                # Scale driving intramyocardial pump term at occluded flow so closed balloon
                # doesn't cause unphysical zero-mean sloshing against a blocked ostium
                rhs_scaled = rhs * eff_scale
                # Preserve unoccluded graft inflows even during proximal LMCA balloon occlusion
                # if grafts originate directly from the aorta/LIMA!
                for g_node, q_graft_mean in getattr(env, "nodal_graft_inflows_m3s", {}).items():
                    if g_node in nodes and g_node != "root" and kf == 0:
                        g_idx = nodes.index(g_node)
                        rhs_scaled[g_idx] = q_graft_mean * self.steps
                rhs_scaled[root_idx] = eff_scale * q_root_ref
                p_hat_rest[kf] = np.linalg.solve(sys_mat, rhs_scaled)

        p_time = np.fft.irfft(p_hat_rest, n=self.steps, axis=0)
        # Anchor mean root pressure under severe balloon occlusion to physiological distal coronary
        # wedge pressure (~25 mmHg at 2% flow) -> smooth interpolation to P_ao at 100% flow.
        if abs(self.flow_scale - 1.0) >= 1e-9:
            wedge_pa = (25.0 + 80.0 * min(self.flow_scale, 1.0)) * env.MMHG_TO_PA
            p_time = p_time + (wedge_pa - float(np.mean(p_time[:, root_idx])))

        self.series: dict[str, np.ndarray] = {}
        self.mean_edge_flows_m3s: dict[str, float] = {}
        for e in edges:
            a, i, b = self.index[e.edge_id]
            qin = 2.0 * (p_time[:, a] - p_time[:, i]) / e.hydraulic_resistance
            qout = 2.0 * (p_time[:, i] - p_time[:, b]) / e.hydraulic_resistance
            area = 1.0 + self.compliance * (p_time[:, i] - float(np.mean(p_time[:, i])))
            if float(np.min(area)) <= 0.0:
                raise ValueError(f"Non-positive vessel area ratio on edge '{e.edge_id}'")
            self.series[e.edge_id] = np.column_stack((qin, qout, p_time[:, i], area))
            self.mean_edge_flows_m3s[e.edge_id] = float(0.5 * np.mean(qin + qout))

        inlet_eid = env.inlet_segment_id()
        self.inlet_waveform_m3s = 0.5 * (
            self.series[inlet_eid][:, 0] + self.series[inlet_eid][:, 1]
        )

    def sync_env_mean_flows(self, env) -> None:
        """Write cycle-mean clinical LPN flows & pressures back to `env.segments` and `env.graph`."""
        from dataclasses import replace

        for eid, seg in list(env.segments.items()):
            arr = self.series[eid]
            q_mean = float(0.5 * np.mean(arr[:, 0] + arr[:, 1]))
            p_mid = float(np.mean(arr[:, 2]))
            dp = q_mean * seg.hydraulic_resistance
            env.segments[eid] = replace(
                seg,
                flow_rate=q_mean,
                p_start_pa=p_mid + 0.5 * dp,
                p_end_pa=p_mid - 0.5 * dp,
            )
            env.graph.edges[seg.u, seg.v]["flow_rate"] = q_mean
            env.graph.edges[seg.u, seg.v]["delta_p_pa"] = dp

    def sample(self, edge: str, t: float) -> np.ndarray:
        phase = ((t * self.hz) % 1.0) * self.steps
        i = int(phase)
        frac = phase - i
        arr = self.series[edge]
        return arr[i % self.steps] * (1.0 - frac) + arr[(i + 1) % self.steps] * frac

    def area_rate(self, edge: str, t: float) -> float:
        i = int(((t * self.hz) % 1.0) * self.steps) % self.steps
        arr = self.series[edge]
        return float((arr[(i + 1) % self.steps, 3] - arr[i, 3]) / self.dt)
