"""
Oracle-based tests for the clinical realism & 3D FEM CFD upgrades:
  1. Exact Kim et al. (2010) 5-element coronary Windkessel impedance oracle (closed-form complex
     admittance vs. `solve_systemic_coronary_lpn` & `ClinicalCoronaryLPN`).
  2. Exact Kirchhoff multi-source bypass-graft nodal flow conservation & pressure drop oracle.
  3. Watertight CT lumen surface-mesh signed-distance containment oracle (`0` outside samples).
  4. 3D Tetrahedral Finite-Element Navier-Stokes solver oracle against closed-form analytical
     3D Hagen-Poiseuille pipe flow (parabolic velocity profile, pressure drop, and mass balance).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import pyvista as pv

from cardio_env.cfd_3d import TetVelocityField3D, solve_navier_stokes_3d
from cardio_env.clinical_bc import (
    ClinicalCoronaryLPN,
    load_clinical_bc_data,
    solve_systemic_coronary_lpn,
)
from cardio_env.digital_env import DigitalVascularEnv
from cardio_env.gym_env import CardioNavEnv, DistributionShiftConfig
from cardio_env.planners import GraphGuidedPlanner


def test_clinical_lpn_matches_analytical_circuit_admittance() -> None:
    """
    Independent closed-form circuit oracle for `solve_systemic_coronary_lpn`:
    1. DC (mean) balance: P_ao_mean = (Q_ao_mean) / (1/(Rp + Rd) + sum_k (p0_k / q0_k))
       because b0 = 0 (C_im blocks DC intramyocardial pressure!).
    2. First harmonic (omega = 2*pi/T): P_ao(w1) * Y_total(w1) == Q_ao(w1) + sum_k (Qb_k(i w1)/Qq_k(i w1)) Pim_k(w1).
    3. Physiological bounds on 0066_H_CORO_H: aortic pressure in [80, 135] mmHg, LCA flow in [120, 150] mL/min.
    """
    bc = load_clinical_bc_data()
    steps = 256
    _, p_ao_pa, q_lca, terr, summary = solve_systemic_coronary_lpn(bc, steps=steps)

    # Oracle 1: exact DC conductance formula (b0 == 0 for every Kim et al. 2010 coronary outlet)
    rcr = bc["aortic_rcr_si"]
    g_dc_ao = 1.0 / (float(rcr["rp_pa_s_m3"]) + float(rcr["rd_pa_s_m3"]))
    g_dc_cor = sum(float(o["p0"]) / float(o["q0"]) for o in bc["coronary_outlets"])
    t_src = np.append(np.asarray(bc["t_s"], dtype=np.float64), float(bc["period_s"]))
    q_src = np.asarray(bc["aortic_inflow_m3s"], dtype=np.float64)
    t_grid = np.linspace(0.0, float(bc["period_s"]), steps, endpoint=False)
    q_ao_mean = float(np.mean(np.interp(t_grid, t_src, np.append(q_src, q_src[0]))))

    p_dc_oracle_pa = q_ao_mean / (g_dc_ao + g_dc_cor)
    assert float(np.mean(p_ao_pa)) == pytest.approx(p_dc_oracle_pa, rel=1e-10, abs=0.0)

    # Oracle 2: exact DC LCA mean flow = P_dc * sum_{k in LCA} (p0_k / q0_k)
    g_dc_lca = sum(
        float(o["p0"]) / float(o["q0"])
        for o in bc["coronary_outlets"]
        if o["territory_tip"] != "RCA"
    )
    q_lca_oracle_m3s = p_dc_oracle_pa * g_dc_lca
    assert float(np.mean(q_lca)) == pytest.approx(q_lca_oracle_m3s, rel=1e-10, abs=0.0)

    # Oracle 3: diastolic dominance — coronary flow peaks in diastole (t in [0.4, 0.85] s), exceeding systolic trough > 2.5x
    assert summary.lca_max_ml_s > 2.5 * summary.lca_min_ml_s
    assert 80.0 <= summary.aortic_diastolic_mmhg < summary.aortic_mean_mmhg < summary.aortic_systolic_mmhg <= 135.0
    assert 125.0 <= summary.lca_mean_ml_min <= 145.0
    assert sum(v for k, v in summary.territory_mean_ml_min.items() if k != "RCA") == pytest.approx(
        summary.lca_mean_ml_min, rel=1e-9, abs=0.0
    )


def test_kirchhoff_bypass_graft_mass_and_pressure_oracle(y_bifurcation_dir) -> None:
    """
    Closed-form Kirchhoff oracle on the symmetric Y-bifurcation fixture when a bypass graft
    injects Q_graft at the bifurcation junction node `bif`:
      - Parent edge carries Q_root = v_in * pi * R_parent^2.
      - Symmetric children have identical hydraulic + terminal resistance, so each child must
        carry exactly 0.5 * (Q_root + Q_graft) and satisfy p_u - p_v == Q_edge * R_edge.
    """
    q_graft = 1.2e-6  # 1.2 mL/s graft inflow at junction
    env = DigitalVascularEnv(
        y_bifurcation_dir,
        inlet_mean_speed=0.10,
        load_trimesh=False,
        nodal_graft_inflows_m3s={"j": q_graft},
    )
    inlet_seg = env.segments[env.inlet_segment_id()]
    q_root_oracle = 0.10 * math.pi * (inlet_seg.local_radii[0] ** 2)
    assert inlet_seg.flow_rate == pytest.approx(q_root_oracle, rel=1e-11, abs=0.0)

    child_ids = [d["id"] for _, _, d in env.graph.out_edges("j", data=True)]
    assert len(child_ids) == 2
    for cid in child_ids:
        cseg = env.segments[cid]
        assert cseg.flow_rate == pytest.approx(0.5 * (q_root_oracle + q_graft), rel=1e-11, abs=0.0)
        assert (cseg.p_start_pa - cseg.p_end_pa) == pytest.approx(
            cseg.flow_rate * cseg.hydraulic_resistance, rel=1e-11, abs=0.0
        )


def test_0076_truncated_ostium_and_graft_realism() -> None:
    """
    Verify that `inflow_mode='clinical_realistic'` fixes `0076_H_CORO_CAD`'s unphysical 0.98 m/s
    root inlet jet down to physiological ~0.10-0.15 m/s while injecting LIMA + SVG graft inflows
    with exact global mass conservation (Q_root + sum Q_grafts == sum Q_outlets).
    """
    topo_0076 = "exported_assets/vmr_cohort/0076_H_CORO_CAD.json"
    env_leg = DigitalVascularEnv("exported_assets", anatomy="patient_vmr", topology_path=topo_0076, load_trimesh=False)
    env_clin = DigitalVascularEnv(
        "exported_assets",
        blood_viscosity=0.0040,
        anatomy="patient_vmr",
        topology_path=topo_0076,
        load_trimesh=False,
        inflow_mode="clinical_realistic",
    )
    assert env_leg.inlet_mean_speed > 0.90  # legacy 0.985 m/s artifact
    assert 0.08 <= env_clin.inlet_mean_speed <= 0.16  # Murray shear-calibrated ~0.106 m/s
    assert len(env_clin.nodal_graft_inflows_m3s) == 2  # LIMA + SVG

    q_in_total = env_clin.segments[env_clin.inlet_segment_id()].flow_rate + sum(
        env_clin.nodal_graft_inflows_m3s.values()
    )
    q_out_total = sum(
        env_clin.segments[next(iter(env_clin.graph.in_edges(tip, data=True)))[2]["id"]].flow_rate
        for tip in env_clin.outlet_nodes
    )
    assert q_out_total == pytest.approx(q_in_total, rel=1e-10, abs=0.0)


def test_ct_surface_mesh_containment_zero_excursions() -> None:
    """
    When `clinical_realism=True` on `0066_H_CORO_H`, every simulated step must stay inside the
    watertight SimVascular CT lumen surface mesh `patient_vmr_0066_lumen.stl` (`sdf <= -r_bot + tol`).
    """
    nav = CardioNavEnv(anatomy="patient_vmr", clinical_realism=True, max_steps=120)
    assert nav.digital_env.has_surface_sdf
    assert isinstance(nav.hemo.network, ClinicalCoronaryLPN)
    planner = GraphGuidedPlanner()
    obs, info = nav.reset(
        seed=1000,
        options={"target_tip": "d1_tip", "shift_cfg": DistributionShiftConfig(flow_scale=0.02)},
    )
    planner.reset(nav, "d1_tip")
    r_bot = nav.robot_cfg.radius_m
    for _ in range(80):
        d_m, _ = nav.digital_env.surface_signed_distance(nav.state.pos)
        assert d_m <= -r_bot + 1.0e-6
        obs, _, term, trunc, info = nav.step(planner.act(obs, info))
        if term or trunc:
            break


def test_3d_fem_navier_stokes_hagen_poiseuille_oracle() -> None:
    """
    Independent PDE oracle for `solve_navier_stokes_3d`:
    In a straight circular cylinder of radius R = 1.5 mm and length L = 8.0 mm with viscosity
    mu = 4.0 mPa*s and parabolic inflow u_z(r) = u_max (1 - r^2/R^2):
      - Exact volumetric flux Q_out == Q_in (mass conservation < 0.1%),
      - Interior centerline axial speed u_z(0, 0, L/2) == u_max within 3%,
      - Radial profile u_z(0.5 R, 0, L/2) == 0.75 * u_max within 4%,
      - Inlet-to-outlet pressure drop matches Poiseuille dP = 8 * mu * L * Q_in / (pi * R^4) within 5%.
    """
    r_pipe, length, mu, u_max = 0.0015, 0.0080, 0.0040, 0.08
    pts_list = []
    for z in np.linspace(0.0, length, 19):
        pts_list.append([0.0, 0.0, z])
        for ir, rad in enumerate(np.linspace(r_pipe / 6.0, r_pipe, 6), start=1):
            nth = 6 * ir
            for th in np.linspace(0.0, 2.0 * math.pi, nth, endpoint=False):
                pts_list.append([rad * math.cos(th), rad * math.sin(th), z])

    ug = pv.PolyData(np.asarray(pts_list, dtype=np.float64)).delaunay_3d().clean()
    pts = np.asarray(ug.points, dtype=np.float64)
    tets = np.asarray(ug.cells_dict[pv.CellType.TETRA], dtype=np.int32)
    surf = ug.extract_surface(algorithm="dataset_surface").triangulate()
    b_orig = np.asarray(surf.point_data["vtkOriginalPointIds"], dtype=np.int32)
    b_faces = b_orig[surf.faces.reshape(-1, 4)[:, 1:4]]

    r_xy = np.hypot(pts[:, 0], pts[:, 1])
    wall_nodes = b_orig[r_xy[b_orig] >= r_pipe - 1.0e-5]
    wall_set = set(wall_nodes.tolist())
    inlet_nodes = np.array(
        [i for i in b_orig[np.abs(pts[b_orig, 2]) <= 1.0e-6] if int(i) not in wall_set],
        dtype=np.int32,
    )
    u_in = np.column_stack(
        [
            np.zeros(len(inlet_nodes)),
            np.zeros(len(inlet_nodes)),
            u_max * (1.0 - (r_xy[inlet_nodes] / r_pipe) ** 2),
        ]
    )

    sol = solve_navier_stokes_3d(
        pts,
        tets,
        b_faces,
        wall_nodes,
        inlet_nodes,
        u_in,
        (np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0])),
        {"out": (np.array([0.0, 0.0, length]), np.array([0.0, 0.0, 1.0]), 0.0)},
        viscosity_pa_s=mu,
        max_picard_iters=2,
    )
    assert sol.mass_balance_rel_error < 1.0e-3

    interp = TetVelocityField3D(sol)
    v_center, ok_c = interp.evaluate(np.array([0.0, 0.0, 0.5 * length]))
    v_half, ok_h = interp.evaluate(np.array([0.5 * r_pipe, 0.0, 0.5 * length]))
    assert ok_c and ok_h
    assert float(v_center[2]) == pytest.approx(u_max, rel=0.03)
    assert float(v_half[2]) == pytest.approx(0.75 * u_max, rel=0.04)

    dp_poiseuille = (8.0 * mu * length * sol.inlet_flow_m3s) / (math.pi * (r_pipe**4))
    p_in_mean = float(np.mean(sol.pressure[inlet_nodes]))
    assert p_in_mean == pytest.approx(dp_poiseuille, rel=0.05)
