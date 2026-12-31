"""
Verification test suite for Cardio-Env 2.0 Phases 1, 2, and 3.
Run with:
    .venv/Scripts/python.exe -m unittest discover -s tests -v
"""

import unittest
from pathlib import Path

import networkx as nx
import numpy as np

from cardio_env import (
    DigitalVascularEnv,
    HemodynamicConfig,
    HemodynamicField,
    MicrorobotConfig,
    MicrorobotSimulator,
)

ASSETS_DIR = Path(__file__).resolve().parent.parent / "exported_assets"


class TestPhase1And2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.env = DigitalVascularEnv(assets_dir=ASSETS_DIR, load_trimesh=True)

    def test_stl_watertight_single_manifold(self) -> None:
        self.assertIsNotNone(self.env.lumen_mesh)
        self.assertTrue(self.env.lumen_mesh.is_watertight)
        self.assertEqual(self.env.lumen_mesh.body_count, 1)

    def test_vascular_dag_and_murray_law(self) -> None:
        self.assertEqual(self.env.graph.number_of_nodes(), 10)
        self.assertEqual(self.env.graph.number_of_edges(), 9)
        self.assertTrue(nx.is_directed_acyclic_graph(self.env.graph))
        for bif, err_pct in self.env.topology["murray_law_errors_pct"].items():
            self.assertLess(err_pct, 6.0, f"Murray error too high at {bif}")

    def test_bifurcation_flow_conservation_and_pressure_drop(self) -> None:
        for node in self.env.graph.nodes():
            in_edges = list(self.env.graph.in_edges(node, data=True))
            out_edges = list(self.env.graph.out_edges(node, data=True))
            if in_edges and out_edges:
                q_in = sum(d["flow_rate"] for _, _, d in in_edges)
                q_out = sum(d["flow_rate"] for _, _, d in out_edges)
                self.assertAlmostEqual(q_in, q_out, places=14)

        for seg in self.env.segments.values():
            self.assertGreater(seg.flow_rate, 0.0)
            self.assertGreater(seg.p_start_pa, seg.p_end_pa)

    def test_nonlinear_stenosis_pressure_drop(self) -> None:
        seg = self.env.segments["LAD_dist"]
        idx_min = int(np.argmin(seg.local_radii))
        p_in0 = self.env.query_geometry(seg.centerline[0]).pressure_pa
        p_in2 = self.env.query_geometry(seg.centerline[2]).pressure_pa
        dl_in = float(seg.arc_s[2] - seg.arc_s[0])

        p_th0 = self.env.query_geometry(seg.centerline[idx_min - 1]).pressure_pa
        p_th1 = self.env.query_geometry(seg.centerline[idx_min + 1]).pressure_pa
        dl_th = float(seg.arc_s[idx_min + 1] - seg.arc_s[idx_min - 1])

        grad_in = (p_in0 - p_in2) / dl_in
        grad_throat = (p_th0 - p_th1) / dl_th
        # Integrated r(s)^-4 stenosis resistance produces a sharp local gradient spike vs inlet
        self.assertGreater(grad_throat, 5.0 * grad_in)

    def test_path_waypoints_deduplication_and_self_loop(self) -> None:
        wp = self.env.path_waypoints("root", "lad_dist_tip", stride=1)
        step_dists = np.linalg.norm(np.diff(wp, axis=0), axis=1)
        self.assertTrue(np.all(step_dists > 1e-12))

        wp_self = self.env.path_waypoints("root", "root", stride=1)
        self.assertEqual(wp_self.shape, (1, 3))

        lmca_spawn = self.env.segments["LMCA"].centerline[4]
        rem_len = self.env.path_geodesic_length(lmca_spawn, "lad_dist_tip")
        full_len = self.env.path_geodesic_length(self.env.graph.nodes["root"]["pos"], "lad_dist_tip")
        self.assertLess(rem_len, full_len)


class TestPhase3Physics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.env = DigitalVascularEnv(assets_dir=ASSETS_DIR, load_trimesh=False)
        cls.hemo = HemodynamicField(cls.env, HemodynamicConfig(waveform="coronary_diastolic", pulsatility=0.65))

    def test_no_slip_wall_boundary_condition(self) -> None:
        seg = self.env.segments["LMCA"]
        cl_pt = 0.5 * (seg.centerline[12] + seg.centerline[13])
        t_vec = seg.tangents[12]
        ortho = np.cross(t_vec, np.array([1.0, 0.0, 0.0]))
        if np.linalg.norm(ortho) < 1e-6:
            ortho = np.cross(t_vec, np.array([0.0, 1.0, 0.0]))
        ortho = ortho / np.linalg.norm(ortho)

        # Query a near-wall point, then place a test point at exact local_radius along radial direction
        near_wall = cl_pt + ortho * (0.9 * seg.local_radii[12])
        g_near = self.env.query_geometry(near_wall)
        r_dir = g_near.radial_vector / g_near.radial_distance
        exact_wall = g_near.centerline_point + r_dir * (g_near.local_radius * (1.0 + 1e-9))

        v_center, _, _ = self.hemo.evaluate(cl_pt, t=0.5)
        v_near, _, _ = self.hemo.evaluate(near_wall, t=0.5)
        v_wall, _, _ = self.hemo.evaluate(exact_wall, t=0.5)
        self.assertGreater(np.linalg.norm(v_center), 0.1)
        self.assertLess(np.linalg.norm(v_near), np.linalg.norm(v_center))
        self.assertAlmostEqual(float(np.linalg.norm(v_wall)), 0.0, places=6)

    def test_continuity_stenosis_acceleration(self) -> None:
        seg = self.env.segments["LAD_dist"]
        idx_min = int(np.argmin(seg.local_radii))
        v_inlet, _, _ = self.hemo.evaluate(seg.centerline[1], t=0.5)
        v_throat, _, _ = self.hemo.evaluate(seg.centerline[idx_min], t=0.5)
        self.assertGreater(np.linalg.norm(v_throat), 2.0 * np.linalg.norm(v_inlet))

    def test_coronary_diastolic_waveform_cycle_mean_and_phase(self) -> None:
        f = self.hemo.cfg.heart_rate_hz
        ts = np.linspace(0.0, 1.0 / f, 2000, endpoint=False)
        mods = np.array([self.hemo.waveform_factor(float(t)) for t in ts])
        self.assertAlmostEqual(float(np.mean(mods)), 1.0, places=2)

        systole_mean = float(np.mean(mods[: int(0.35 * len(mods))]))
        diastole_mean = float(np.mean(mods[int(0.35 * len(mods)) :]))
        self.assertGreater(diastole_mean, systole_mean)

    def test_passive_advection_and_wall_constraint_enforcement(self) -> None:
        sim = MicrorobotSimulator(
            self.env,
            self.hemo,
            MicrorobotConfig(radius_m=5e-6, max_force_n=1.0e-7, enable_brownian=False),
        )
        # Passive step follows local flow; create_state begins at passive slip equilibrium (Re=0)
        start = self.env.segments["LMCA"].centerline[10]
        state0 = sim.create_state(start, t=0.5)
        self.assertEqual(state0.reynolds_number, 0.0)
        v_flow, _, _ = self.hemo.evaluate(state0.pos, state0.t)
        state1, _, _, _ = sim.step(state0, np.zeros(3), dt=1e-3)
        np.testing.assert_allclose(state1.pos, state0.pos + v_flow * 1e-3, atol=1e-9)

        # Strong outward radial push must be clamped inside the vessel wall
        geom = self.env.query_geometry(state0.pos)
        ortho = np.cross(geom.tangent, np.array([1.0, 0.0, 0.0]))
        ortho = ortho / np.linalg.norm(ortho)
        # Step repeatedly outward with max force
        cur = state0
        for _ in range(30):
            cur, _, _, _ = sim.step(cur, ortho * sim.cfg.max_force_n, dt=2e-3)
        self.assertTrue(cur.collided)
        self.assertGreaterEqual(cur.wall_clearance_m, -1e-9)
        self.assertLess(cur.reynolds_number, 1.0)
        self.assertLess(sim.momentum_relaxation_time, 1e-5)

    def test_config_validation_and_sinusoidal_waveform(self) -> None:
        with self.assertRaises(ValueError):
            HemodynamicConfig(heart_rate_hz=0.0)
        with self.assertRaises(ValueError):
            MicrorobotConfig(radius_m=-1.0)

        bad_hemo = HemodynamicField(self.env, HemodynamicConfig(waveform="unknown"))
        with self.assertRaises(ValueError):
            bad_hemo.waveform_factor(0.1)

        sin_hemo = HemodynamicField(self.env, HemodynamicConfig(waveform="sinusoidal", pulsatility=0.5))
        self.assertAlmostEqual(sin_hemo.waveform_factor(0.0), 1.0, places=6)

    def test_viscosity_distribution_shift(self) -> None:
        env_low = DigitalVascularEnv(ASSETS_DIR, blood_viscosity=0.0030, load_trimesh=False)
        env_high = DigitalVascularEnv(ASSETS_DIR, blood_viscosity=0.0060, load_trimesh=False)
        sim_low = MicrorobotSimulator(env_low, HemodynamicField(env_low))
        sim_high = MicrorobotSimulator(env_high, HemodynamicField(env_high))
        self.assertAlmostEqual(sim_high.stokes_drag_coeff, 2.0 * sim_low.stokes_drag_coeff, places=12)
        dp_low = env_low.segments["LAD_dist"].p_start_pa - env_low.segments["LAD_dist"].p_end_pa
        dp_high = env_high.segments["LAD_dist"].p_start_pa - env_high.segments["LAD_dist"].p_end_pa
        self.assertGreater(dp_high, dp_low)


if __name__ == "__main__":
    unittest.main()
