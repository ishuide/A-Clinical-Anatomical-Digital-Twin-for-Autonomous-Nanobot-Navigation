"""
demo_phase3_physics.py
======================
End-to-end Phase 1 -> Phase 2 -> Phase 3 simulation & telemetry demo for Cardio-Env 2.0.

Demonstrates:
  - Phase 2: DigitalVascularEnv (10-node, 9-branch DAG, integrated stenosis resistance,
             Murray flow splits, and continuous centerline/wall-clearance queries)
  - Phase 3: Pulsatile coronary hemodynamics + Overdamped Langevin microrobot dynamics
             + vessel wall constraints across three trajectories:
               1. Passive tracer at resting coronary flow (F_act = 0)
               2. Waypoint-steered robot -> LAD_dist_tip at resting flow
               3. Same controller -> LAD_dist_tip under proximal balloon occlusion (2% flow)
             With calibrated sub-nN actuation, (2) is indistinguishable from (1): a 5 um robot
             cannot out-swim 0.25 m/s blood. Only under reduced flow does steering matter.

Run headless (saves PNGs):
    .venv/Scripts/python.exe demo_phase3_physics.py

Open interactive 3D window:
    .venv/Scripts/python.exe demo_phase3_physics.py --show
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pyvista as pv  # noqa: E402

from cardio_env import (
    DigitalVascularEnv,
    HemodynamicConfig,
    HemodynamicField,
    MicrorobotConfig,
    MicrorobotSimulator,
    MicrorobotState,
    SimulationTrace,
    add_studio_lighting,
    compute_cardiac_camera,
)


def make_branch_steering_controller(
    waypoints: np.ndarray,
    max_force: float,
    lookahead_m: float = 0.004,
    centering_gain: float = 0.65,
):
    """
    Simple physics-test steering force along target graph waypoints + radial centering.
    (Used to verify Phase 3 actuation & bifurcation branch switching prior to Phase 4-5.)
    """
    state_idx = {"i": 0}

    def _controller(state: MicrorobotState, env: DigitalVascularEnv) -> np.ndarray:
        idx = state_idx["i"]
        rem_dists = np.linalg.norm(waypoints[idx:] - state.pos, axis=1)
        idx += int(np.argmin(rem_dists))
        while idx < len(waypoints) - 1 and np.linalg.norm(waypoints[idx] - state.pos) < lookahead_m:
            idx += 1
        state_idx["i"] = idx

        target_pt = waypoints[idx]
        to_wp = target_pt - state.pos
        dist = float(np.linalg.norm(to_wp))
        dir_wp = to_wp / max(dist, 1e-12)

        # Gentle inward centering force away from vessel endothelium
        geom = env.query_geometry(state.pos)
        center_corr = -centering_gain * (geom.radial_vector / max(geom.local_radius, 1e-9))

        cmd_dir = dir_wp + center_corr
        cmd_norm = float(np.linalg.norm(cmd_dir))
        if cmd_norm > 1e-12:
            cmd_dir = cmd_dir / cmd_norm
        return cmd_dir * max_force

    return _controller


def save_telemetry_figure(
    traces: dict[str, SimulationTrace],
    hemo: HemodynamicField,
    out_path: Path,
) -> None:
    """Plot 2x2 Phase 3 hemodynamic & microrobot telemetry dashboard."""
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=150)
    fig.patch.set_facecolor("#0b1120")
    for ax in axes.flat:
        ax.set_facecolor("#111827")
        ax.grid(True, alpha=0.22, linestyle="--")

    colors = {
        "Passive (rest flow)": "#facc15",
        "Steered -> LAD (rest flow)": "#38bdf8",
        "Steered -> LAD (balloon 2%)": "#22c55e",
    }

    # Panel 1: Blood Flow Speed & Bot Speed
    ax = axes[0, 0]
    for label, tr in traces.items():
        flow_speed = np.linalg.norm(tr.flow_velocities, axis=1)
        ax.plot(tr.times, flow_speed, color=colors[label], linewidth=2.0, label=label)
    ax.set_title("Local Pulsatile Blood Velocity Along Path", fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Flow Speed (m/s)")
    ax.legend(fontsize=8.5, loc="upper right")

    # Panel 2: Local Blood Pressure
    ax = axes[0, 1]
    for label, tr in traces.items():
        ax.plot(tr.times, tr.pressures_mmhg, color=colors[label], linewidth=2.0, label=label)
    ax.set_title("Local Arterial Pressure (Cardiac Pulse + Stenosis Drop)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Pressure (mmHg)")

    # Panel 3: Wall Clearance
    ax = axes[1, 0]
    for label, tr in traces.items():
        ax.plot(tr.times, tr.wall_clearances_m * 1e6, color=colors[label], linewidth=2.0, label=label)
    ax.axhline(0.0, color="#ef4444", linestyle=":", linewidth=1.5, label="Wall Boundary (0 um)")
    ax.set_title("Vessel Wall Clearance (Constraint: h_wall >= 0)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Clearance (um)")
    ax.legend(fontsize=8.5, loc="upper right")

    # Panel 4: Particle Reynolds Number & Coronary Modulation
    ax = axes[1, 1]
    for label, tr in traces.items():
        ax.plot(tr.times, tr.reynolds_numbers, color=colors[label], linewidth=1.8, label=label)
    ax.axhline(1.0, color="#f97316", linestyle="--", linewidth=1.2, label="Re = 1 (Stokes Limit)")
    ax.set_title("Microrobot Reynolds Number (Low-Re Stokes Regime)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Re_bot (dimensionless)")
    ax.legend(fontsize=8.5, loc="upper right")

    fig.suptitle(
        f"Cardio-Env 2.0 Phase 3 Physics Telemetry  |  Waveform: {hemo.cfg.waveform} "
        f"(f={hemo.cfg.heart_rate_hz:.1f} Hz, Gamma={hemo.cfg.pulsatility:.2f})",
        fontsize=13,
        fontweight="bold",
        color="white",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def render_3d_trajectories(
    env: DigitalVascularEnv,
    traces: dict[str, SimulationTrace],
    out_path: Path,
    show_interactive: bool = False,
) -> None:
    """Render 3D coronary tree + simulated Phase 3 microrobot trajectories in PyVista."""
    plotter = pv.Plotter(off_screen=not show_interactive, window_size=(1400, 1000))
    plotter.set_background("#0b1120", top="#1a2438")
    plotter.enable_anti_aliasing("msaa")
    plotter.enable_depth_peeling(number_of_peels=4)
    add_studio_lighting(plotter)

    pv_heart = pv.read(env.heart_stl_path) if env.heart_stl_path else None
    pv_lumen = pv.read(env.lumen_stl_path)

    if pv_heart is not None:
        plotter.add_mesh(pv_heart, color="#8b3a44", opacity=0.22, smooth_shading=True)

    plotter.add_mesh(pv_lumen, color="#fb7185", opacity=0.30, smooth_shading=True, specular=0.45)

    traj_colors = {
        "Passive (rest flow)": "#facc15",
        "Steered -> LAD (rest flow)": "#38bdf8",
        "Steered -> LAD (balloon 2%)": "#22c55e",
    }
    for label, tr in traces.items():
        line = pv.lines_from_points(tr.positions)
        plotter.add_mesh(line, color=traj_colors[label], line_width=4.5, label=label)
        plotter.add_points(
            tr.positions[-1:],
            color=traj_colors[label],
            point_size=13,
            render_points_as_spheres=True,
        )

    # Highlight start root & stenosis
    root_pos = env.graph.nodes["root"]["pos"]
    plotter.add_points(root_pos[None, :], color="white", point_size=13, render_points_as_spheres=True)
    sten_seg = env.segments["LAD_dist"]
    sten_idx = int(np.argmin(sten_seg.local_radii))
    sten_pt = sten_seg.centerline[sten_idx]
    plotter.add_points(sten_pt[None, :], color="#ef4444", point_size=14, render_points_as_spheres=True)
    plotter.add_point_labels(
        sten_pt[None, :],
        ["48% LAD Stenosis"],
        font_size=12,
        text_color="#fecaca",
        shape_color="#7f1d1d",
        shape_opacity=0.80,
        always_visible=True,
    )

    plotter.add_legend(loc="lower left", bcolor="#0f172a", border=True, size=(0.27, 0.15))
    plotter.add_text(
        "Cardio-Env 2.0 Phase 3: Pulsatile Flow + Microrobot Trajectories\n"
        "Overdamped Langevin SDE + Vessel Wall Containment",
        position="upper_left",
        font_size=11,
        color="white",
    )

    bounds = np.array(pv_heart.bounds if pv_heart is not None else pv_lumen.bounds)
    plotter.camera_position = compute_cardiac_camera(bounds)

    if show_interactive:
        plotter.show(auto_close=False)
    plotter.screenshot(str(out_path))
    plotter.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Cardio-Env 2.0 Phase 3 physics demo.")
    parser.add_argument("--show", action="store_true", help="Open interactive 3D PyVista trajectory viewer.")
    args = parser.parse_args()

    assets_dir = Path(__file__).resolve().parent / "exported_assets"
    env = DigitalVascularEnv(assets_dir=assets_dir, load_trimesh=True)
    hemo = HemodynamicField(env, HemodynamicConfig(waveform="coronary_diastolic", pulsatility=0.65))
    sim = MicrorobotSimulator(env, hemo, MicrorobotConfig(seed=7))

    print(f"[Phase 2] Loaded Vascular DAG: {env.graph.number_of_nodes()} nodes, {env.graph.number_of_edges()} edges")
    print(f"[Phase 3] F_max={sim.cfg.force_limit_n:.3e} N | v_self={sim.max_self_speed * 1e3:.3f} mm/s | gamma={sim.stokes_drag_coeff:.3e} N*s/m | Diffusivity D={sim.diffusivity:.3e} m^2/s | tau={sim.momentum_relaxation_time:.3e} s")

    # Start slightly downstream inside LMCA so flow carries smoothly into bifurcation
    start_pos = env.segments["LMCA"].centerline[4]

    wp_lad = env.path_waypoints("root", "lad_dist_tip", stride=2)

    rest_speed = env.inlet_mean_speed
    traces = {
        "Passive (rest flow)": sim.simulate(start_pos, lambda s, e: np.zeros(3), dt=2.0e-2, max_steps=300, stop_at_any_outlet=True),
        "Steered -> LAD (rest flow)": sim.simulate(
            start_pos,
            make_branch_steering_controller(wp_lad, sim.cfg.force_limit_n),
            dt=2.0e-2,
            max_steps=300,
            stop_at_distal_tip="lad_dist_tip",
            stop_at_any_outlet=True,  # at rest flow the robot may be swept into another branch
        ),
    }
    env.set_hydraulics(inlet_mean_speed=0.02 * rest_speed)
    traces["Steered -> LAD (balloon 2%)"] = sim.simulate(
        start_pos,
        make_branch_steering_controller(wp_lad, sim.cfg.force_limit_n),
        dt=2.0e-2,
        max_steps=1500,
        stop_at_distal_tip="lad_dist_tip",
    )
    env.set_hydraulics(inlet_mean_speed=rest_speed)

    for name, tr in traces.items():
        max_v = float(np.max(np.linalg.norm(tr.flow_velocities, axis=1)))
        max_re = float(np.max(tr.reynolds_numbers))
        end_seg = tr.segments[-1]
        end_geom = env.query_geometry(tr.positions[-1])
        outlet = env.terminal_outlet_of(end_seg)
        at_outlet = outlet is not None and end_geom.s_arc >= env.segments[end_seg].length - 1.5e-3
        reached = outlet if at_outlet else "none"
        print(
            f"[Trace]   {name:28s} | steps={len(tr.times)-1:3d} | end_seg={end_seg:8s} | outlet={reached:13s} | "
            f"max_flow={max_v:.3f} m/s | min_clear={tr.min_wall_clearance_um:6.1f} um | "
            f"collisions={tr.total_collisions} | max_Re={max_re:.3f}"
        )

    telem_png = assets_dir / "phase3_telemetry.png"
    traj_png = assets_dir / "phase3_3d_trajectories.png"
    save_telemetry_figure(traces, hemo, telem_png)
    render_3d_trajectories(env, traces, traj_png, show_interactive=args.show)
    print(f"[Visual]  Saved telemetry plots : {telem_png}")
    print(f"[Visual]  Saved 3D trajectories : {traj_png}")


if __name__ == "__main__":
    main()
