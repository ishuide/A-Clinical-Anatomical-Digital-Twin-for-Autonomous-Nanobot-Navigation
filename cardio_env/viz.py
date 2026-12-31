"""
viz.py (Shared PyVista 3D Rendering Helpers for Cardio-Env 2.0)
===============================================================
Centralizes studio 3-point lighting, canonical anterior-left cardiac camera
framing, and off-screen snapshot rendering shared by Gym render() and demos.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pyvista as pv

    from cardio_env.digital_env import DigitalVascularEnv


def add_studio_lighting(plotter: pv.Plotter) -> None:
    """Add 3-point studio lighting (key, fill, rim) for sculptural 3D depth."""
    import pyvista as pv

    plotter.remove_all_lights()
    plotter.add_light(
        pv.Light(position=(0.25, 0.30, 0.25), focal_point=(0, 0, 0), intensity=0.95, color="white")
    )
    plotter.add_light(
        pv.Light(position=(-0.25, 0.15, 0.05), focal_point=(0, 0, 0), intensity=0.45, color="#cbd5e1")
    )
    plotter.add_light(
        pv.Light(position=(0.0, -0.30, 0.15), focal_point=(0, 0, 0), intensity=0.55, color="#fde68a")
    )


def compute_cardiac_camera(bounds: np.ndarray) -> list[tuple[float, float, float]]:
    """Compute canonical anterior-left cardiac camera configuration from mesh bounds."""
    center = np.array([
        0.5 * (bounds[0] + bounds[1]),
        0.5 * (bounds[2] + bounds[3]),
        0.5 * (bounds[4] + bounds[5]),
    ])
    span = float(max(bounds[1] - bounds[0], bounds[3] - bounds[2], bounds[5] - bounds[4]))
    cam_dir = np.array([0.52, 0.84, 0.16], dtype=np.float64)
    cam_dir = cam_dir / np.linalg.norm(cam_dir)
    cam_pos = center + cam_dir * (span * 2.15)
    return [tuple(cam_pos), tuple(center), (0.0, 0.0, 1.0)]


def render_coronary_snapshot(
    env: DigitalVascularEnv,
    bot_pos: np.ndarray | None = None,
    goal_pos: np.ndarray | None = None,
    trajectory: np.ndarray | None = None,
    window_size: tuple[int, int] = (960, 720),
) -> np.ndarray:
    """Render an off-screen RGB frame of the coronary tree and microrobot state."""
    import pyvista as pv

    plotter = pv.Plotter(off_screen=True, window_size=window_size)
    plotter.set_background("#0b1120", top="#1a2438")
    add_studio_lighting(plotter)

    pv_heart = pv.read(env.heart_stl_path) if env.heart_stl_path and env.heart_stl_path.exists() else None
    pv_lumen = pv.read(env.lumen_stl_path) if env.lumen_stl_path.exists() else None

    if pv_heart is not None:
        plotter.add_mesh(pv_heart, color="#8b3a44", opacity=0.20, smooth_shading=True)
    if pv_lumen is not None:
        plotter.add_mesh(pv_lumen, color="#fb7185", opacity=0.30, smooth_shading=True, specular=0.45)

    for seg in env.segments.values():
        plotter.add_mesh(pv.lines_from_points(seg.centerline), color="#334155", line_width=1.5)

    if trajectory is not None and len(trajectory) >= 2:
        plotter.add_mesh(pv.lines_from_points(trajectory), color="#22c55e", line_width=4.0)
    if goal_pos is not None:
        plotter.add_points(goal_pos[None, :], color="#fde047", point_size=14, render_points_as_spheres=True)
    if bot_pos is not None:
        plotter.add_points(bot_pos[None, :], color="#38bdf8", point_size=15, render_points_as_spheres=True)

    ref_bounds = pv_heart.bounds if pv_heart is not None else (pv_lumen.bounds if pv_lumen is not None else (-0.05, 0.05, -0.05, 0.05, -0.05, 0.05))
    plotter.camera_position = compute_cardiac_camera(np.asarray(ref_bounds, dtype=np.float64))
    img = plotter.screenshot(return_img=True)
    plotter.close()
    return np.asarray(img[:, :, :3], dtype=np.uint8)
