"""Record a resting-flow replay including the integrator's internal substeps."""

import json
from pathlib import Path

import numpy as np
import pyvista as pv

from cardio_env import DistributionShiftConfig
from cardio_env.planners import GraphGuidedPlanner
from cardio_env.release import ReleaseEnv

assets = Path("exported_assets/vmr_cohort")
out = Path("results/animations")
mid = "0073_H_CORO_H"
m = next(
    m for m in json.loads((assets / "manifest.json").read_text())["models"] if m["model_id"] == mid
)
env = ReleaseEnv(anatomy="patient_vmr", topology_path=assets / m["file"], load_trimesh=False)
env.design = "joint"
tip = "lcx_dist_tip"
obs, info = env.reset(seed=1000, options=dict(target_tip=tip, shift_cfg=DistributionShiftConfig()))
ctrl = GraphGuidedPlanner()
ctrl.reset(env, tip)
records = []


def record(state):
    g = env.digital_env.query_geometry(state.pos)
    records.append(
        dict(
            t=state.t - env.t0,
            p=(1000 * state.pos).tolist(),
            c=(1000 * g.centerline_point).tolist(),
            r=g.local_radius * 1000,
            v=(1000 * state.last_v_flow).tolist(),
            tangent=g.tangent.tolist(),
            edge=g.segment_id,
        )
    )


step = env.simulator._step


def capture(*args):
    result = step(*args)
    record(result[0])
    return result


record(env.state)
env.simulator._step = capture
while info["outcome"] == "running":
    obs, _, _, _, info = env.step(ctrl.act(obs, info))
print(len(records), info["outcome"], info["t"], info["min_clearance_m"], flush=True)
assert info["outcome"] == "success"
(out / "lcx_samples.json").write_text(
    json.dumps(
        dict(
            model=mid,
            seed=1000,
            design=env.design,
            target=tip,
            onset_s=env.t0,
            outcome=info["outcome"],
            min_um=info["min_clearance_m"] * 1e6,
            samples=records,
        )
    )
)
# Construct an isosurface of the tube union by local rasterisation in mm.
pts = np.array([q["p"] for q in records])
spacing = 0.11
origin = pts.min(0) - 6
shape = np.ceil((pts.max(0) + 6 - origin) / spacing).astype(int)
print(shape, flush=True)
field = np.full(shape, 2, dtype=np.float32, order="F")
for seg in env.digital_env.segments.values():
    for i, length in enumerate(seg.sub_lengths):
        for u in np.arange(0, 1, 0.09 / (1000 * length)):
            p = 1000 * ((1 - u) * seg.centerline[i] + u * seg.centerline[i + 1]) - origin
            radius = 1000 * ((1 - u) * seg.local_radii[i] + u * seg.local_radii[i + 1])
            a = np.maximum(0, np.floor((p - radius - 0.25) / spacing).astype(int))
            b = np.minimum(shape, np.ceil((p + radius + 0.25) / spacing).astype(int))
            if (a >= b).any():
                continue
            x, y, z = np.ogrid[
                tuple(slice(next_index, h) for next_index, h in zip(a, b, strict=True))
            ]
            d = (
                np.sqrt(
                    (x * spacing - p[0]) ** 2
                    + (y * spacing - p[1]) ** 2
                    + (z * spacing - p[2]) ** 2
                )
                - radius
            )
            part = field[tuple(slice(next_index, h) for next_index, h in zip(a, b, strict=True))]
            np.minimum(part, d, out=part)
grid = pv.ImageData(dimensions=shape, spacing=(spacing,) * 3, origin=origin)
grid["d"] = field.ravel(order="F")
mesh = grid.contour([0], method="flying_edges").smooth(n_iter=18, relaxation_factor=0.12)
mesh.save(out / "lcx_wall.stl")
