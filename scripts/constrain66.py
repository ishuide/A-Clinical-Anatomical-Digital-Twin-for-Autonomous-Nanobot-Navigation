"""Test an extra static mesh containment constraint on the 0066 replay only."""

import json
from pathlib import Path

import numpy as np
import pyvista as pv
import vtk
from check_vmr_segmentation import _contours

from cardio_env.planners import GraphGuidedPlanner
from cardio_env.release import ReleaseEnv

d = Path("results/ct66")
key = "0066_H_CORO_H"
origin = _contours(Path("data/raw_vmr") / key / "Segmentations/LAD.ctgr")[0].mean(0)
closed = pv.read(d / "closed.vtp").triangulate().clean()
closed.points *= 10
assert closed.n_open_edges == 0
closed = closed.compute_normals(auto_orient_normals=True, consistent_normals=True)
sdf = vtk.vtkImplicitPolyDataDistance()
sdf.SetInput(closed)
env = ReleaseEnv(
    anatomy="patient_vmr",
    topology_path=Path("exported_assets/vmr_cohort") / (key + ".json"),
    load_trimesh=False,
)
env.network_enabled = env.moving_walls = True
env.design = "multi"
env.jitter_scale = 0.5
env.phase_span = 0.4
target = "lad_dist_tip"
obs, info = env.reset(seed=1000, options={"target_tip": target})
planner = GraphGuidedPlanner()
planner.reset(env, target)
states = [env.state]
step = env.simulator._step
original = env.simulator._enforce_wall_constraint
margin = 1000 * (env.robot_cfg.radius_m + env.robot_cfg.wall_margin_m)


def enforce(pos, t=0):
    hit = False
    for _ in range(12):
        pos, g, projected = original(pos, t)
        hit |= projected
        p = pos * 1000 + origin
        gap = sdf.EvaluateFunction(p) + margin
        if gap <= 1e-8:
            return pos, g, hit
        normal = [0.0, 0.0, 0.0]
        sdf.EvaluateGradient(p, normal)
        pos = pos - (gap + 1e-6) * np.asarray(normal) / 1000
        hit = True
    raise RuntimeError("No common lumen after projection")


def capture(*args):
    result = step(*args)
    states.append(result[0])
    return result


env.simulator._enforce_wall_constraint = enforce
env.simulator._step = capture
while info["outcome"] == "running":
    obs, _, _, _, info = env.step(planner.act(obs, info))
pts = np.array([s.pos * 1000 + origin for s in states])
dist = pv.PolyData(pts).compute_implicit_distance(closed)["implicit_distance"]
report = dict(
    target=target,
    outcome=info["outcome"],
    samples=len(pts),
    outside=int((dist > 0).sum()),
    max_signed_mm=float(dist.max()),
    hz=env.hemo.cfg.heart_rate_hz,
    t=[s.t for s in states],
    p=pts.tolist(),
)
print({k: v for k, v in report.items() if k not in ("t", "p")})
(d / "constrained.json").write_text(json.dumps(report))
