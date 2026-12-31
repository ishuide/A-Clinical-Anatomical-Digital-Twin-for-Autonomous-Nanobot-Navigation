"""Extract approximate cardiac surfaces from the single VMR 0066 volume."""

import json
import zipfile
from pathlib import Path

import numpy as np
import pyvista as pv
from check_vmr_segmentation import _contours
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull, cKDTree

from cardio_env.planners import GraphGuidedPlanner
from cardio_env.release import ReleaseEnv

d = Path("results/ct66")
d.mkdir(exist_ok=True)
key = "0066_H_CORO_H"
with zipfile.ZipFile(next(Path("data").rglob(key + ".zip"))) as z:
    for name in [
        "Images/OSMSC0002-cm.vti",
        "Simulations/0002_0001/mesh-complete/walls_combined.vtp",
    ]:
        (d / Path(name).name).write_bytes(z.read(key + "/" + name))
im = pv.read(d / "OSMSC0002-cm.vti")
v = pv.read(d / "walls_combined.vtp")
v.points *= 10
v.triangulate().save(d / "arteries.stl")
a = im.active_scalars.reshape(276, 512, 512)[::2, ::2, ::2].astype(np.float32)
z, y, x = np.ogrid[:276:2, :512:2, :512:2]
# Manually bounded field of view from axial slices, in scan voxels.
keys = np.array(
    [
        [28, 126, 383, 5, 5],
        [48, 155, 390, 89, 57],
        [70, 179, 375, 130, 83],
        [100, 195, 364, 152, 98],
        [125, 217, 348, 166, 123],
        [150, 234, 316, 163, 150],
        [172, 239, 294, 150, 153],
        [200, 250, 308, 131, 121],
        [225, 256, 316, 119, 81],
        [245, 249, 320, 75, 45],
        [263, 248, 316, 5, 5],
    ]
)
cx, cy, rx, ry = [np.interp(z, keys[:, 0], k) for k in keys.T[1:]]
roi = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 < 1


def surface(mask, name, smoothing):
    labels, n = ndi.label(mask)
    largest = 1 + np.argmax(np.bincount(labels.ravel())[1:])
    filled = ndi.binary_fill_holes(labels == largest)
    if name == "shell":
        # Reconstruct an approximate support envelope from CT tissue and the outer coronaries.
        spacing = np.array(im.spacing) * 20
        origin = np.array(im.origin) * 10
        vertices = (v.points[::6] - origin) / spacing
        vertices = vertices[vertices[:, 2] < 100]
        boundary = np.argwhere(filled & ~ndi.binary_erosion(filled))[::8, ::-1]
        hull = ConvexHull(np.vstack((vertices, boundary)))
        surface_mesh = pv.PolyData(
            hull.points, np.column_stack((np.full(len(hull.simplices), 3), hull.simplices)).ravel()
        )
        support = surface_mesh.voxelize_binary_mask(
            reference_volume=pv.ImageData(dimensions=filled.shape[::-1])
        )
        envelope = support.active_scalars.reshape(filled.shape).astype(bool)
        core = ndi.binary_erosion(envelope, iterations=6)
        filled |= core & (z < 179)
        # Recess the exterior around the local vessel wall.
        vox = np.rint((v.points - origin) / spacing).astype(int)
        groove = np.zeros_like(filled)
        groove[tuple(vox.T[::-1])] = True
        filled &= ~ndi.binary_dilation(groove, iterations=2)
    blur = ndi.gaussian_filter(filled.astype("f"), smoothing)
    vol = pv.ImageData(
        dimensions=blur.shape[::-1],
        spacing=np.array(im.spacing) * 20,
        origin=np.array(im.origin) * 10,
    )
    vol["mask"] = blur.ravel()
    mesh = (
        vol.contour([0.5], method="flying_edges")
        .connectivity("largest")
        .extract_surface()
        .triangulate()
    )
    if name == "shell":
        mesh = mesh.smooth(n_iter=90, relaxation_factor=0.35)
    mesh.smooth_taubin(n_iter=25).decimate(0.65).save(d / (name + ".stl"))


f = ndi.gaussian_filter(a, 1.15)
surface(ndi.binary_closing(roi & (f > 5), iterations=3), "shell", 2.1)
if not (d / "pool.stl").exists():
    surface(roi & (f > 310), "pool", 0.85)
origin = _contours(Path("data/raw_vmr") / key / "Segmentations/LAD.ctgr")[0].mean(0)
env = ReleaseEnv(
    anatomy="patient_vmr",
    topology_path=Path("exported_assets/vmr_cohort") / (key + ".json"),
    load_trimesh=False,
)
env.network_enabled = env.moving_walls = True
env.design = "multi"
env.jitter_scale = 0.5
env.phase_span = 0.4
for target in sorted(env.digital_env.outlet_nodes):
    obs, info = env.reset(seed=1000, options={"target_tip": target})
    planner = GraphGuidedPlanner()
    planner.reset(env, target)
    states = [env.state]
    step = env.simulator._step

    def capture(*args, step=step, states=states):
        result = step(*args)
        states.append(result[0])
        return result

    env.simulator._step = capture
    while info["outcome"] == "running":
        obs, _, _, _, info = env.step(planner.act(obs, info))
    if info["outcome"] == "success":
        break
pts = np.array([s.pos * 1000 + origin for s in states])
dist = cKDTree(v.points).query(pts)[0]
with zipfile.ZipFile(next(Path("data").rglob(key + ".zip"))) as z:
    (d / "closed.vtp").write_bytes(z.read(key + "/Models/0002_0001.vtp"))
closed = pv.read(d / "closed.vtp").triangulate().clean()
closed.points *= 10  # cm to mm, matching CT and robot coordinates
if closed.n_open_edges == 0:
    closed = closed.compute_normals(auto_orient_normals=True, consistent_normals=True)
    sdf = pv.PolyData(pts).compute_implicit_distance(closed)["implicit_distance"]
    print("Closed-mesh check", len(sdf), int((sdf > 0).sum()), sdf.min(), sdf.max())
    (d / "mesh_check.json").write_text(
        json.dumps(
            dict(
                samples=len(sdf),
                outside=int((sdf > 0).sum()),
                minimum_mm=float(sdf.min()),
                maximum_mm=float(sdf.max()),
            )
        )
    )
else:
    print("Unclosed mesh", closed.n_open_edges)
print(target, info["outcome"], pts[0], pts[-1], len(states), dist.min(), dist.max())
shell = pv.read(d / "shell.stl")
print(shell.bounds)
(d / "journey.json").write_text(
    json.dumps(
        dict(
            target=target,
            outcome=info["outcome"],
            hz=env.hemo.cfg.heart_rate_hz,
            t=[s.t for s in states],
            p=pts.tolist(),
        )
    )
)
