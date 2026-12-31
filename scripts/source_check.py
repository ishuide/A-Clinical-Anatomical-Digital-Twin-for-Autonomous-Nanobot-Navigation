"""Source-fidelity and periodic network checks. Requires raw SimVascular contours."""

import json
from pathlib import Path

import numpy as np
from check_vmr_segmentation import _contours, contour_radii, ivc
from scipy.spatial import cKDTree

from cardio_env import CardioNavEnv
from cardio_env.network import PulseNetwork


def evaluate():
    records = {}
    for key, specs in ivc.COHORT_SPECS.items():
        base = Path("data/raw_vmr") / key / "Segmentations"
        rings = [
            r
            for spec in specs
            for part in spec.ctgr_parts
            for r in _contours(base / (part + ".ctgr"))
        ]
        origin = rings[0].mean(axis=0)
        centers = np.array([r.mean(axis=0) - origin for r in rings])
        radii = np.array([contour_radii(r)[1] for r in rings])
        env = CardioNavEnv(
            anatomy="patient_vmr",
            topology_path=Path("exported_assets/vmr_cohort") / (key + ".json"),
            load_trimesh=False,
        )
        env.reset(seed=0)
        seg = list(env.digital_env.segments.values())
        d, i = cKDTree(centers).query(np.vstack([s.centerline for s in seg]) * 1000)
        err = abs(np.concatenate([s.local_radii for s in seg]) * 1000 - radii[i])
        coarse = PulseNetwork(env.hemo)
        fine = PulseNetwork(env.hemo, steps=512)
        q = env.digital_env.segments[env.digital_env.inlet_segment_id()].flow_rate
        diff = max(
            abs(coarse.series[k][:, :2] - fine.series[k][::2, :2]).max() for k in coarse.series
        )
        records[key] = dict(
            vertices=len(d),
            source_rings=len(rings),
            median_center_mm=float(np.median(d)),
            max_center_mm=float(d.max()),
            median_radius_error_mm=float(np.median(err)),
            max_radius_error_mm=float(err.max()),
            balance_fraction=coarse.residual / q,
            refinement_fraction=float(diff / q),
            inlet_ml_min=q * 6e7,
        )
        if key.startswith("0073"):
            lines = {}
            for f in base.glob("*.ctgr"):
                if f.stem.startswith(("lc", "rc", "Aorta")):
                    lines[f.stem] = [
                        [*(r.mean(axis=0) - origin), contour_radii(r)[1]] for r in _contours(f)
                    ]
            Path("results/animations/source0073.json").write_text(json.dumps(lines))
    Path("results/source_check.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    evaluate()
