"""
Check each VMR cohort tree's root inlet and branch joins against the raw SimVascular contours.

For every model in COHORT_SPECS it reads data/raw_vmr/<model>/Segmentations/*.ctgr and reports:
  - the root's first-contour radius, both as the importer computes it (mean distance from the
    contour centroid) and as the area-equivalent radius sqrt(A / pi);
  - how far that first contour sits from the aortic wall (negative = inside the aorta). A large
    positive value means the ostium and the proximal left main were not segmented, so the
    exported "inlet" is a point inside the vessel, not the ostium;
  - the straight-line gap where two .ctgr parts are concatenated into one branch, against the
    branch's median contour spacing (the importer bridges such gaps with a straight chord);
  - bypass-graft segmentations (names holding graft, svg or lima) whose distal end lands on a
    mapped branch. The twin feeds the whole tree through the native root, so such a tree misses
    the graft inflow.

Writes results/vmr_segmentation_check.md. Reads local files only (run import_vmr_cohort.py first).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import import_vmr_cohort as ivc  # noqa: E402

from cardio_env.digital_env import DigitalVascularEnv  # noqa: E402

GRAFT_KEYS = ("graft", "svg", "lima")
LANDING_TOL_MM = 1.0
GAP_FACTOR = 4.0


def contour_radii(points: np.ndarray) -> tuple[float, float]:
    """Mean centroid distance and area-equivalent radius of one closed planar contour."""
    centred = points - points.mean(axis=0)
    mean_r = float(np.mean(np.linalg.norm(centred, axis=1)))
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    q = centred @ vt[:2].T
    area = 0.5 * abs(float(np.dot(q[:, 0], np.roll(q[:, 1], 1)) - np.dot(q[:, 1], np.roll(q[:, 0], 1))))
    return mean_r, float(np.sqrt(area / np.pi))


def distance_to_tube_wall(point: np.ndarray, centres: np.ndarray, radii: np.ndarray, n: int = 4000) -> float:
    """Signed distance from a point to a tube, modelled as the union of balls of radius r(s) along the
    centreline (min over s of |p - c(s)| - r(s); < 0 = inside), sampled at n points."""
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(centres, axis=0), axis=1))])
    s = np.linspace(0.0, float(arc[-1]), n)
    line = np.column_stack([np.interp(s, arc, centres[:, k]) for k in range(3)])
    rad = np.interp(s, arc, radii)
    return float(np.min(np.linalg.norm(line - point[None, :], axis=1) - rad))


def join_gap(first: np.ndarray, second: np.ndarray) -> tuple[float, float]:
    """Gap from the last contour of `first` to the first of `second`, and both parts' median spacing."""
    spacing = np.concatenate([np.linalg.norm(np.diff(p, axis=0), axis=1) for p in (first, second) if len(p) > 1])
    return float(np.linalg.norm(second[0] - first[-1])), float(np.median(spacing))


def _contours(path: Path) -> list[np.ndarray]:
    root = ivc._parse_sv_xml(path.read_bytes())
    out = []
    for ctr in root.findall(".//contour"):
        pts = [[float(p.attrib[k]) for k in "xyz"] for p in ctr.findall("./contour_points/point")]
        if len(pts) >= 3:
            out.append(np.asarray(pts, dtype=np.float64) * 10.0)  # cm -> mm
    return out


def _centres_radii(contours: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.array([c.mean(axis=0) for c in contours]),
        np.array([contour_radii(c)[0] for c in contours]),
    )


def check_model(model_id: str, specs: list, raw_root: Path) -> dict:
    seg = raw_root / model_id / "Segmentations"
    files = {p.stem: p for p in seg.glob("*.ctgr")}
    parsed = {name: _contours(p) for name, p in files.items()}
    parsed = {k: v for k, v in parsed.items() if len(v) >= 2}

    root_spec = next(sp for sp in specs if sp.parent_ctgr is None)
    first = parsed[root_spec.ctgr_parts[0]][0]
    mean_r, area_r = contour_radii(first)

    aortas = [k for k in parsed if "aorta" in k.lower()]
    wall = None
    if aortas:
        wall = min(distance_to_tube_wall(first.mean(axis=0), *_centres_radii(parsed[a])) for a in aortas)

    gaps = []
    for sp in specs:
        for a, b in zip(sp.ctgr_parts, sp.ctgr_parts[1:], strict=False):
            g, med = join_gap(_centres_radii(parsed[a])[0], _centres_radii(parsed[b])[0])
            gaps.append((sp.edge_prefix, a, b, g, med))

    mapped = {part: sp.edge_prefix for sp in specs for part in sp.ctgr_parts}
    grafts = []
    for name in sorted(parsed):
        if not any(key in name.lower() for key in GRAFT_KEYS):
            continue
        end = _centres_radii(parsed[name])[0][-1]
        best = min(
            ((float(np.min(np.linalg.norm(_centres_radii(parsed[m])[0] - end, axis=1))), m) for m in mapped),
            default=(float("inf"), None),
        )
        grafts.append((name, best[1], mapped.get(best[1]), best[0]))

    return {"model": model_id, "mean_r": mean_r, "area_r": area_r, "wall": wall, "gaps": gaps, "grafts": grafts}


def exported_inlet(model_id: str, cohort_dir: Path) -> tuple[float, float]:
    """Exported root radius (mm) and the resting mean inlet speed (m/s) the twin gives it."""
    topo = json.loads((cohort_dir / f"{model_id}.json").read_text(encoding="utf-8"))
    r_in = float(next(e for e in topo["edges"] if e["u"] == "root")["local_radii"][0])
    return r_in * 1e3, DigitalVascularEnv.RESTING_PATIENT_INFLOW_M3S / (math.pi * r_in**2)


def write_report(rows: list[dict], out: Path) -> None:
    lines = [
        "# VMR cohort: root inlet and branch joins against the raw segmentation",
        "",
        "Generated by `scripts/check_vmr_segmentation.py` from `data/raw_vmr/*/Segmentations/*.ctgr`.",
        "Radii are from the root branch's first contour. Wall distance is from that contour's centre to",
        "the nearest segmented aorta surface (tube through the aorta contours; negative = inside).",
        f"A join is flagged when its gap exceeds {GAP_FACTOR:g} x the median contour spacing. A graft is",
        f"listed as landing on a branch when its distal contour is within {LANDING_TOL_MM:g} mm of one.",
        "Inlet speed is the resting mean speed the twin sets at the exported root: the shared patient",
        "inflow `RESTING_PATIENT_INFLOW_M3S` (3.98 mL/s) divided by the root's cross-section.",
        "",
        "| Model | Inlet r, mean (mm) | Inlet r, area-equiv. (mm) | Exported root r (mm) | Resting inlet speed (m/s) | Inlet to aortic wall (mm) | Flagged joins | Grafts landing on the tree |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        wall = "no aorta" if r["wall"] is None else f"{r['wall']:+.1f}"
        flagged = [g for g in r["gaps"] if g[3] > GAP_FACTOR * g[4]]
        joins = "; ".join(f"{e}: `{a}`→`{b}` {g:.1f} mm (median {m:.1f})" for e, a, b, g, m in flagged) or "none"
        land = [g for g in r["grafts"] if g[3] <= LANDING_TOL_MM]
        grafts = "; ".join(f"`{n}` → {e} (`{c}`, {d:.1f} mm)" for n, c, e, d in land) or "none"
        lines.append(
            f"| `{r['model']}` | {r['mean_r']:.2f} | {r['area_r']:.2f} | {r['export_r']:.2f} | {r['speed']:.2f} "
            f"| {wall} | {joins} | {grafts} |"
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--raw-root", type=Path, default=Path("data/raw_vmr"))
    ap.add_argument("--cohort-dir", type=Path, default=Path("exported_assets/vmr_cohort"))
    ap.add_argument("--out", type=Path, default=Path("results/vmr_segmentation_check.md"))
    args = ap.parse_args()
    rows = []
    for m, specs in ivc.COHORT_SPECS.items():
        row = check_model(m, specs, args.raw_root)
        row["export_r"], row["speed"] = exported_inlet(m, args.cohort_dir)
        rows.append(row)
    write_report(rows, args.out)
    print(f"wrote {args.out} ({len(rows)} models)")


if __name__ == "__main__":
    main()
