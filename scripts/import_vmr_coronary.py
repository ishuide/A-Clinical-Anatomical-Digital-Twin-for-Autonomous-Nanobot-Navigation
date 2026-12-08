"""
Convert NIH SimVascular VMR human coronary project 0066_H_CORO_H into Cardio-Env DAG JSON.

Source: https://www.vascularmodel.com/svprojects/0066_H_CORO_H.zip
Units in SimVascular .svproj (OSMSC0002-cm): centimeters -> converted to meters (* 0.01).
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

VMR_MODEL_ID = "0066_H_CORO_H"
VMR_URL = f"https://www.vascularmodel.com/svprojects/{VMR_MODEL_ID}.zip"


def _parse_sv_xml(raw_bytes: bytes) -> ET.Element:
    txt = re.sub(r"<\?xml[^>]*\?>", "", raw_bytes.decode("utf-8", "ignore"))
    return ET.fromstring(f"<svroot>{txt}</svroot>")


def _load_ctgr_centerline_and_radii(zf: zipfile.ZipFile, branch_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Extract 3D contour centroids and mean lumen radii (in meters) from a .ctgr file."""
    root = _parse_sv_xml(zf.read(f"{VMR_MODEL_ID}/Segmentations/{branch_name}.ctgr"))
    pts, rads = [], []
    for ctr in root.findall(".//contour"):
        cpts = np.array(
            [[float(p.attrib["x"]), float(p.attrib["y"]), float(p.attrib["z"])] for p in ctr.findall("./contour_points/point")],
            dtype=np.float64,
        )
        if len(cpts) >= 3:
            center = cpts.mean(axis=0)
            radius_cm = float(np.mean(np.linalg.norm(cpts - center[None, :], axis=1)))
            pts.append(center * 0.01)  # cm -> m
            rads.append(radius_cm * 0.01)
    if len(pts) < 2:
        raise ValueError(f"Branch {branch_name} has fewer than 2 valid contours")
    return np.asarray(pts, dtype=np.float64), np.asarray(rads, dtype=np.float64)


def _resample_polyline(pts: np.ndarray, rads: np.ndarray, max_step_m: float = 2.5e-3, min_pts: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Densify a polyline by linear arc-length interpolation without altering endpoints."""
    diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(diffs)])
    total = float(arc[-1])
    if total <= 1e-9:
        raise ValueError("Zero-length polyline")
    n_pts = max(min_pts, int(np.ceil(total / max_step_m)) + 1)
    s_new = np.linspace(0.0, total, n_pts)
    new_pts = np.column_stack([np.interp(s_new, arc, pts[:, k]) for k in range(3)])
    new_rads = np.interp(s_new, arc, rads)
    return new_pts, new_rads


def _ensure_vmr_zip(zip_path: Path) -> Path:
    if zip_path.exists():
        return zip_path
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {VMR_URL} -> {zip_path}", flush=True)
    req = urllib.request.Request(VMR_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(zip_path, "wb") as fh:
        while chunk := resp.read(1024 * 1024):
            fh.write(chunk)
    return zip_path


def convert_vmr_to_topology(zip_path: Path, out_path: Path) -> dict:
    """Convert 0066_H_CORO_H left coronary segmentations into Cardio-Env DAG JSON."""
    with zipfile.ZipFile(zip_path) as zf:
        lad_p, lad_r = _load_ctgr_centerline_and_radii(zf, "LAD")
        lcx_p, lcx_r = _load_ctgr_centerline_and_radii(zf, "LCX")
        d1_p, d1_r = _load_ctgr_centerline_and_radii(zf, "LAD_b1")
        d2_p, d2_r = _load_ctgr_centerline_and_radii(zf, "LAD_b3")
        om1_p, om1_r = _load_ctgr_centerline_and_radii(zf, "LCX_b2")
        om2_p, om2_r = _load_ctgr_centerline_and_radii(zf, "LCX_b4")

    # Translate so LMCA ostium starts at [0, 0, 0] (rigid shift preserves all geometry).
    origin = lad_p[0].copy()
    for arr in (lad_p, lcx_p, d1_p, d2_p, om1_p, om2_p):
        arr -= origin

    # Locate exact bifurcation stations on LAD and LCX
    i_lcx = int(np.argmin(np.linalg.norm(lad_p - lcx_p[0][None, :], axis=1)))
    i_d1 = int(np.argmin(np.linalg.norm(lad_p - d1_p[0][None, :], axis=1)))
    i_d2 = int(np.argmin(np.linalg.norm(lad_p - d2_p[0][None, :], axis=1)))
    i_om1 = int(np.argmin(np.linalg.norm(lcx_p - om1_p[0][None, :], axis=1)))
    i_om2 = int(np.argmin(np.linalg.norm(lcx_p - om2_p[0][None, :], axis=1)))
    assert 0 < i_lcx < i_d1 < i_d2 < len(lad_p) - 1, (i_lcx, i_d1, i_d2)
    assert 0 < i_om1 < i_om2 < len(lcx_p) - 1, (i_om1, i_om2)

    def _trim_and_prepend_junction(
        par_pts: np.ndarray,
        j_idx: int,
        pts: np.ndarray,
        rads: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        j_pt = par_pts[j_idx]
        t_par = par_pts[j_idx] - par_pts[max(0, j_idx - 1)]
        t_par = t_par / max(float(np.linalg.norm(t_par)), 1e-12)
        d_distal = pts[min(4, len(pts) - 1)] - j_pt
        d_distal = d_distal / max(float(np.linalg.norm(d_distal)), 1e-12)

        # Drop leading contours whose chord from j_pt steps upstream of the bifurcation
        # along the parent tangent or opposite to the child's distal departure direction.
        start_k = 0
        for k in range(len(pts) - 1):
            v = pts[k] - j_pt
            if float(np.dot(v, d_distal)) > 0.0 and float(np.dot(v, t_par)) > 0.0:
                start_k = k
                break
        else:
            for k in range(len(pts) - 1):
                if float(np.dot(pts[k] - j_pt, d_distal)) > 0.0:
                    start_k = k
                    break

        trimmed_p = pts[start_k:]
        trimmed_r = rads[start_k:]
        if float(np.linalg.norm(trimmed_p[0] - j_pt)) <= 1e-6:
            return trimmed_p, trimmed_r, start_k
        return (
            np.vstack([j_pt[None, :], trimmed_p]),
            np.concatenate([[trimmed_r[0]], trimmed_r]),
            start_k,
        )

    lcx_p, lcx_r, lcx_trim = _trim_and_prepend_junction(lad_p, i_lcx, lcx_p, lcx_r)
    if lcx_trim == 0 and float(np.linalg.norm(lcx_p[1] - lad_p[i_lcx])) > 1e-6:
        i_om1 += 1
        i_om2 += 1
    d1_p, d1_r, d1_trim = _trim_and_prepend_junction(lad_p, i_d1, d1_p, d1_r)
    d2_p, d2_r, d2_trim = _trim_and_prepend_junction(lad_p, i_d2, d2_p, d2_r)
    om1_p, om1_r, om1_trim = _trim_and_prepend_junction(lcx_p, i_om1, om1_p, om1_r)
    om2_p, om2_r, om2_trim = _trim_and_prepend_junction(lcx_p, i_om2, om2_p, om2_r)
    print(f"Trimmed upstream contours: LCx={lcx_trim}, D1={d1_trim}, D2={d2_trim}, OM1={om1_trim}, OM2={om2_trim}")

    nodes = {
        "root": {"pos": lad_p[0].tolist(), "type": "inlet"},
        "bif_main": {"pos": lad_p[i_lcx].tolist(), "type": "junction"},
        "bif_lad1": {"pos": lad_p[i_d1].tolist(), "type": "junction"},
        "bif_lad2": {"pos": lad_p[i_d2].tolist(), "type": "junction"},
        "bif_lcx1": {"pos": lcx_p[i_om1].tolist(), "type": "junction"},
        "bif_lcx2": {"pos": lcx_p[i_om2].tolist(), "type": "junction"},
        "lad_dist_tip": {"pos": lad_p[-1].tolist(), "type": "outlet"},
        "d1_tip": {"pos": d1_p[-1].tolist(), "type": "outlet"},
        "d2_tip": {"pos": d2_p[-1].tolist(), "type": "outlet"},
        "lcx_dist_tip": {"pos": lcx_p[-1].tolist(), "type": "outlet"},
        "om1_tip": {"pos": om1_p[-1].tolist(), "type": "outlet"},
        "om2_tip": {"pos": om2_p[-1].tolist(), "type": "outlet"},
    }

    raw_edges = [
        ("LMCA", "root", "bif_main", lad_p[: i_lcx + 1], lad_r[: i_lcx + 1]),
        ("LAD_prox", "bif_main", "bif_lad1", lad_p[i_lcx : i_d1 + 1], lad_r[i_lcx : i_d1 + 1]),
        ("LAD_mid", "bif_lad1", "bif_lad2", lad_p[i_d1 : i_d2 + 1], lad_r[i_d1 : i_d2 + 1]),
        ("LAD_dist", "bif_lad2", "lad_dist_tip", lad_p[i_d2:], lad_r[i_d2:]),
        ("D1", "bif_lad1", "d1_tip", d1_p, d1_r),
        ("D2", "bif_lad2", "d2_tip", d2_p, d2_r),
        ("LCx_prox", "bif_main", "bif_lcx1", lcx_p[: i_om1 + 1], lcx_r[: i_om1 + 1]),
        ("LCx_mid", "bif_lcx1", "bif_lcx2", lcx_p[i_om1 : i_om2 + 1], lcx_r[i_om1 : i_om2 + 1]),
        ("LCx_dist", "bif_lcx2", "lcx_dist_tip", lcx_p[i_om2:], lcx_r[i_om2:]),
        ("OM1", "bif_lcx1", "om1_tip", om1_p, om1_r),
        ("OM2", "bif_lcx2", "om2_tip", om2_p, om2_r),
    ]

    edges = []
    print(f"\n{'Edge':<10} {'u -> v':<26} {'Len (mm)':>9} {'R_in (mm)':>10} {'R_out (mm)':>11} {'Pts':>5}")
    print("-" * 76)
    for eid, u, v, pts, rads in raw_edges:
        r_pts, r_rads = _resample_polyline(pts, rads)
        length_mm = float(np.sum(np.linalg.norm(np.diff(r_pts, axis=0), axis=1))) * 1e3
        print(
            f"{eid:<10} {u + ' -> ' + v:<26} {length_mm:9.2f} "
            f"{r_rads[0] * 1e3:10.3f} {r_rads[-1] * 1e3:11.3f} {len(r_pts):5d}"
        )
        edges.append(
            {
                "id": eid,
                "u": u,
                "v": v,
                "centerline": r_pts.tolist(),
                "local_radii": r_rads.tolist(),
                "radius": float(np.mean(r_rads)),
                "has_stenosis": False,
            }
        )

    topo = {
        "units": "meters",
        "source": f"NIH SimVascular VMR {VMR_MODEL_ID} (OSMSC0002-cm)",
        "nodes": nodes,
        "edges": edges,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(topo, indent=2), encoding="utf-8")
    print(f"\nWrote {out_path} ({len(nodes)} nodes, {len(edges)} edges)")
    return topo


def main() -> None:
    parser = argparse.ArgumentParser(description="Import VMR 0066_H_CORO_H into Cardio-Env JSON.")
    parser.add_argument("--zip", type=Path, default=Path(f"data/raw_vmr/{VMR_MODEL_ID}.zip"))
    parser.add_argument("--out", type=Path, default=Path("exported_assets/patient_vmr_coronary_topology.json"))
    args = parser.parse_args()

    _ensure_vmr_zip(args.zip)
    convert_vmr_to_topology(args.zip, args.out)


if __name__ == "__main__":
    main()
